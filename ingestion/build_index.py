"""Build Qdrant Hybrid (Dense + Sparse) index from parsed Parent-Child chunks."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient, models
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings
from ingestion.hybrid_retriever import BgeM3Encoder


def load_children(children_path: Path, limit: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with children_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit > 0 and len(rows) >= limit:
                break
    return rows


def ensure_collection(
    client: QdrantClient, collection_name: str, dense_dim: int, recreate: bool
) -> None:
    exists = client.collection_exists(collection_name)
    if exists and recreate:
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=dense_dim,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.NONE,
                )
            },
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="doc_name",
            field_schema=models.PayloadSchemaType.TEXT,
        )
        client.create_payload_index(
            collection_name=collection_name,
            field_name="parent_id",
            field_schema=models.PayloadSchemaType.KEYWORD,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Encode chunks with BGE-M3 and upsert into Qdrant.")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate collection.")
    parser.add_argument("--limit", type=int, default=0, help="Limit child chunks (0=all).")
    parser.add_argument("--batch-size", type=int, default=0, help="Override batch size.")
    args = parser.parse_args()

    settings = load_settings()
    q_cfg = settings["qdrant"]
    m_cfg = settings["models"]
    ing = settings["ingestion"]

    children_path = Path(ing["processed_dir"]) / "children.jsonl"
    if not children_path.exists():
        raise FileNotFoundError(f"Missing {children_path}. Run ingestion/pdf_parser.py first.")

    rows = load_children(children_path, limit=args.limit)
    batch_size = args.batch_size or int(ing["batch_size"])
    print(f"Loaded {len(rows)} child chunks from {children_path}")

    client = QdrantClient(
        host=q_cfg["host"],
        port=int(q_cfg["port"]),
        timeout=60.0,
        check_compatibility=False,
    )
    ensure_collection(
        client,
        collection_name=q_cfg["collection_name"],
        dense_dim=int(q_cfg["dense_dim"]),
        recreate=args.recreate,
    )

    emb_source = (
        m_cfg["embedding_path"]
        if Path(m_cfg["embedding_path"]).exists()
        else m_cfg["embedding_repo"]
    )
    encoder = BgeM3Encoder(
        emb_source,
        device=m_cfg["device"],
        use_fp16=bool(m_cfg["use_fp16"]),
    )

    for start in tqdm(range(0, len(rows), batch_size), desc="Indexing Qdrant"):
        batch = rows[start : start + batch_size]
        texts = [r["text"] for r in batch]
        dense_mat, sparse_list = encoder.encode(texts, batch_size=batch_size)

        points: list[models.PointStruct] = []
        for idx, row in enumerate(batch):
            sp_idx, sp_val = sparse_list[idx]
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, row["child_id"]))
            vec_dict: dict[str, Any] = {"dense": dense_mat[idx].tolist()}
            if sp_idx:
                vec_dict["sparse"] = models.SparseVector(indices=sp_idx, values=sp_val)

            points.append(
                models.PointStruct(
                    id=point_id,
                    vector=vec_dict,
                    payload=row,
                )
            )
        client.upsert(collection_name=q_cfg["collection_name"], points=points, wait=True)

    info = client.get_collection(q_cfg["collection_name"])
    print(
        f"Indexed collection '{q_cfg['collection_name']}': "
        f"points_count={info.points_count}, status={info.status}"
    )


if __name__ == "__main__":
    main()
