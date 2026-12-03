"""High-precision PDF parser using PyMuPDF + pymupdf4llm with Parent-Child chunking."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import pymupdf
import pymupdf4llm
import tiktoken
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings

_ENC = tiktoken.get_encoding("cl100k_base")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")


def count_tokens(text: str) -> int:
    return len(_ENC.encode(text, disallowed_special=()))


@dataclass
class Block:
    text: str
    page_num: int
    section: str
    is_table: bool = False
    is_code: bool = False
    tokens: int = 0


@dataclass
class ParentChunk:
    parent_id: str
    doc_id: str
    doc_name: str
    page_start: int
    page_end: int
    section: str
    text: str
    tokens: int


@dataclass
class ChildChunk:
    child_id: str
    parent_id: str
    doc_id: str
    doc_name: str
    page_num: int
    page_start: int
    page_end: int
    section: str
    text: str
    parent_text: str
    tokens: int
    has_table: bool


def _clean_markdown(md_text: str) -> str:
    """Normalize excessive blank lines and stray hyphenation artifacts."""
    md_text = md_text.replace("\r\n", "\n").replace("\x00", "")
    md_text = re.sub(r"\n{3,}", "\n\n", md_text)
    return md_text.strip()


def _extract_page_blocks(pdf_path: Path) -> list[Block]:
    """Parse PDF page-by-page into semantic blocks preserving headings, tables, and code."""
    doc = pymupdf.open(str(pdf_path))
    try:
        try:
            pymupdf4llm.use_layout(True)
            page_chunks = pymupdf4llm.to_markdown(
                doc,
                page_chunks=True,
                show_progress=False,
                use_ocr=False,
            )
        except Exception:
            pymupdf4llm.use_layout(False)
            page_chunks = pymupdf4llm.to_markdown(
                doc,
                page_chunks=True,
                show_progress=False,
                ignore_images=True,
            )
    finally:
        doc.close()

    blocks: list[Block] = []
    heading_stack: list[tuple[int, str]] = []

    def current_section() -> str:
        return " > ".join(h[1] for h in heading_stack) if heading_stack else "Document Body"

    for idx, page_data in enumerate(page_chunks, start=1):
        meta = page_data.get("metadata") or {}
        page_num = int(meta.get("page", idx))
        raw_md = _clean_markdown(page_data.get("text", ""))
        if not raw_md:
            continue

        lines = raw_md.split("\n")
        i = 0
        while i < len(lines):
            line = lines[i]
            stripped = line.strip()

            if not stripped:
                i += 1
                continue

            # Markdown heading
            m_head = _HEADING_RE.match(stripped)
            if m_head:
                level = len(m_head.group(1))
                title = m_head.group(2).strip("*_ ")
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, title))
                blocks.append(
                    Block(
                        text=stripped,
                        page_num=page_num,
                        section=current_section(),
                        tokens=count_tokens(stripped),
                    )
                )
                i += 1
                continue

            # Fenced code block
            if stripped.startswith("```"):
                code_lines = [line]
                i += 1
                while i < len(lines):
                    code_lines.append(lines[i])
                    if lines[i].strip().startswith("```"):
                        i += 1
                        break
                    i += 1
                code_txt = "\n".join(code_lines).strip()
                blocks.append(
                    Block(
                        text=code_txt,
                        page_num=page_num,
                        section=current_section(),
                        is_code=True,
                        tokens=count_tokens(code_txt),
                    )
                )
                continue

            # Markdown table block (keep contiguous table rows together)
            if stripped.startswith("|") and "|" in stripped[1:]:
                table_lines = [line]
                i += 1
                while i < len(lines) and lines[i].strip().startswith("|"):
                    table_lines.append(lines[i])
                    i += 1
                table_txt = "\n".join(table_lines).strip()
                blocks.append(
                    Block(
                        text=table_txt,
                        page_num=page_num,
                        section=current_section(),
                        is_table=True,
                        tokens=count_tokens(table_txt),
                    )
                )
                continue

            # Regular paragraph: collect until blank line or structural delimiter
            para_lines = [line]
            i += 1
            while i < len(lines):
                nxt = lines[i].strip()
                if (
                    not nxt
                    or _HEADING_RE.match(nxt)
                    or nxt.startswith("```")
                    or (nxt.startswith("|") and "|" in nxt[1:])
                ):
                    break
                para_lines.append(lines[i])
                i += 1
            para_txt = "\n".join(para_lines).strip()
            blocks.append(
                Block(
                    text=para_txt,
                    page_num=page_num,
                    section=current_section(),
                    tokens=count_tokens(para_txt),
                )
            )

    return blocks


def _split_long_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Fallback token splitter when a single block exceeds max_tokens."""
    token_ids = _ENC.encode(text, disallowed_special=())
    if len(token_ids) <= max_tokens:
        return [text]
    step = max(1, max_tokens - overlap_tokens)
    pieces: list[str] = []
    for start in range(0, len(token_ids), step):
        sub_ids = token_ids[start : start + max_tokens]
        pieces.append(_ENC.decode(sub_ids).strip())
        if start + max_tokens >= len(token_ids):
            break
    return [p for p in pieces if p]


def _normalize_blocks(blocks: list[Block], max_tokens: int, overlap_tokens: int) -> list[Block]:
    """Ensure no single block exceeds max_tokens unless it is a compact table."""
    out: list[Block] = []
    for blk in blocks:
        if blk.tokens <= max_tokens:
            out.append(blk)
            continue
        if blk.is_table:
            # Split oversized tables on row boundaries while preserving header row
            rows = blk.text.split("\n")
            header = rows[:2] if len(rows) >= 2 and "---" in rows[1] else rows[:1]
            header_txt = "\n".join(header)
            header_tok = count_tokens(header_txt)
            cur_rows = list(header)
            cur_tok = header_tok
            for row in rows[len(header) :]:
                row_tok = count_tokens(row) + 1
                if cur_tok + row_tok > max_tokens and len(cur_rows) > len(header):
                    txt = "\n".join(cur_rows)
                    out.append(
                        Block(
                            text=txt,
                            page_num=blk.page_num,
                            section=blk.section,
                            is_table=True,
                            tokens=count_tokens(txt),
                        )
                    )
                    cur_rows = list(header) + [row]
                    cur_tok = header_tok + row_tok
                else:
                    cur_rows.append(row)
                    cur_tok += row_tok
            if len(cur_rows) > len(header) or not out:
                txt = "\n".join(cur_rows)
                out.append(
                    Block(
                        text=txt,
                        page_num=blk.page_num,
                        section=blk.section,
                        is_table=True,
                        tokens=count_tokens(txt),
                    )
                )
        else:
            for piece in _split_long_text(blk.text, max_tokens, overlap_tokens):
                out.append(
                    Block(
                        text=piece,
                        page_num=blk.page_num,
                        section=blk.section,
                        is_code=blk.is_code,
                        tokens=count_tokens(piece),
                    )
                )
    return out


def _group_blocks(
    blocks: list[Block], max_tokens: int, overlap_tokens: int
) -> list[list[Block]]:
    """Group semantic blocks into chunks up to max_tokens with trailing block overlap."""
    groups: list[list[Block]] = []
    cur: list[Block] = []
    cur_tok = 0

    for blk in blocks:
        if cur and cur_tok + blk.tokens > max_tokens:
            groups.append(cur)
            # Build overlap tail from previous group
            overlap: list[Block] = []
            ov_tok = 0
            for prev in reversed(cur):
                if ov_tok + prev.tokens > overlap_tokens:
                    break
                overlap.insert(0, prev)
                ov_tok += prev.tokens
            cur = overlap
            cur_tok = ov_tok

        cur.append(blk)
        cur_tok += blk.tokens

    if cur:
        groups.append(cur)
    return groups


def build_parent_child_chunks(
    pdf_path: Path,
    child_tokens: int = 256,
    child_overlap: int = 32,
    parent_tokens: int = 768,
    parent_overlap: int = 96,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Parse a PDF into ParentChunk and ChildChunk lists with page & section provenance."""
    doc_name = pdf_path.name
    doc_id = hashlib.sha1(doc_name.encode("utf-8")).hexdigest()[:12]

    raw_blocks = _extract_page_blocks(pdf_path)
    if not raw_blocks:
        return [], []

    # Normalize blocks to fit parent window first, then group into parents
    parent_ready_blocks = _normalize_blocks(raw_blocks, parent_tokens, parent_overlap)
    parent_groups = _group_blocks(parent_ready_blocks, parent_tokens, parent_overlap)

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    for p_idx, p_blocks in enumerate(parent_groups):
        parent_text = "\n\n".join(b.text for b in p_blocks).strip()
        if not parent_text:
            continue
        p_id = f"{doc_id}_p{p_idx:04d}"
        page_start = min(b.page_num for b in p_blocks)
        page_end = max(b.page_num for b in p_blocks)
        section = p_blocks[-1].section

        parents.append(
            ParentChunk(
                parent_id=p_id,
                doc_id=doc_id,
                doc_name=doc_name,
                page_start=page_start,
                page_end=page_end,
                section=section,
                text=parent_text,
                tokens=count_tokens(parent_text),
            )
        )

        # Split blocks inside this parent into finer child chunks
        child_ready_blocks = _normalize_blocks(p_blocks, child_tokens, child_overlap)
        child_groups = _group_blocks(child_ready_blocks, child_tokens, child_overlap)
        for c_idx, c_blocks in enumerate(child_groups):
            child_text = "\n\n".join(b.text for b in c_blocks).strip()
            if not child_text:
                continue
            c_id = f"{p_id}_c{c_idx:03d}"
            children.append(
                ChildChunk(
                    child_id=c_id,
                    parent_id=p_id,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page_num=c_blocks[0].page_num,
                    page_start=page_start,
                    page_end=page_end,
                    section=c_blocks[-1].section,
                    text=child_text,
                    parent_text=parent_text,
                    tokens=count_tokens(child_text),
                    has_table=any(b.is_table for b in c_blocks),
                )
            )

    return parents, children


def _parse_worker(
    task: tuple[str, int, int, int, int],
) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]], str | None]:
    pdf_str, child_tok, child_ov, parent_tok, parent_ov = task
    pdf_path = Path(pdf_str)
    try:
        parents, children = build_parent_child_chunks(
            pdf_path,
            child_tokens=child_tok,
            child_overlap=child_ov,
            parent_tokens=parent_tok,
            parent_overlap=parent_ov,
        )
        return (
            pdf_path.name,
            [asdict(p) for p in parents],
            [asdict(c) for c in children],
            None,
        )
    except Exception as exc:
        return pdf_path.name, [], [], str(exc)


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse raw PDFs into Parent-Child JSONL chunks.")
    parser.add_argument("--limit", type=int, default=0, help="Optional max PDFs to parse (0=all).")
    parser.add_argument("--workers", type=int, default=6, help="Parallel worker processes.")
    args = parser.parse_args()

    settings = load_settings()
    ing = settings["ingestion"]
    raw_dir = Path(ing["raw_docs_dir"])
    out_dir = Path(ing["processed_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(raw_dir.glob("*.pdf"))
    if args.limit > 0:
        pdfs = pdfs[: args.limit]
    if not pdfs:
        raise FileNotFoundError(f"No PDFs found in {raw_dir}")

    parents_path = out_dir / "parents.jsonl"
    children_path = out_dir / "children.jsonl"

    total_parents = 0
    total_children = 0
    failed: list[dict[str, Any]] = []

    tasks = [
        (
            str(pdf),
            int(ing["child_chunk_tokens"]),
            int(ing["child_overlap_tokens"]),
            int(ing["parent_chunk_tokens"]),
            int(ing["parent_overlap_tokens"]),
        )
        for pdf in pdfs
    ]

    with (
        parents_path.open("w", encoding="utf-8") as fp,
        children_path.open("w", encoding="utf-8") as fc,
        concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as pool,
    ):
        for fname, parents, children, err in tqdm(
            pool.map(_parse_worker, tasks), total=len(tasks), desc="Parsing PDFs"
        ):
            if err is not None:
                failed.append({"file": fname, "error": err})
                continue
            for p in parents:
                fp.write(json.dumps(p, ensure_ascii=False) + "\n")
            for c in children:
                fc.write(json.dumps(c, ensure_ascii=False) + "\n")
            total_parents += len(parents)
            total_children += len(children)

    summary = {
        "pdfs_total": len(pdfs),
        "pdfs_failed": len(failed),
        "total_parents": total_parents,
        "total_children": total_children,
        "failed": failed,
    }
    (out_dir / "parse_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
