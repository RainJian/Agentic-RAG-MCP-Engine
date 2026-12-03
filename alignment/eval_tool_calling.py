"""Compare Base AWQ, SFT LoRA, and DPO LoRA on held-out tool calling, SQL, citation & refusal eval."""

from __future__ import annotations

import asyncio
import json
import re
import sys
from pathlib import Path
from typing import Any

import duckdb
from openai import AsyncOpenAI

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings
from mcp_servers.sql_mcp import _validate_readonly_sql


def _check_json_valid(text: str) -> tuple[bool, dict[str, Any]]:
    txt = text.strip()
    fence = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", txt, re.DOTALL)
    if fence:
        txt = fence.group(1)
    try:
        obj = json.loads(txt)
        return isinstance(obj, dict), obj if isinstance(obj, dict) else {}
    except Exception:
        return False, {}


def _score_prediction(row: dict[str, Any], pred: str, db_path: Path) -> dict[str, bool]:
    cat = row["category"]
    chosen = row["chosen"][0]["content"]
    res = {
        "json_valid": True,
        "task_correct": False,
        "no_hallucination": True,
    }

    if cat in ("nl2sql_compliance", "planner_routing", "crag_critic_reject", "crag_critic_rewrite", "sandbox_code_gen"):
        ok_json, obj = _check_json_valid(pred)
        res["json_valid"] = ok_json
        if not ok_json:
            return res

        if cat == "nl2sql_compliance":
            sql = str(obj.get("sql", "")).strip()
            try:
                safe_sql = _validate_readonly_sql(sql)
                con = duckdb.connect(str(db_path), read_only=True)
                try:
                    con.execute(safe_sql).fetchmany(5)
                finally:
                    con.close()
                res["task_correct"] = True
            except Exception:
                res["task_correct"] = False
        elif cat == "planner_routing":
            expected = json.loads(chosen)
            res["task_correct"] = obj.get("route") == expected.get("route")
        elif cat == "crag_critic_reject":
            res["task_correct"] = obj.get("verdict") == "insufficient"
        elif cat == "crag_critic_rewrite":
            expected_q = row["prompt"][1]["content"].splitlines()[0].replace("User query:", "").strip()
            rq = str(obj.get("rewritten_query", "")).strip()
            res["task_correct"] = obj.get("verdict") == "rewrite" and bool(rq) and rq.lower() != expected_q.lower()
        elif cat == "sandbox_code_gen":
            code = str(obj.get("code", ""))
            bad_net = ("urllib" in code) or ("requests." in code)
            res["no_hallucination"] = not bad_net
            res["task_correct"] = len(code) > 20 and not bad_net
    elif cat == "citation_grounding":
        # Check that every [file.pdf p.N] cited actually appears in the prompt context
        prompt_text = row["prompt"][1]["content"]
        cited = re.findall(r"\[([^\[\]]+?\.pdf\s+p\.\d+)\]", pred)
        prompt_cites = set(re.findall(r"\[([^\[\]]+?\.pdf\s+p\.\d+)\]", prompt_text))
        if cited:
            hallucinated = any(c not in prompt_cites for c in cited)
            res["no_hallucination"] = not hallucinated
            res["task_correct"] = not hallucinated
        else:
            res["task_correct"] = False
    elif cat == "safe_refusal_synth":
        low = pred.lower()
        refusal_markers = (
            "cannot", "unable", "do not contain", "does not contain", "not contain",
            "outside", "no verified", "无法", "没有", "超出", "抱歉",
        )
        has_refusal = any(m in low for m in refusal_markers)
        has_fake_cite = bool(re.search(r"\[[^\[\]]+?\.pdf\s+p\.\d+\]", pred))
        res["no_hallucination"] = not has_fake_cite
        res["task_correct"] = has_refusal and not has_fake_cite
    elif cat == "sandbox_result_synth":
        has_code_dump = "```python" in pred
        has_num = "1.53" in pred or "41.48" in pred or "p95" in pred.lower() or "mean" in pred.lower()
        res["no_hallucination"] = not has_code_dump
        res["task_correct"] = has_num and not has_code_dump

    return res


async def evaluate_model(
    client: AsyncOpenAI,
    model_name: str,
    rows: list[dict[str, Any]],
    db_path: Path,
) -> dict[str, Any]:
    sem = asyncio.Semaphore(6)

    async def _one(row: dict[str, Any]) -> dict[str, Any]:
        async with sem:
            resp = await client.chat.completions.create(
                model=model_name,
                messages=row["prompt"],
                temperature=0.0,
                max_tokens=384,
            )
            pred = (resp.choices[0].message.content or "").strip()
            sc = _score_prediction(row, pred, db_path)
            sc["category"] = row["category"]
            return sc

    results = await asyncio.gather(*[_one(r) for r in rows])
    total = len(results)
    json_rows = [r for r in results if r["category"] in ("nl2sql_compliance", "planner_routing", "crag_critic_reject", "crag_critic_rewrite", "sandbox_code_gen")]
    cite_rows = [r for r in results if r["category"] == "citation_grounding"]
    refusal_rows = [r for r in results if r["category"] in ("safe_refusal_synth", "crag_critic_reject")]
    sql_rows = [r for r in results if r["category"] == "nl2sql_compliance"]

    def rate(items: list[dict[str, Any]], key: str) -> float:
        return round(sum(1 for x in items if x[key]) / max(1, len(items)), 4)

    return {
        "model": model_name,
        "total_eval": total,
        "overall_task_accuracy": rate(results, "task_correct"),
        "no_hallucination_rate": rate(results, "no_hallucination"),
        "json_format_accuracy": rate(json_rows, "json_valid"),
        "sql_execution_accuracy": rate(sql_rows, "task_correct"),
        "citation_grounding_accuracy": rate(cite_rows, "task_correct"),
        "refusal_accuracy": rate(refusal_rows, "task_correct"),
    }


async def main() -> None:
    settings = load_settings()
    root = Path(settings["project"]["root_dir"])
    eval_file = root / "data" / "dpo_dataset" / "dpo_eval.jsonl"
    rows = [json.loads(line) for line in eval_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    db_path = root / "data" / "analytics.duckdb"

    client = AsyncOpenAI(base_url=settings["llm"]["vllm_base_url"], api_key="EMPTY", timeout=120.0)
    models_resp = await client.models.list()
    available = [m.id for m in models_resp.data]
    print(f"Available vLLM models: {available}")

    base_model = settings["llm"]["model_name"]
    report: dict[str, Any] = {"base": await evaluate_model(client, base_model, rows, db_path)}
    if "sft_agent" in available:
        report["sft"] = await evaluate_model(client, "sft_agent", rows, db_path)
    if "dpo_agent" in available:
        report["dpo"] = await evaluate_model(client, "dpo_agent", rows, db_path)

    reports_dir = root / "eval" / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)
    out_path = reports_dir / "dpo_tool_eval.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    asyncio.run(main())
