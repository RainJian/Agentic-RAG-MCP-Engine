# Stage 4 RAGAS & Agentic 5-Way Ablation Report (100-Question Benchmark)

| Config | Faithfulness | Answer Rel. | Context Prec. | Context Recall | Doc Hit@K | Cite Grounding | Tool/SQL Acc. | Safe Refusal | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_dense` | 0.7886 | 0.8332 | 0.6667 | 0.7905 | 0.7857 | 0.7571 | 0.1333 | 0.8000 | 4295.5 |
| `hybrid_rerank` | 0.8741 | 0.8420 | 0.6976 | 0.8238 | 0.8000 | 0.8000 | 0.0667 | 0.8667 | 4507.0 |
| `crag_langgraph_mcp` | 0.8506 | 0.7830 | 0.7706 | 0.8857 | 0.8000 | 0.6714 | 0.5333 | 1.0000 | 6524.6 |
| `crag_langgraph_mcp_sft` | 0.6473 | 0.5651 | 0.7431 | 0.9048 | 0.7714 | 0.9857 | 0.5333 | 1.0000 | 8245.2 |
| `crag_langgraph_mcp_dpo` | 0.8838 | 0.8524 | 0.7697 | 0.8531 | 0.8000 | 0.8857 | 0.6000 | 0.8000 | 8407.9 |
