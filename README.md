# Agentic-RAG-MCP-Engine

多智能体协同混合检索与高性能本地推理引擎（Hybrid RAG + TensorRT FP16 + FastMCP + LangGraph CRAG + SFT/DPO QLoRA + RAGAS 评测闭环），面向单卡 **16GB 显存（RTX 5060 Ti `sm_120`, CUDA 13.5）** 构建。

---

## 1. 系统总体架构

```text
[Streamlit UI (ui/app.py)]
        │  SSE 流式事件 (节点切换 / 工具日志 / HITL 审批 / 引用溯源 / 图表产物)
        ▼
[FastAPI Gateway (api/server.py)] ──► [LangGraph 多智能体状态机 (agents/graph.py)]
                                        ├── Planner Node (路由: rag / sql / sandbox / hybrid_analysis)
                                        ├── RAG / SQL / Sandbox Nodes (FastMCP Client)
                                        ├── Critic Node (Corrective RAG 相关性打分 / Query 改写 <=2次 / 安全拒答)
                                        ├── HITL Interrupt (敏感沙箱代码执行前断点审批)
                                        └── Synthesizer Node (严格基于上下文与工具结果生成带页码引用答案)
                                                │
                        ┌───────────────────────┼───────────────────────┐
                        ▼                       ▼                       ▼
              [rag-retriever-mcp]       [code-sandbox-mcp]      [sql-analytics-mcp]
              ├── PyMuPDF + pymupdf4llm └── Docker SDK 沙箱      └── DuckDB 只读 NL2SQL
              ├── Parent-Child (768/256)    (断网/512M/1核/超时)     (DDL/DML 拦截)
              ├── Qdrant Dense + Sparse RRF
              └── BGE-M3 + BGE-Reranker-v2-m3 (TensorRT 11.5 FP16 加速)
                        │
                        ▼
        [vLLM 推理底座: Qwen2.5-7B-Instruct-AWQ + SFT/DPO QLoRA (sft_agent / dpo_agent 热加载)]
```

---

## 2. 16GB 显存实测分配（RTX 5060 Ti `sm_120`）

| 组件 | 选型与配置 | 实测显存占用 |
|---|---|---|
| 基座推理引擎 | `vLLM 0.31.0` + `Qwen2.5-7B-Instruct-AWQ` (`--gpu-memory-utilization 0.62`, `--max-model-len 8192`, `--enable-lora --max-loras 2`) | ~9.86 GB（含 48,208 tokens KV Cache + 双 LoRA） |
| Embedding 引擎 | `BAAI/bge-m3` (Dense 1024d + Sparse 线性头, TensorRT 11.5 FP16) | 1,342 MiB (~1.31 GB) |
| Reranker 引擎 | `BAAI/bge-reranker-v2-m3` (TensorRT 11.5 FP16) | 1,336 MiB (~1.30 GB) |
| 向量库 & 数据库 | `Qdrant v1.13.4` (Docker) + `DuckDB` (只读分析库) | 0 GB (CPU / RAM) |
| 对齐训练期 (SFT / DPO) | `TRL 1.19.0` (`SFTTrainer` / `DPOTrainer`) + `bitsandbytes NF4` + `LoRA r=16` (`bf16`, `gradient_checkpointing`) | SFT 峰值 **9.36 GB** / DPO 峰值 **11.09 GB**（训练时暂停 vLLM） |

---

## 3. 核心实验结果

### 3.1 阶段二：TensorRT FP16 vs ONNX Runtime CUDA vs PyTorch FP16 加速对比

基于 `RTX 5060 Ti 16GB (sm_120)`，动态 Profile `min=(1,8)`、`opt=(8,256)`、`max=(32,512)`（完整报告见 [eval/reports/accel_benchmark.md](eval/reports/accel_benchmark.md)）：

#### BGE-Reranker-v2-m3 延迟与显存对比
- **显存增量 (MiB)**：PyTorch FP16 = `1772.0` | ONNX CUDA = `2070.0` | TensorRT FP16 = **`1336.0`**（较 PyTorch 节省 **24.6%**）

| Batch | Seq | PyTorch P50 (ms) | ONNX CUDA P50 (ms) | TensorRT FP16 P50 (ms) | PyTorch P99 (ms) | TensorRT P99 (ms) | P50 加速比 | TRT 吞吐 (QPS) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 128 | 10.90 | 10.77 | **5.64** | 23.95 | **6.24** | **1.93x** | 174.8 |
| 1 | 512 | 11.84 | 16.19 | **8.90** | 26.98 | **10.72** | **1.33x** | 111.4 |
| 8 | 128 | 17.68 | 21.03 | **11.76** | 23.46 | **12.38** | **1.50x** | 677.4 |
| 8 | 512 | 66.43 | 109.95 | **45.54** | 67.76 | **46.31** | **1.46x** | 175.4 |
| 32 | 128 | 63.53 | 73.86 | **41.48** | 65.42 | **42.11** | **1.53x** | **770.9** |
| 32 | 512 | 275.40 | 453.81 | **200.16** | 276.17 | **200.70** | **1.38x** | 159.9 |

#### 20 题端到端检索精度与延迟对比（Qdrant 8,647 分块）
| 后端 | MRR@5 (vs PT) | Top-1 一致率 | Top-5 重合率 | 端到端 P50 (ms) | 端到端 P99 (ms) |
|---|---:|---:|---:|---:|---:|
| `onnx_cuda` | 1.0000 | 1.0000 | 1.0000 | 239.55 | 1523.46 |
| `tensorrt_fp16` | **1.0000** | **1.0000** | **0.9900** | **118.15** | **148.69** |

---

### 3.2 阶段四：Base vs. SFT 对照组 vs. DPO 偏好对齐与 100 题 RAGAS 五组消融实验

- **对齐训练指标**（1,200 训练样本 / 120 独立验证样本，`QLoRA r=16`, `bf16`, 1 epoch）：
  - **SFT 对照组**（仅监督微调 `chosen` 序列）：`train_loss = 0.2759`，`eval_loss = 0.0405`，`eval_mean_token_accuracy = 0.9923`，峰值显存 `9.36 GB`（[eval/reports/sft_training_metrics.json](eval/reports/sft_training_metrics.json)）。
  - **DPO 实验组**（成对偏好对齐）：`train_loss = 0.0537`，`eval_loss = 0.0011`，`eval_rewards/margins = 10.6943`，成对偏好准确率 `100%`，峰值显存 `11.09 GB`（[eval/reports/dpo_training_metrics.json](eval/reports/dpo_training_metrics.json)）。

#### 工具调用与引用忠实性三路对比（120 题验证集）

完整结果见 [eval/reports/dpo_tool_eval.json](eval/reports/dpo_tool_eval.json)：

| 模型 | 综合任务准确率 | 无幻觉率 | JSON 格式准确率 | NL2SQL 执行准确率 | 引用页码忠实率 | 安全拒答准确率 |
|---|---:|---:|---:|---:|---:|---:|
| Base (`qwen2.5-7b-instruct-awq`) | 86.67% | **100.00%** | **100.00%** | **100.00%** | 80.00% | **100.00%** |
| SFT (`sft_agent`) | **95.83%** | 99.17% | **100.00%** | **100.00%** | 83.33% | **100.00%** |
| DPO (`dpo_agent`) | 89.17% | 99.17% | 98.61% | **100.00%** | **96.67%** | 90.00% |

#### RAGAS 五组消融实验（100 题：70 篇论文问答 + 15 SQL/沙箱 + 15 域外拒答）

完整报告见 [eval/reports/ragas_ablation.md](eval/reports/ragas_ablation.md)：

| 配置 | Faithfulness | Answer Rel. | Context Prec. | Context Recall | Doc Hit@K | Cite Grounding | Tool/SQL Acc. | Safe Refusal | P50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline_dense` | 0.7886 | 0.8332 | 0.6667 | 0.7905 | 0.7857 | 0.7571 | 0.1333 | 0.8000 | 4295.5 |
| `hybrid_rerank` | 0.8741 | 0.8420 | 0.6976 | 0.8238 | **0.8000** | 0.8000 | 0.0667 | 0.8667 | 4507.0 |
| `crag_langgraph_mcp` | 0.8506 | 0.7830 | **0.7706** | 0.8857 | **0.8000** | 0.6714 | 0.5333 | **1.0000** | 6524.6 |
| `crag_langgraph_mcp_sft` | 0.6473 | 0.5651 | 0.7431 | **0.9048** | 0.7714 | **0.9857** | 0.5333 | **1.0000** | 8245.2 |
| `crag_langgraph_mcp_dpo` | **0.8838** | **0.8524** | 0.7697 | 0.8531 | **0.8000** | 0.8857 | **0.6000** | 0.8000 | 8407.9 |

- **SFT vs. DPO 对照结论**：
  - **SFT（`sft_agent`）** 在单轮同分布验证集上格式与拒答模仿极强（综合准确率 `95.83%`、端到端正则引用命中 `98.57%`、安全拒答 `100%`）；但在端到端 LangGraph 多节点推理中出现**模板过拟合（Template Collapse）**，倾向于机械套用训练集 `chosen` 句式仅摘录片段首句并触发冗余改写（`rewrites=1~2`），导致开放问答语义相关性（`Answer Rel. = 0.5651`）与事实忠实度（`Faithfulness = 0.6473`）显著下降。
  - **DPO（`dpo_agent`）** 在保持基座结构化多步推理与完整解释能力的前提下，通过成对负样本惩罚显著抑制了无依据引用与幻觉，使端到端 **Faithfulness（`0.8838`）**、**Answer Rel.（`0.8524`）** 与 **Tool/SQL Acc.（`0.6000`）** 全部达到五组最优，同时将页码引用忠实率从 `0.6714`（Base CRAG）提升至 **`0.8857`**（单轮评测集达 **`96.67%`**）。

![RAGAS 5-Way Ablation](eval/reports/ragas_ablation_chart.png)

---

## 4. 目录结构

```text
Agentic-RAG-MCP-Engine/
├── configs/                 # settings.yaml 与配置加载（默认指向 WSL2 + D 盘路径，可按环境修改）
├── scripts/                 # D 盘缓存环境变量、WSL2 Docker 安装与服务启动脚本
├── ingestion/               # 56 篇 arXiv PDF 抓取、PyMuPDF Parent-Child 分块、Qdrant 混合入库
├── inference_accel/         # ONNX 导出、TensorRT 11.5 FP16 编译、多后端运行器与基准压测
├── mcp_servers/             # FastMCP 三大服务（rag_mcp / sandbox_mcp / sql_mcp）与 DuckDB 构建
├── agents/                  # LangGraph CRAG 状态机、Prompt、MCP Client 与 E2E 测试
├── alignment/               # 1,200 对 DPO 数据构造、QLoRA SFT/DPO 微调与三路工具评测
├── api/                     # FastAPI + SSE 流式网关与 HITL 恢复接口
├── ui/                      # Streamlit 交互式前端（支持 Base / SFT / DPO 热切换）
└── eval/                    # 100 题评测集、RAGAS 5 组消融脚本与实验报告
```

---

## 5. 快速复现与启动（WSL2 / Linux）

> 如在自定义路径部署，请先按本机环境调整 [configs/settings.yaml](configs/settings.yaml) 与 [scripts/env_d_drive.sh](scripts/env_d_drive.sh) 中的模型权重及存储路径配置。

```bash
# 0. 安装依赖（可选分组：accel, agent, align, eval）
pip install -e ".[accel,agent,align,eval]"

# 1. 启动 Qdrant、构建沙箱镜像与语料/索引/TensorRT 引擎/DuckDB
docker compose up -d qdrant
docker build -t agentic-sandbox:py311 -f mcp_servers/Dockerfile.sandbox .
python ingestion/download_models.py
python ingestion/fetch_corpus.py
python ingestion/pdf_parser.py
python ingestion/build_index.py
python inference_accel/export_onnx.py
python inference_accel/build_trt_engine.py
python mcp_servers/init_analytics_db.py

# 2. （可选）构造偏好对并训练 SFT / DPO QLoRA 适配器（需先暂停 vLLM 释放显存）
python alignment/gen_dpo_pairs.py
python alignment/train_sft.py
python alignment/train_dpo.py

# 3. 启动 Qdrant + vLLM (AWQ + SFT/DPO 双 LoRA 热加载)
source scripts/env_d_drive.sh
bash scripts/start_services.sh

# 4. 分别启动 FastAPI SSE 网关 (127.0.0.1:8080) 与 Streamlit 前端 (127.0.0.1:8501)
python api/server.py
streamlit run ui/app.py

# 5. 运行全链路评测与 RAGAS 消融实验
python alignment/eval_tool_calling.py
python eval/run_ragas.py
```
