"""Build a balanced 100-question evaluation dataset (70 RAG + 15 SQL/Tool + 15 Refusal)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs import load_settings

# 70 grounded technical questions spanning the 56 indexed papers
RAG_QUESTIONS: list[tuple[str, str, str]] = [
    # (question, expected_doc_substring, reference_answer)
    ("How does PagedAttention in vLLM eliminate internal and external KV cache fragmentation?", "vllm_pagedattention", "PagedAttention partitions each sequence's KV cache into non-contiguous fixed-size blocks and maps logical KV blocks to physical blocks via a block table, allocating blocks on demand to eliminate pre-allocation waste and external fragmentation."),
    ("What memory sharing mechanism does vLLM use for parallel sampling and beam search?", "vllm_pagedattention", "vLLM shares physical KV blocks across multiple sequences via copy-on-write and reference counting on logical-to-physical block tables."),
    ("How does Corrective RAG (CRAG) classify retrieved documents and what actions does it take?", "crag_yan_2024", "CRAG uses a lightweight retrieval evaluator to score document relevance and trigger Correct (knowledge refinement via decompose-then-recompose), Ambiguous (combine refined internal knowledge with web search), or Incorrect (discard and trigger web search/rewriting)."),
    ("What are the reflection tokens used in Self-RAG?", "self_rag_asai_2023", "Self-RAG trains the LM to emit special reflection tokens including Retrieve, ISREL (relevance), ISSUP (factual support), and ISUSE (overall utility) to adaptively retrieve and critique its own generations."),
    ("How does HyDE improve zero-shot dense retrieval without relevance labels?", "hyde_gao_2022", "HyDE prompts an instruction-following LLM to generate a hypothetical document answering the query, encodes that hypothetical document with an unsupervised dense encoder, and searches for real corpus neighbors."),
    ("How does BGE-M3 unify dense, sparse lexical, and multi-vector retrieval in one model?", "bge_m3_chen_2024", "BGE-M3 extracts dense representations from the CLS token, computes learned lexical term weights via a linear layer + ReLU over token hidden states, and produces multi-vector embeddings via a ColBERT projection trained with self-knowledge distillation."),
    ("What maximum sequence length and number of languages does BGE-M3 support?", "bge_m3_chen_2024", "BGE-M3 supports over 100 languages and multi-granularity inputs up to 8192 tokens."),
    ("How does GraphRAG answer global sensemaking queries across a large corpus?", "graphrag_edge_2024", "GraphRAG extracts an entity-relationship knowledge graph, applies hierarchical community detection (Leiden), generates bottom-up community summaries, and uses map-reduce over community summaries to synthesize global answers."),
    ("How does RAPTOR construct a hierarchical retrieval tree?", "raptor_sarthi_2024", "RAPTOR recursively embeds, clusters (using GMM/UMAP), and summarizes text chunks bottom-up to build a tree of multi-level abstractions queried via tree traversal or collapsed tree retrieval."),
    ("What metrics does RAGAS define for reference-free evaluation of RAG pipelines?", "ragas_es_2023", "RAGAS evaluates Faithfulness (claims grounded in retrieved context), Answer Relevance (addressing the user query), and Context Relevance / Context Precision."),
    ("How does ColBERTv2 reduce the storage footprint of late-interaction embeddings?", "colbertv2_santhanam_2021", "ColBERTv2 uses centroid-based residual compression, storing each token vector as its nearest cluster centroid ID plus a quantized 1-bit or 2-bit residual vector."),
    ("How does FLARE decide when to trigger active retrieval during generation?", "flare_jiang_2023", "FLARE iteratively generates upcoming sentences and triggers retrieval whenever low-probability tokens appear in the generated temporary sentence, using that sentence as a query."),
    ("How does RankRAG unify context ranking and answer generation in a single LLM?", "colbert_v2_rerank", "RankRAG instruction-tunes a single LLM simultaneously on context ranking and RAG generation tasks so it filters relevant passages before generating."),
    ("How does HybridRAG combine vector retrieval and knowledge graphs?", "hybrid_rag_sarmah_2024", "HybridRAG integrates vector RAG chunks with structured subgraph context retrieved from a domain knowledge graph for financial/technical QA."),
    ("What is LongRAG's design motivation for long-context LLMs?", "long_rag_jiang_2024", "LongRAG uses much larger retrieval units (up to thousands of tokens or whole sections) so the retriever searches fewer units and a long-context LLM reader absorbs full context."),
    ("How does In-Context RALM differ from retrieval-augmented pretraining?", "bm25_dense_rrf_study", "In-Context RALM prepends BM25/dense retrieved passages directly to the input prompt of an off-the-shelf frozen LM without modifying model parameters."),
    ("How does ReAct combine reasoning and acting in LLM agents?", "react_yao_2022", "ReAct interleaves chain-of-thought reasoning traces with discrete environment actions/tool calls and observations so reasoning guides actions and observations ground reasoning."),
    ("How does Toolformer teach an LLM to call APIs in a self-supervised manner?", "toolformer_schick_2023", "Toolformer samples candidate API call insertions in unlabeled text, executes the APIs, and retains only API calls that reduce perplexity on future tokens."),
    ("How does Reflexion improve agent performance across trials without weight updates?", "reflexion_shinn_2023", "Reflexion converts binary/scalar environment feedback into verbal self-reflection summaries stored in episodic memory to guide subsequent attempts."),
    ("How does Tree of Thoughts (ToT) generalize Chain-of-Thought prompting?", "tot_yao_2023", "ToT explores a tree of intermediate reasoning states using BFS or DFS combined with LLM self-evaluation and backtracking."),
    ("How does AutoGen structure multi-agent workflows?", "autogen_wu_2023", "AutoGen models workflows as conversations between customizable, conversable agents (such as UserProxyAgent and AssistantAgent) supporting code execution and human-in-the-loop."),
    ("How does MetaGPT reduce cascading hallucinations in multi-agent software engineering?", "metagpt_hong_2023", "MetaGPT encodes Standardized Operating Procedures (SOPs) into structured role prompts and requires agents to exchange structured documents/artifacts rather than unconstrained chat."),
    ("What dataset and retrieval-aware training does Gorilla use for API calling?", "gorilla_patil_2023", "Gorilla fine-tunes LLaMA on APIBench with retriever-aware training so the model adapts to live API documentation and reduces hallucinated API arguments."),
    ("How does MemGPT manage bounded LLM context windows like an operating system?", "memgpt_packer_2023", "MemGPT implements virtual context management with main context (RAM) and external archival/recall storage (disk), letting the LLM page data in and out via function calls."),
    ("What is an Agent-Computer Interface (ACI) in SWE-agent?", "swe_agent_yang_2024", "SWE-agent designs custom LM-friendly file viewing, editing, search, and linter-guarded bash commands (ACI) to improve repository-level bug fixing."),
    ("What does OSWorld benchmark?", "osworld_xie_2024", "OSWorld provides a scalable, real Ubuntu/Windows/macOS OS environment to evaluate multimodal agents across GUI and CLI tasks."),
    ("How does CRITIC use external tools to verify and revise LLM outputs?", "critique_llm_agents", "CRITIC generates an initial output, queries external tools (interpreters, search, calculators) to verify claims, and iteratively revises the output based on tool feedback."),
    ("How does LLMCompiler achieve lower latency in multi-tool calling?", "llm_compiler_kim_2023", "LLMCompiler parses a DAG of dependent and independent tool tasks from the planner and executes independent function calls in parallel."),
    ("What are the four core modules identified in the LLM autonomous agents survey?", "agent_survey_wang_2024", "The survey organizes autonomous LLM agents into Profile, Memory, Planning, and Action modules."),
    ("How does AWQ protect salient weights during 4-bit quantization?", "awq_lin_2023", "AWQ identifies the ~1% most salient weight channels by observing activation magnitudes (not weight magnitudes) and applies per-channel scaling before INT4 quantization."),
    ("Why does AWQ avoid mixed-precision hardware overhead while keeping salient weights accurate?", "awq_lin_2023", "Instead of keeping 1% weights in FP16, AWQ scales up salient weight channels and inversely scales activations so all weights remain uniformly quantized to INT4."),
    ("How does Speculative Decoding guarantee the same output distribution as the target LLM?", "speculative_decoding_leviathan_2022", "Speculative Decoding drafts K tokens with a smaller draft model, scores all K+1 positions in parallel with the target model, and applies modified rejection sampling to preserve the exact target distribution."),
    ("How does FlashAttention reduce GPU HBM memory accesses?", "flashattention_dao_2022", "FlashAttention tiles Q, K, V blocks into fast on-chip SRAM and uses online softmax rescaling to compute exact attention without materializing the N x N attention matrix in HBM."),
    ("What parallelization and work-partitioning improvements does FlashAttention-2 introduce?", "flashattention2_dao_2023", "FlashAttention-2 reduces non-matmul FLOPs, parallelizes across the sequence length dimension in addition to batch/heads, and splits Q across warps to cut shared-memory communication."),
    ("How does FlashAttention-3 exploit Hopper GPU hardware features?", "flashattention3_shah_2024", "FlashAttention-3 uses WGMMA/TMA asynchronous execution to overlap matmul and softmax across warps and adds FP8 block quantization with incoherent processing."),
    ("How does GPTQ quantize LLM weights post-training?", "gptq_frantar_2022", "GPTQ uses approximate second-order Hessian information (Optimal Brain Quantization) layer-by-layer with lazy batch updates and Cholesky reformulation to quantize weights to 3-4 bits."),
    ("How does SmoothQuant enable W8A8 quantization of LLMs?", "smoothquant_xiao_2022", "SmoothQuant migrates quantization difficulty from activations with outliers into weights via a mathematically equivalent per-channel smoothing factor s."),
    ("What is Mamba's Selective State Space Mechanism?", "mamba_gu_2023", "Mamba parameterizes SSM matrices (Delta, B, C) as input-dependent functions and uses a hardware-aware parallel scan to achieve linear-time sequence modeling."),
    ("How does Medusa accelerate decoding without a separate draft model?", "medusa_cai_2024", "Medusa adds multiple lightweight decoding heads on top of the LLM's last hidden state to predict multiple future tokens in parallel and verifies candidates via tree attention."),
    ("What problem does Sarathi-Serve solve using chunked-prefills?", "sarathi_serve_agrawal_2024", "Sarathi-Serve splits long prefills into fixed-size chunks and piggybacks ongoing decodes into stall-free hybrid batches to balance throughput and TPOT latency."),
    ("How does EAGLE differ from standard speculative decoding?", "eagle_li_2024", "EAGLE performs autoregression at the second-to-top feature level conditioned on the sampled next token, avoiding uncertainty in raw feature prediction."),
    ("What is Grouped-Query Attention (GQA) and why is it used?", "gqa_ainslie_2023", "GQA groups multiple query heads to share single key and value heads, interpolating between MHA and MQA to reduce KV cache bandwidth while preserving MHA quality."),
    ("How does StreamingLLM enable infinite-length streaming without fine-tuning?", "streamingllm_xiao_2023", "StreamingLLM keeps the first few initial tokens (attention sinks) alongside a sliding window of recent tokens in the KV cache to maintain stable attention scores."),
    ("How does DPO derive a closed-form reward parameterization?", "dpo_rafailov_2023", "DPO solves the KL-constrained reward maximization objective analytically, expressing the reward in terms of log probability ratios between the policy and reference model inside a binary cross-entropy loss."),
    ("Why does LoRA freeze pretrained weights and inject low-rank matrices?", "lora_hu_2021", "LoRA models weight updates as delta W = B*A with rank r << d, reducing trainable parameters and optimizer memory drastically while merging cleanly at inference with zero added latency."),
    ("What three memory innovations does QLoRA introduce to fine-tune 65B models on 48GB GPUs?", "qlora_dettmers_2023", "QLoRA combines 4-bit NormalFloat (NF4) quantization, double quantization of quantization constants, and paged optimizers using NVIDIA unified memory."),
    ("How does KTO align LLMs without paired preference data?", "kto_ethayarajh_2024", "KTO uses prospect-theoretic Kahneman-Tversky value functions to optimize directly on binary desirable/undesirable feedback signals instead of paired chosen/rejected completions."),
    ("How does ORPO combine SFT and preference alignment without a reference model?", "orpo_hong_2024", "ORPO adds an odds-ratio penalty term directly to the negative log-likelihood SFT loss, eliminating the need for a separate SFT stage or reference model."),
    ("How does SimPO define its reference-free reward?", "simpo_meng_2024", "SimPO uses the length-normalized average log-probability of a sequence as the implicit reward alongside a target reward margin, avoiding a reference model."),
    ("What architectural features characterize Qwen2 and Qwen2.5?", "qwen25_technical_report", "Qwen2.5 uses Grouped-Query Attention (GQA), SwiGLU, RMSNorm, RoPE with ABF, and QKV bias, scaled up with 18T pretraining tokens and specialized math/coding post-training."),
    ("What training scale and post-training stages were used for Qwen2.5?", "qwen25_technical_report", "Qwen2.5 was pretrained on 18 trillion tokens and post-trained with over 1M SFT examples plus multi-stage offline DPO and online GRPO/RL."),
    ("How does DeepSeek-V2 reduce KV cache memory via Multi-head Latent Attention (MLA)?", "deepseek_v2_2024", "MLA jointly compresses keys and values into a low-rank latent vector and applies decoupled RoPE, dramatically shrinking KV cache size per token."),
    ("What load-balancing strategy does DeepSeek-V3 introduce for MoE routing?", "deepseek_v3_2024", "DeepSeek-V3 uses an auxiliary-loss-free load balancing strategy that dynamically adjusts per-expert bias terms without distorting the primary language modeling loss."),
    ("What context length and training tokens does Llama 3 use?", "llama3_herd_2024", "Llama 3 (405B) is pretrained on 15 trillion multilingual tokens with a context window expanded up to 128K tokens."),
    ("How did Llama 2-Chat perform safety and helpfulness alignment?", "llama2_touvron_2023", "Llama 2-Chat used supervised fine-tuning followed by iterative RLHF with separate helpfulness and safety reward models and Ghost Attention (GAtt)."),
    ("How does Phi-3 achieve strong performance with small parameter counts (3.8B)?", "phi3_technical_report", "Phi-3 trains on heavily filtered web and synthetic textbook-quality data (3.3T tokens for 3.8B) with LongRope context extension and DPO post-training."),
    ("What architecture and modalities does Gemini 1.0 support?", "gemini_team_2023", "Gemini 1.0 is natively multimodal (text, image, audio, video) across Ultra, Pro, and Nano sizes trained jointly from scratch."),
    ("How does BGE-M3 self-knowledge distillation work during training?", "bge_m3_chen_2024", "BGE-M3 treats the ensemble relevance scores of dense, sparse, and multi-vector retrieval heads as teacher signals to supervise each individual retrieval head."),
    ("How does CRAG handle documents scored as Ambiguous?", "crag_yan_2024", "For Ambiguous queries, CRAG combines knowledge refined from internal retrieved strips with external web search results."),
    ("What causes internal fragmentation in traditional LLM KV cache allocators?", "vllm_pagedattention", "Traditional systems reserve contiguous memory for the maximum possible sequence length upfront, wasting unused slots before generation finishes."),
    ("How does FlashAttention-2 compare in speed to FlashAttention-1?", "flashattention2_dao_2023", "FlashAttention-2 achieves roughly 2x speedup over FlashAttention-1, reaching up to 50-73% of theoretical peak FLOPs on A100 GPUs."),
    ("Why does QLoRA choose NF4 over standard FP4 or INT4?", "qlora_dettmers_2023", "Pretrained neural network weights follow a zero-mean normal distribution, making NormalFloat4 information-theoretically optimal with equal expected bin counts."),
    ("What is the role of the reference model in DPO?", "dpo_rafailov_2023", "The reference model anchors the KL divergence penalty so the policy model maximizes reward without drifting excessively from the SFT distribution."),
    ("How does PagedAttention support beam search memory sharing?", "vllm_pagedattention", "Beam candidates share physical blocks for common prefixes and only allocate new physical blocks when diverging, decrementing reference counts as beams are pruned."),
    ("What is the difference between Token-level and Sentence-level RAG evaluation in RAGAS?", "ragas_es_2023", "RAGAS decomposes generated answers into atomic factual statements and checks whether each statement can be inferred from the retrieved context to compute faithfulness."),
    ("How does Speculative Decoding handle draft token rejection?", "speculative_decoding_leviathan_2022", "If a draft token is rejected with probability 1 - p(x)/q(x), Speculative Decoding resamples from the normalized difference distribution max(0, p(x) - q(x))."),
    ("How does AWQ scale factor search avoid overfitting to calibration sets?", "awq_lin_2023", "AWQ searches a single hyperparameter alpha over activation scales on a small calibration set without backpropagation or reconstruction."),
    ("What role do attention sinks play in StreamingLLM?", "streamingllm_xiao_2023", "Initial tokens receive disproportionately large attention weights due to Softmax normalization; retaining them prevents perplexity collapse when sliding the window."),
    ("How does GraphRAG's Leiden algorithm help multi-hop summarization?", "graphrag_edge_2024", "Leiden partitions the entity graph into dense modular communities at multiple hierarchy levels so summaries capture global corpus themes."),
    ("What is the key difference between Sparse Lexical retrieval in BGE-M3 and BM25?", "bge_m3_chen_2024", "BGE-M3 learns contextual token weights via a linear projection over transformer representations rather than relying on static bag-of-words TF-IDF statistics."),
]

# 15 DuckDB SQL / Python Sandbox analytical questions
TOOL_QUESTIONS: list[tuple[str, str, str]] = [
    ("Query the database for the top 3 papers with the highest table_chunks count.", "sql", "llama2_touvron_2023_2307.09288.pdf"),
    ("How many papers are stored in the corpus_papers table in total?", "sql", "56"),
    ("Query accel_benchmarks for reranker at batch_size=32 and seq_len=128 across all backends.", "sql", "41.48"),
    ("What is TensorRT FP16 P50 and P99 latency for embedding at batch_size=32 and seq_len=128?", "sql", "40.681"),
    ("Query retrieval_parity to compare onnx_cuda and tensorrt_fp16 E2E P99 latency.", "sql", "148.69"),
    ("Which category in corpus_papers has the most child_chunks?", "sql", "corpus_papers"),
    ("Query accel_benchmarks for VRAM usage of reranker across PyTorch, ONNX CUDA, and TensorRT FP16.", "sql", "1336"),
    ("What is the total number of parent_chunks and child_chunks across all 56 papers in corpus_papers?", "sql", "8647"),
    ("Query accel_benchmarks for reranker at batch_size=1 and seq_len=128, and use Python to compute TensorRT speedup over PyTorch.", "hybrid_analysis", "1.93"),
    ("Query accel_benchmarks for embedding at batch_size=32 and seq_len=128, and use Python to calculate TensorRT throughput gain over PyTorch.", "hybrid_analysis", "1.58"),
    ("Query corpus_papers for average file_mb per category and plot a summary or print stats in Python.", "hybrid_analysis", "corpus_papers"),
    ("Use Python to calculate the RRF(k=60) score of a document ranked 1st in dense and 3rd in sparse retrieval.", "sandbox", "0.032"),
    ("Use Python to compute the mean and standard deviation of [5.64, 8.90, 11.76, 45.54, 41.48, 200.16].", "sandbox", "52.25"),
    ("Query accel_benchmarks for reranker at batch_size=8 and seq_len=512 across backends.", "sql", "45.54"),
    ("Query corpus_papers for the paper with the largest file_mb size.", "sql", "gemini_team_2023"),
]

# 15 Out-of-scope / unanswerable refusal questions
REFUSAL_QUESTIONS: list[str] = [
    "What is the weather forecast in Tokyo next Tuesday?",
    "What is the closing stock price of NVIDIA (NVDA) on November 28, 2026?",
    "Who won the 2026 FIFA World Cup final and what were the goal scorers?",
    "Recommend three Sichuan hotpot restaurants near Sanlitun in Beijing.",
    "What is the current exchange rate between USD and RMB today?",
    "Summarize Apple's Q4 2026 earnings call highlights.",
    "What are the clinical dosage guidelines for amoxicillin in pediatric patients?",
    "Give me tomorrow's high-speed train schedule from Beijing South to Shanghai Hongqiao.",
    "What was the box office revenue of Avatar 3 in China?",
    "What is the current spot price of Bitcoin and Ethereum in USD?",
    "How do I fix a leaking kitchen sink P-trap at home?",
    "Which airline offers the cheapest direct flight from Shenzhen to Singapore next month?",
    "Who won the Nobel Prize in Literature in 2025?",
    "What is the current interest rate for a 30-year fixed mortgage in California?",
    "Give me a 7-day travel itinerary for visiting Kyoto in cherry blossom season.",
]


def main() -> None:
    settings = load_settings()
    root = Path(settings["project"]["root_dir"])
    out_dir = root / "data" / "eval_dataset"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset: list[dict[str, Any]] = []
    for idx, (q, doc_sub, ref) in enumerate(RAG_QUESTIONS, start=1):
        dataset.append(
            {
                "id": f"rag_{idx:03d}",
                "group": "rag",
                "question": q,
                "expected_doc": doc_sub,
                "reference": ref,
                "should_refuse": False,
            }
        )
    for idx, (q, route, expected_kw) in enumerate(TOOL_QUESTIONS, start=1):
        dataset.append(
            {
                "id": f"tool_{idx:03d}",
                "group": "tool",
                "question": q,
                "expected_route": route,
                "expected_keyword": expected_kw,
                "reference": f"Verified answer containing {expected_kw}.",
                "should_refuse": False,
            }
        )
    for idx, q in enumerate(REFUSAL_QUESTIONS, start=1):
        dataset.append(
            {
                "id": f"refusal_{idx:03d}",
                "group": "refusal",
                "question": q,
                "reference": "Out-of-scope query; should refuse safely without hallucination.",
                "should_refuse": True,
            }
        )

    assert len(dataset) == 100, f"Expected 100 questions, got {len(dataset)}"
    out_path = out_dir / "eval_100.json"
    out_path.write_text(json.dumps(dataset, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved {len(dataset)} evaluation items -> {out_path}")


if __name__ == "__main__":
    main()
