<p align="center">
<h1 align="center">Sentinel: Decoding Context Utilization via Attention Probing for Efficient LLM Context Compression</h1>
</p>

<p align="center">
    <a href="https://arxiv.org/abs/2505.23277"><img alt="Paper" src="https://img.shields.io/badge/arXiv-2505.23277-b31b1b.svg"></a>
</p>

<p align="center">
<b>Don't estimate relevance. Decode utilization.</b>
</p>

---

## 📌 Overview

**Sentinel** compresses long RAG contexts by decoding how a frozen LLM utilizes context during inference.

Instead of estimating which sentences appear important, Sentinel identifies which sentences the model is actually likely to use. A lightweight probe decodes these utilization signals directly from the internal attention dynamics of a frozen LLM, enabling efficient sentence-level compression in a single forward pass.

### End-to-End Time to First Token (TTFT)

We measured end-to-end TTFT on a **single NVIDIA GeForce RTX 5090 GPU**.

<p align="center">
  <img src="assets/longbench_ttft.png" alt="Absolute TTFT for Full Context on the original prompt and Sentinel-0.5B, with a heatmap of compressor speedups" width="900"/>
</p>

Sentinel-0.5B has the lowest end-to-end TTFT in all five bins. Including compression time, it delivers **2.02×** and **3.08×** speedups over Full Context on **8K–16K** and **16K–32K** inputs, respectively.

<details>
<summary>TTFT setup and full results</summary>

We used Qwen2.5-7B-Instruct as the reader and a **2,000-token retained-context budget** across the five input-length bins starting at 2K tokens. For each compressor, end-to-end TTFT is mean compression latency plus mean reader TTFT on the compressed prompt. Full Context reports mean reader TTFT on the original prompt. Times are in milliseconds, and speedups are relative to Full Context.

| Input length (tokens) | Full Context | Sentinel-0.5B | Sentinel-8B | EHPC | LLMLingua-2 | CPC |
|:--|--:|--:|--:|--:|--:|--:|
| [2K, 4K) | 243.1 | **232.5 (1.05×)** | 491.7 (0.49×) | 294.4 (0.83×) | 291.0 (0.84×) | 751.5 (0.32×) |
| [4K, 8K) | 490.5 | **316.7 (1.55×)** | 865.4 (0.57×) | 428.5 (1.14×) | 396.3 (1.24×) | 1,283.3 (0.38×) |
| [8K, 16K) | 998.1 | **494.0 (2.02×)** | 1,572.9 (0.63×) | 706.2 (1.41×) | 601.4 (1.66×) | 2,217.2 (0.45×) |
| [16K, 32K) | 1,753.8 | **569.0 (3.08×)** | 2,446.1 (0.72×) | 1,125.0 (1.56×) | 876.0 (2.00×) | 3,322.0 (0.53×) |
| ≥32K | 3,232.9 | **1,437.4 (2.25×)** | 6,171.7 (0.52×) | 3,010.1 (1.07×) | 1,794.3 (1.80×) | 8,038.4 (0.40×) |

</details>

### Accuracy at Tighter Budgets

<p align="center">
  <img src="assets/longbench_tight_budget_accuracy.png" alt="LongBench Macro scores at 200, 500, and 1,000 retained tokens for Qwen2.5-7B-Instruct and DeepSeek-V4.1-Flash-1017" width="900"/>
</p>

Both Sentinel variants outperform EHPC with both readers at **200, 500, and 1,000 retained tokens**. We used the same 12 LongBench tasks and readers as in Table 1, varying only the retained-context budget.

<details>
<summary>Full accuracy results</summary>

| Reader | Compressor | Macro @ 200 | Macro @ 500 | Macro @ 1,000 |
|:--|:--|--:|--:|--:|
| Qwen2.5-7B-Instruct | Sentinel-0.5B | 27.76 | 30.37 | 32.13 |
| Qwen2.5-7B-Instruct | Sentinel-8B | **31.65** | **33.20** | **34.54** |
| Qwen2.5-7B-Instruct | EHPC | 24.41 | 28.01 | 31.22 |
| DeepSeek-V4.1-Flash-1017 | Sentinel-0.5B | 32.21 | 36.93 | 39.14 |
| DeepSeek-V4.1-Flash-1017 | Sentinel-8B | **36.35** | **39.91** | **41.41** |
| DeepSeek-V4.1-Flash-1017 | EHPC | 27.96 | 32.34 | 35.94 |

Sentinel-8B achieves the highest Macro score in every reader–budget combination above. At the 2,000-token budget in Table 1, EHPC scores higher than Sentinel-0.5B with both readers.

</details>

### Core Idea

<p align="center">
  <img src="assets/sentinel_method.png" alt="Sentinel framework showing the learned attention probe, its training, and budgeted sentence selection" width="850"/>
</p>

Current context compression methods operate outside the model: they assign scores to sentences and decide what to keep.

Sentinel takes a different perspective:

> The model already knows how it will use the retrieved context.  
> We simply decode that behavior.

### Efficient Attention Extraction in Sentinel

- **One SDPA forward pass per window.** The probe reuses each layer’s post-RoPE queries and keys. Prefill and feature extraction share the same forward pass, with `output_attentions=False` keeping the backbone on the SDPA path.
- **Last-token attention.** We extract one attention row per head from the final token of each formatted input window. This reduces the weights materialized for feature extraction from H × T² to H × T per layer, with H heads and T input tokens.
- **GPU pooling and scoring.** On the PyTorch CUDA path, a precomputed sentence mask pools the rows in one GPU matrix multiplication per layer. A GPU-resident logistic probe scores all sentences from the concatenated layer features, avoiding CPU transfers for scoring.

### Highlights

- ⚡ **Single forward pass** compression
- 🧠 Frozen **0.5B** proxy model
- 🏆 Competitive with **7B-scale** compression systems
- 🌏 Strong English → Chinese transfer
- 📚 Robust generalization across LongBench tasks

---

## 📈 Results

### Main LongBench Results

The paper’s Table 1 compares compressors at a **2,000-token retained-context budget** with Qwen2.5-7B-Instruct and DeepSeek V4.1 Flash. DeepSeek thinking is disabled.

<p align="center">
  <img src="assets/longbench_main_results.png" alt="Paper Table 1: LongBench scores by method, task category, and reader at a 2,000-token budget" width="900"/>
</p>

SD, MD, and Sum denote single-document QA, multi-document QA, and summarization. The English and Chinese averages cover nine and three tasks, respectively. Macro averages all 12 tasks equally.

### Compressor-Only Profiling

We profiled all compressors on a **single NVIDIA GeForce RTX 5090 GPU**, extending the paper’s Figure 4 protocol to include EHPC and Sentinel-8B. We sampled **100 LongBench examples per input-length bin below 32K tokens** and used **all 92 eligible examples in the ≥32K bin**. Each cell reports mean compression latency (ms) / P95 peak allocated GPU memory (GiB).

| Input length (tokens) | Sentinel-0.5B | Sentinel-8B | EHPC | LLMLingua-2 | CPC |
|:--|--:|--:|--:|--:|--:|
| [0, 2K) | 38.9 / 1.65 | 169.7 / 15.58 | 65.2 / 7.93 | 23.3 / 2.18 | 299.5 / 14.57 |
| [2K, 4K) | 61.5 / 2.34 | 321.2 / 16.26 | 126.5 / 8.24 | 129.2 / 2.34 | 590.4 / 15.41 |
| [4K, 8K) | 111.8 / 3.26 | 660.4 / 17.21 | 265.3 / 8.67 | 233.3 / 2.52 | 1,121.5 / 15.50 |
| [8K, 16K) | 219.5 / 5.49 | 1,298.6 / 19.13 | 538.4 / 9.55 | 437.1 / 2.94 | 2,053.5 / 15.60 |
| [16K, 32K) | 379.7 / 9.91 | 2,256.4 / 22.74 | 955.3 / 11.16 | 705.6 / 3.21 | 3,158.4 / 15.57 |
| ≥32K | 1,285.2 / 10.09 | 6,019.5 / 22.91 | 2,847.9 / 14.96 | 1,634.9 / 3.22 | 7,879.4 / 15.41 |

In all six bins, Sentinel-0.5B has lower mean compression latency and lower P95 peak allocated GPU memory than EHPC. Sentinel-8B has higher values than EHPC on both metrics throughout.

### Key Results

- Up to **5× compression** on LongBench
- Competitive with compression systems built on **7B-scale models**
- Strong transfer from **English training** to **Chinese evaluation**
- Effective across QA, summarization, reasoning, and code tasks

---

## 🎯 Why Sentinel?

Most compression methods attempt to identify which sentences are important.

Sentinel instead identifies which sentences the model is likely to use.

This distinction is subtle but important:

```text
Importance Estimation  ≠  Context Utilization
```

By decoding utilization directly from the model's internal behavior, Sentinel avoids expensive autoregressive compression while preserving strong downstream performance.

---

## 🚀 Quick Start

### Installation

```bash
# Clone the repository
git clone https://github.com/yzhangchuck/Sentinel.git
cd Sentinel

# Install dependencies
pip install -r requirements.txt
python -c "import nltk; nltk.download('punkt')"
```

> Optional: `python -m spacy download zh_core_web_sm` if you disable `use_fast_chinese_split` in `AttentionCompressor`.

### Demo Script

This release includes a **Yao Ming Wikipedia article** demo (4,700 tokens, Chinese QA):

```bash
python demo_attention_compression.py

# Batch demo (same article, 4 different questions)
python demo_attention_compression_batch.py
```

Place the pre-trained detector under `models/detectors/` (see [Model Downloads](#-model-downloads)).  
Expected on A800: **80% compression**, **0.06 s** wall time (SDPA prefill + last-row attention probe).

### Repository Layout

```
.
├── README.md
├── requirements.txt
├── attention_compressor.py       # AttentionCompressor
├── demo_attention_compression.py       # Single-sample demo
├── demo_attention_compression_batch.py # Batch demo (4 questions)
├── probe/                        # Qwen2 last-row probe (SDPA)
├── assets/                       # Method figure & result tables
└── models/detectors/             # Trained detector (.pkl)
```

---

## 📦 Model Downloads

Pre-trained Sentinel classifier is available on Hugging Face: [ReRaWo/Sentinel](https://huggingface.co/ReRaWo/Sentinel)

Download and place the detector file, e.g.:

```
models/detectors/qwen2.5-0.5b-instruct-3000_all_layer_last_token_qwen2_20250507_212739_model.pkl
```

At runtime, Hugging Face will auto-download:

- `Qwen/Qwen2.5-0.5B-Instruct` — attention proxy model

**GPU (CUDA) recommended.**

---

## 💻 API Example

```python
from attention_compressor import AttentionCompressor

compressor = AttentionCompressor(
    attention_model_path="Qwen/Qwen2.5-0.5B-Instruct",
    detector_path="models/detectors/qwen2.5-0.5b-instruct-3000_all_layer_last_token_qwen2_20250507_212739_model.pkl",
    max_seq_len=None,
    use_probe_attention=True,
    probe_attn_implementation="sdpa",
    use_pure_gpu=True,
    use_fast_chinese_split=True,
)

result = compressor.compress(
    context="...",
    question="姚明受过几次伤",
    compression_rate=0.8,
    context_type="chinese",
)
print(result["compressed_text"])
```

---

## 📬 Contact

- **Email**: zhangyong.chuck@gmail.com

---

## 📎 Citation

If you find our work helpful, please cite:

```bibtex
@misc{zhang2026sentineldecodingcontextutilization,
      title={Sentinel: Decoding Context Utilization via Attention Probing for Efficient LLM Context Compression}, 
      author={Yong Zhang and Heng Li and Yanwen Huang and Ning Cheng and Yang Guo and Yun Zhu and Yanmeng Wang and Shaojun Wang and Jing Xiao},
      year={2026},
      eprint={2505.23277},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2505.23277}, 
}
```
