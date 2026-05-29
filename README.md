# ⚡ DeepSpeed vs Baseline: Efficient Transformer Training at Scale

> A rigorous benchmarking study comparing **Microsoft DeepSpeed ZeRO-2** against standard HuggingFace Trainer for fine-tuning DistilBERT on text classification — measuring GPU memory consumption, training throughput, and model convergence under identical conditions.

---

## Overview

This project provides a controlled, reproducible benchmark comparing two training paradigms for fine-tuning a transformer model on a multi-class text classification task:

| Aspect | Baseline | DeepSpeed ZeRO-2 |
|---|---|---|
| **Framework** | PyTorch + HuggingFace Trainer | DeepSpeed Native Engine |
| **Optimization** | Standard AdamW | ZeRO Stage 2 (gradient & param partitioning) |
| **Precision** | FP16 (via HF AMP) | FP16 (managed by DeepSpeed) |
| **Memory Strategy** | Single device, full state | Partitioned optimizer states + gradients |
| **Purpose** | Baseline reference | Memory efficiency & throughput gains |

Both runs use **identical hyperparameters**, the same dataset split, and the same hardware — ensuring any observed differences are attributable solely to the optimization framework.

---

## Motivation

Training large language models and fine-tuning transformers is increasingly bottlenecked by GPU memory, not compute. DeepSpeed's ZeRO (Zero Redundancy Optimizer) family of techniques directly addresses this by eliminating memory redundancy across the training pipeline.

This notebook answers the practical question:

> *"For a single-GPU fine-tuning workflow on a commodity cloud GPU (T4, 16 GB), what are the concrete gains of adopting DeepSpeed ZeRO-2 over standard HuggingFace training?"*

---


---

## Experimental Setup

### Dataset

| Property | Value |
|---|---|
| **Dataset** | AG News (`ag_news` via HuggingFace Datasets) |
| **Task** | 4-class text classification (World, Sports, Business, Tech) |
| **Training samples** | 14,000 (subset of 120,000 total) |
| **Evaluation samples** | ~4,666 (1/3 of training subset) |
| **Max sequence length** | 128 tokens |

### Model

| Property | Value |
|---|---|
| **Architecture** | DistilBERT (`distilbert-base-uncased`) |
| **Parameters** | ~67M |
| **Head** | Linear classifier (4 output classes) |
| **Pretrained weights** | HuggingFace Hub |

### Hyperparameters (Identical for Both Runs)

| Hyperparameter | Value |
|---|---|
| Batch size | 32 |
| Learning rate | 2e-5 |
| Epochs | 2 |
| Warmup steps | 500 |
| Weight decay | 0.01 |
| Seed | 42 |
| Precision | FP16 |

### Hardware

| Component | Specification |
|---|---|
| **GPU** | NVIDIA Tesla T4 |
| **VRAM** | 16 GB |
| **Platform** | Kaggle Notebooks |
| **Estimated runtime** | ~20–25 minutes (both runs combined) |

---

## DeepSpeed Configuration

The DeepSpeed ZeRO Stage 2 configuration used in this experiment:

```json
{
  "zero_optimization": {
    "stage": 2,
    "allgather_partitions": true,
    "allgather_bucket_size": 2e8,
    "reduce_scatter": true,
    "reduce_bucket_size": 2e8,
    "overlap_comm": true,
    "contiguous_gradients": true
  },
  "fp16": {
    "enabled": true,
    "loss_scale": 0,
    "loss_scale_window": 1000,
    "initial_scale_power": 16,
    "hysteresis": 2,
    "min_loss_scale": 1
  },
  "optimizer": {
    "type": "AdamW",
    "params": {
      "lr": 2e-5,
      "betas": [0.9, 0.999],
      "eps": 1e-8,
      "weight_decay": 0.01
    }
  },
  "gradient_clipping": 1.0,
  "train_micro_batch_size_per_gpu": 32,
  "gradient_accumulation_steps": 1
}
```

**ZeRO Stage 2** partitions:
- ✅ Optimizer states (Stage 1)
- ✅ Gradients (Stage 2 addition)
- ❌ Model parameters (reserved for Stage 3)

---

## Results & Key Findings

The table below summarizes the benchmark results across both training runs:

| Metric | Baseline (HF Trainer) | DeepSpeed ZeRO-2 | Improvement |
|---|---|---|---|
| **Training Time (s)** | measured | measured | speedup factor |
| **Peak GPU Memory (GB)** | measured | measured | % VRAM reduction |
| **Final Training Loss** | measured | measured | — |
| **Evaluation Loss** | measured | N/A (native path) | — |

> **Note:** Exact numeric values are populated at runtime during notebook execution. Results will vary based on hardware and environment. The comparison CSV at `outputs/comparison.csv` contains the precise figures from your run.

### Summary Insights

The notebook prints a full key-findings summary at the end of execution:


## Visualizations

The notebook automatically generates a three-panel comparison figure (`outputs/comparison_plots.png`):

1. **Peak GPU Memory (GB)** — Bar chart comparing maximum VRAM usage between runs
2. **Training Time (seconds)** — Wall-clock time for full training
3. **Training Loss Curves** — Step-by-step loss trajectories overlaid for both runs

TensorBoard logs are written to `outputs/runs/` and can be visualized via:

```bash
tensorboard --logdir outputs/runs/
```

Logged metrics include:
- `train/loss` — per-step training loss
- `gpu/mem_allocated_gb` — live GPU memory allocated
- `gpu/mem_reserved_gb` — GPU memory reserved by PyTorch allocator

---

## How to Reproduce

### Option 1: Kaggle (Recommended)

1. Upload `deepspeed_baseline_comparison.ipynb` to a Kaggle notebook
2. Enable **GPU T4 x2** accelerator
3. Set **Internet ON** (required for dataset and model downloads)
4. Click **Run All**

### Option 2: Local / Colab

```bash
# Clone the repository
git clone https://github.com/basantapokharel/deepspeed-zero2-vs-baseline-distilbert-benchmark.git
cd deepspeed-zero2-vs-baseline-distilbert-benchmark

# Install dependencies
pip install deepspeed==0.14.4 transformers==4.44.2 accelerate==0.33.0 \
            numpy==1.26.4 pandas==2.2.2 mpi4py --no-cache-dir

# Launch Jupyter
jupyter notebook deepspeed_baseline_comparison.ipynb
```

> **Important:** After the first cell installs packages, **restart the kernel** before proceeding to the next cell.

### Optional: Push Models to HuggingFace Hub

Set your token and enable push in the config:

```python
Config.HF_TOKEN   = "hf_your_token_here"
Config.PUSH_TO_HUB = True
```

---

## Dependencies

| Package | Version |
|---|---|
| `deepspeed` | 0.14.4 |
| `transformers` | 4.44.2 |
| `accelerate` | 0.33.0 |
| `torch` | ≥ 2.0 (CUDA-enabled) |
| `numpy` | 1.26.4 |
| `pandas` | 2.2.2 |
| `mpi4py` | latest |
| `datasets` | latest (HuggingFace) |
| `matplotlib` | latest |
| `seaborn` | latest |
| `tensorboard` | latest |

---

## Insights & Takeaways

### Why DeepSpeed ZeRO-2 Works

1. **Optimizer State Partitioning (Stage 1):** Adam maintains first and second moment estimates — 2× the model size in fp32. ZeRO distributes these across processes/devices, drastically reducing per-device overhead.

2. **Gradient Partitioning (Stage 2):** Rather than every device holding a full gradient buffer, each device holds only its assigned shard. Communication happens via `reduce_scatter` and `allgather` collectives.

3. **FP16 Managed by DeepSpeed:** Loss scaling, dynamic scaling windows, and overflow detection are handled natively by the DeepSpeed engine — avoiding conflicts with HuggingFace Trainer's AMP wrapper.

4. **Contiguous Gradient Buffers:** Setting `contiguous_gradients: true` packs gradient tensors into a contiguous memory block, reducing memory fragmentation and improving `reduce_scatter` efficiency.

### Practical Implications

- **Larger batch sizes become feasible** on the same hardware after VRAM is freed
- **Single-GPU users benefit** from ZeRO-2 even without multi-GPU setups via CPU offload extensions (ZeRO-Offload)
- **Convergence is unaffected** — both runs target the same loss landscape with identical learning dynamics

---

## Outputs

After a full notebook run, the following files are generated under `/tmp/ds_comparison/` (or your configured `BASE_DIR`):

| File | Description |
|---|---|
| `comparison.csv` | Tabular results: time, memory, loss for both runs |
| `comparison_plots.png` | Three-panel benchmark visualization |
| `runs/baseline/` | TensorBoard event files for baseline run |
| `runs/deepspeed/` | TensorBoard event files for DeepSpeed run |
| `baseline/` | Saved DistilBERT model + tokenizer (standard) |
| `deepspeed/` | Saved DistilBERT model + tokenizer (DeepSpeed) |
| `deepspeed/ds_config.json` | Exact DeepSpeed config used for the run |
| `baseline/results.json` | Serialized benchmark metrics (baseline) |
| `deepspeed/results.json` | Serialized benchmark metrics (DeepSpeed) |

---





<p align="center">
  Built with 🤗 HuggingFace Transformers · ⚡ DeepSpeed · 🔥 PyTorch
</p>
