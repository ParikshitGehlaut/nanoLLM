# nanoLLM

A minimal, high-performance PyTorch implementation for pretraining autoregressive language models, scaled across 8x AMD Instinct MI300X GPUs.

---

## Benchmark & Training Results

> **Shared Setup:** **8x AMD Instinct MI300X (BF16)** · `524,288` tokens/step (`B=64`, `T=1024`, DDP RCCL) · `torch.compile` · Fused AdamW

| Milestone | Model | Params | Run | Throughput (Mean / Med) | Step Time | Val Loss | Key Change |
|:---|:---|:---:|:---:|:---:|:---:|:---:|:---|
| [`v0.1.0`](https://github.com/ParikshitGehlaut/nanoLLM/releases/tag/v0.1.0) | GPT-2 | 124.5M | 4 ep (~28m) | 2.29M / 2.32M tok/s | 244.5 ms *(225.7 med)* | **3.101** *(step 6671)* | `LayerNorm` + learned `wpe` baseline (`3.049` train) |
| [`723c234`](https://github.com/ParikshitGehlaut/nanoLLM/commit/723c234) | GPT-2 | 124.5M | 5m | 2.41M / 2.41M tok/s | 218.0 ms *(217.3 med)* | **3.791** *(step 1000)* | `RMSNorm` (`+4.17%` mean tok/s vs `v0.1.0`) |
| [`63bf115`](https://github.com/ParikshitGehlaut/nanoLLM/commit/63bf115) | GPT-2 | 123.7M | 5m | 2.28M tok/s | 230.0 ms | **3.631** *(step 1000)* | Complex `RoPE` (`-0.159` val vs `723c234`) |
| [`208bb0e`](https://github.com/ParikshitGehlaut/nanoLLM/commit/208bb0e) | GPT-2 | 123.7M | 10m | 2.27M / 2.29M tok/s | 231.4 ms *(228.6 med)* | **3.296** *(step 2250)* | Param/FLOPs logging (`1,943 TFLOP/s` mean) |
| [`ec215f7`](https://github.com/ParikshitGehlaut/nanoLLM/commit/ec215f7) *(latest)* | Dense | 152.8M | 4 ep (~25m) | **2.48M / 2.51M tok/s** | **212.2 ms** *(209.0 med)* | **3.163** *(step 6671)* | Untied `lm_head=0` + `bias=False` + GQA `4:12` + SwiGLU (`2048`) + real `RoPE` (`250.3`/GPU med) |

* **4-Epoch Token Budget**: `~3.50B` tokens (`6,672` steps across `4` epochs over `16` ClimbMix train shards).
* **Full 4-Epoch Gains (`ec215f7` vs. `v0.1.0`)**: **`+8.20%` mean (`+8.00%` median) tokens/sec** (`2,479,030` vs. `2,291,221` tok/s), **`1,978.6 TFLOP/s` mean / `2,002.3 TFLOP/s` median (`250.3`/GPU)**, **`2,650,265` peak tok/s (`2,115.3 TFLOP/s`)**, and `0` TorchInductor complex-op warnings (`3.109` train / `3.163` val @ Step `6670–6671`).

---

## Training, Validation & Throughput Plots

![nanoLLM Benchmarks Across Changes](assets/latest_changes_comparison.png)

---

## Model Architecture & Hyperparameters

| Hyperparameter | Value | Description |
|:---|:---:|:---|
| **Parameters ($N$)** | 152,783,616 (~152.8M) | Untied `wte` + `lm_head` (`38.6M` each), GQA (`4` KV heads), SwiGLU (`hidden_dim=2048`), `bias=False` |
| **FLOPs / Token** | 798,147,072 (~798.1M) | `6 * N_matmul + 12 * L * H * D_h * T` via `GPTConfig.get_nparams_and_flops` |
| **Layers ($L$)** | 12 | Transformer decoder blocks |
| **Attention Heads ($H / H_{kv}$)** | 12 Query / 4 KV | Grouped-Query Attention (GQA, `3:1` group ratio via `repeat_kv`, `64` dim/head) |
| **Feed-Forward (MLP)** | `SwiGLU` | `w1`, `w3`, `w2` (`hidden_dim = 2048`, `multiple_of = 256`, `bias=False`) matching `4D` GELU params |
| **Embedding Dimension ($D$)** | 768 | Hidden state size |
| **Vocabulary Size ($V$)** | 50,304 | GPT-2 BPE (padded to nearest multiple of 64) |
| **Context Length ($T$)** | 1024 | Maximum block sequence length |
| **Normalization** | `RMSNorm` | `nn.RMSNorm` ($\epsilon=10^{-5}$, replaces `LayerNorm`) |
| **Positional Encoding** | `RoPE` | Real-valued `cos`/`sin` interleaved Rotary Position Embedding ($\theta_{\text{base}}=10000.0$, in `rope.py`) |
| **Attention Kernel** | PyTorch SDPA | Flash Attention implementation via ROCm |
| **Weight Initialization** | Untied `trunc_normal_` | Linear `1/sqrt(fan_in)` (`c_proj`/`w2` scaled by `1/sqrt(2L)`), `wte` `std=1.0`, `lm_head` zero-init (`[-3σ, 3σ]`, `bias=False`) |
| **Weight Tying** | Disabled | Untied `wte` and `lm_head` (`lm_head` initialized to zero) |
| **Compilation** | `torch.compile` | Inductor backend with Triton-ROCm (`0` complex-op fallbacks) |
| **Precision** | `torch.bfloat16` | Autocast for forward & loss computation |
| **Optimizer** | Fused AdamW | $\text{lr}=6\times 10^{-4}, \beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}, \text{decay}=0.1$ |
| **LR Schedule** | Cosine Annealing | 50-step linear warmup down to $10\%$ minimum LR |

---

## Hardware Platform

Training is performed on an AMD Instinct MI300X node managed via Flux:

* **Accelerators**: 8x AMD Instinct MI300X OAM (`gfx942`, 750W TDP)
* **VRAM**: 192 GB HBM3 per GPU (**1.536 TB total VRAM**)
* **Memory Bandwidth**: 5.3 TB/s per GPU (**42.4 TB/s aggregate**)
* **Interconnect**: 8-way fully-connected Infinity Fabric mesh (896 GB/s bidirectional per GPU)
* **CPUs**: 128 cores AMD EPYC
* **Software**: ROCm 7.0 + PyTorch 2.10.0 + RCCL (NCCL backend)

---

## Quickstart

### 1. Environment Setup

```bash
# Create and activate virtual environment
python3 -m venv nanollm
source nanollm/bin/activate

# Install PyTorch with ROCm 7.0 and dependencies
pip install --extra-index-url https://download.pytorch.org/whl/rocm7.0 torch torchvision torchaudio
pip install -r requirements.txt
pip install matplotlib
```

### 2. Prepare Dataset (ClimbMix)

Tokenize and shard ClimbMix into NumPy `uint16` files:

```bash
# Submit via Flux
flux batch prepare_climbmix_flux.sh

# Or run interactively
python climbmix.py --output-dir climbmix_small --workers 15
```

### 3. Distributed Training on 8x MI300X (Flux)

Submit pretraining job across all 8 GPUs using Flux:

```bash
flux batch run_flux.sh
```

Or run directly with `torchrun`:

```bash
python -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc-per-node=8 \
  train_gpt2.py
```
