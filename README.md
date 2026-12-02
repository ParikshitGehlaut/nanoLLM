# nanoLLM

A minimal, high-performance PyTorch implementation for pretraining autoregressive language models, scaled across 8x AMD Instinct MI300X GPUs.

---

## Benchmark & Training Results

| Commit / Milestone | Model | Params | Hardware | Global Batch | Throughput | Step Time | Train Loss | Val Loss | Total Time | Notes |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---|
| [`v0.1.0`](https://github.com/parikshit/nanoLLM/releases/tag/v0.1.0) | GPT-2 | 124.5M | 8x MI300X | 524,288 tok | **~2.29M tok/s** | **244 ms** | **3.049** | **3.101** | ~28 min (4 ep) | `LayerNorm` + learned `wpe`, FlashAttention (SDPA), BF16, `torch.compile`, Fused AdamW, DDP (RCCL) |
| [`723c234`](https://github.com/ParikshitGehlaut/nanoLLM/commit/723c234) | GPT-2 | 124.5M | 8x MI300X | 524,288 tok | **~2.41M tok/s** | **218 ms** | **3.681** *(step 1120)* | **3.791** *(step 1000)* | 5 min *(ablation)* | Replaced `LayerNorm` with `nn.RMSNorm` (`+4.17%` mean tok/s vs `v0.1.0` steady-state steps 1–1120, parity loss) |
| [`63bf115`](https://github.com/ParikshitGehlaut/nanoLLM/commit/63bf115) | GPT-2 | 123.7M | 8x MI300X | 524,288 tok | **~2.28M tok/s** | **230 ms** | **3.689** *(step 1010)* | **3.631** *(step 1000)* | 5 min *(ablation)* | Replaced learned `wpe` with complex RoPE (`rope.py`, $\theta=10000$); **`-0.159` val loss** vs `723c234` at step 1000 (`-5.37%` tok/s from complex-op fallback) |
| [`208bb0e`](https://github.com/ParikshitGehlaut/nanoLLM/commit/208bb0e) | GPT-2 | 123.7M | 8x MI300X | 524,288 tok | **~2.27M tok/s** | **231 ms** | **3.240** *(step 2390)* | **3.296** *(step 2250)* | 10 min *(ablation)* | Added param/FLOPs accounting (`855.3M` FLOPs/tok, **`1,943 TFLOP/s` mean** / `242.9`/GPU); steady-state `val` **3.632** @ step 1000 → **3.296** @ step 2250 |
| `GQA + SwiGLU + Real RoPE` *(current)* | Modern Dense | 152.8M | 8x MI300X | 524,288 tok | **~2.49M tok/s** *(2.51M med)* | **211.5 ms** *(208.7 med)* | **3.398** *(step 2450)* | **3.422** *(step 2250)* | 10 min *(ablation)* | Built on [`0498331`](https://github.com/ParikshitGehlaut/nanoLLM/commit/0498331) (untied `lm_head=0`, `bias=False`, fan-in `trunc_normal_`) + GQA (`4` KV heads) + SwiGLU (`2048`) + real `cos`/`sin` RoPE (`0` Inductor warnings, **`2,005 TFLOP/s` med / `250.7`/GPU**, **`+9.45%`** mean tok/s vs `208bb0e`) |

* **Total Tokens Trained (`v0.1.0` 4-epoch run)**: ~3.50 Billion tokens (4 full epochs over 16 ClimbMix shards).
* **Global Batch Size**: $524,288$ tokens per step ($64\text{ microbatch} \times 1024\text{ seq len} \times 8\text{ GPUs}$, `grad_accum_steps = 1`).
* **Ablation Progression (10-min Steady-State, Matched Steps 1–2390)**: `208bb0e` (`Tied MHSA + Complex RoPE`: `2.27M tok/s`, `1,943 TFLOP/s` mean, val `3.296` @ 2250) → `Current` (`Untied + GQA 4:12 + SwiGLU + Real RoPE`: **`2.49M tok/s` mean / `2.51M` med**, **`1,985 TFLOP/s` mean / `2,005` med**, `+9.45%` mean / `+9.55%` median tok/s, `+1.85%` over complex-RoPE SwiGLU, val `3.422` @ 2250).

---

## Training & Validation Loss Curves

Generated via `python plot_loss.py` (`v0.1.0` 4-epoch baseline) and architecture ablation comparisons:

![nanoLLM 4-Epoch Loss and Throughput](assets/loss_curve.png)

![nanoLLM Evolution Across Architecture Changes](assets/latest_changes_comparison.png)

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
