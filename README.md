# nanoLLM

A minimal, high-performance PyTorch implementation for pretraining autoregressive language models, scaled across 8x AMD Instinct MI300X GPUs.

---

## Benchmark & Training Results

> **Shared Setup:** **8x AMD Instinct MI300X (BF16)** · `524,288` tokens/step (`B=64`, `T=1024`, DDP RCCL) · `torch.compile` · Fused AdamW

| Milestone | Params | Run | Throughput (Mean / Med) | Step Time | Val Loss | Key Change |
|:---|:---:|:---:|:---:|:---:|:---:|:---|
| [`v0.1.0`](https://github.com/ParikshitGehlaut/nanoLLM/releases/tag/v0.1.0) | 124.5M | 4 ep (~28m) | 2.29M / 2.32M tok/s | 244.5 ms *(225.7 med)* | **3.101** *(step 6671)* | `LayerNorm` + learned `wpe` baseline (`3.049` train) |
| [`723c234`](https://github.com/ParikshitGehlaut/nanoLLM/commit/723c234) | 124.5M | 5m | 2.41M / 2.41M tok/s | 218.0 ms *(217.3 med)* | **3.791** *(step 1000)* | `RMSNorm` (`+4.17%` mean tok/s vs `v0.1.0`) |
| [`63bf115`](https://github.com/ParikshitGehlaut/nanoLLM/commit/63bf115) | 123.7M | 5m | 2.28M tok/s | 230.0 ms | **3.631** *(step 1000)* | Complex `RoPE` (`-0.159` val vs `723c234`) |
| [`208bb0e`](https://github.com/ParikshitGehlaut/nanoLLM/commit/208bb0e) | 123.7M | 10m | 2.27M / 2.29M tok/s | 231.4 ms *(228.6 med)* | **3.296** *(step 2250)* | Param/FLOPs logging (`1,943 TFLOP/s` mean) |
| [`ec215f7`](https://github.com/ParikshitGehlaut/nanoLLM/commit/ec215f7) | 152.8M | 4 ep (~24m) | **2.48M / 2.51M tok/s** | **212.2 ms** *(209.0 med)* | **3.163** *(step 6670)* | Untied `lm_head=0` + `bias=False` + GQA `4:12` + SwiGLU (`2048`) + real `RoPE` |
| **MLA** *(latest)* | 155.4M | 4 ep (~31.8m) | 2.05M / 2.08M tok/s | 262.1 ms *(252.2 med)* | **3.157** *(step 6671)* | **MLA** + decoupled `RoPE` + weight absorption + V-padded SDPA (`16.74%` med MFU, `45.41 GiB` peak VRAM/GPU) |

* **4-Epoch Token Budget**: `~3.50B` tokens (`6,672` steps across `4` epochs over `16` ClimbMix train shards).
* **MLA Pretraining Summary (8x MI300X)**: `2,053,602` mean / `2,078,596` median tok/s (`2,178,653` peak), `1,729.9` mean / `1,751.0` median TFLOP/s (`16.54%` mean / `16.74%` median MFU vs `10,459.2 TFLOP/s` dense BF16 peak), `45.41 GiB` peak VRAM/GPU, and **`3.156619` final val loss** (`-0.0061` lower than `v0.2.0` GQA at `3.162703`).
* **MLA Serving Summary (1x MI300X, BF16)**:
  * **KV Cache Footprint**: Absorbed `cache_kv` uses **`3.75 KiB/tok`** (`3,840 B` at 12 layers BF16) — **`12.0×` smaller** than unabsorbed MLA (`45.0 KiB/tok`) and **`3.2×` smaller** than `v0.2.0` GQA `4:12` (`12.0 KiB/tok`).
  * **Capacity (`192 GiB` HBM3)**: At `T=1024`, unabsorbed MLA OOMs at `B=8,192` and `v0.2.0` GQA OOMs at `B=16,384`, while absorbed **MLA** fits `B=16,384` at `61.98 GiB`. At `T=4096`, absorbed **MLA** fits `B=4,096` at `60.82 GiB` (vs OOM at `B=2,048` unabsorbed / `B=4,096` GQA).
  * **Decode (`B=256`, `prompt=256`, `gen=128`)**: Absorbed **MLA** reaches **`30,473 tok/s`** (`8.40 ms` TPOT, `7.60 GiB` VRAM) vs unabsorbed `28,154 tok/s` (`9.09 ms`, `18.04 GiB`) and `v0.2.0` GQA `38,501 tok/s` (`6.65 ms`, `9.69 GiB`).
  * **Prefill (`B=64`, `T=1024`)**: `73.91 ms` unabsorbed / `76.19 ms` absorbed vs `65.60 ms` `v0.2.0` GQA.

---

## Training, Validation & Inference Plots

### Pretraining Convergence & Hardware Efficiency

![MLA Pretraining Loss Comparison](assets/mla_pretraining_loss_comparison.png)

![MLA Pretraining Efficiency Comparison](assets/mla_pretraining_efficiency.png)

### Inference & KV-Cache Scaling

![MLA KV Cache Memory Scaling](assets/mla_kv_cache_memory.png)

![MLA Decode Throughput and TPOT](assets/mla_decode_throughput_tpot.png)

![MLA Prefill TTFT Comparison](assets/mla_prefill_ttft.png)

---

## Model Architecture & Hyperparameters

| Hyperparameter | Value | Description |
|:---|:---:|:---|
| **Parameters ($N$)** | 155,439,360 (~155.4M) | Untied `wte` + `lm_head`, **MLA**, SwiGLU (`inter_dim=2048`), `bias=False` |
| **FLOPs / Token** | 842,393,088 (~842.4M) | `6 * N_matmul + 6 * L * H * (D_qk + D_v) * T` via `GPTConfig.get_nparams_and_flops` |
| **Layers ($L$)** | 12 | Transformer decoder blocks |
| **Attention** | **MLA** (`12` query heads) | `q_lora_rank=0`, `kv_lora_rank=128`, `qk_nope_head_dim=64`, `qk_rope_head_dim=32`, `v_head_dim=64` |
| **Weight Absorption** | Enabled in eval | `absorb_mla_weights()` + `forward_absorbed()` using shared `cache_kv` (`160` dims/tok/layer) |
| **Feed-Forward (MLP)** | `SwiGLU` | `w1`, `w3`, `w2` (`inter_dim = 2048`, `bias=False`) |
| **Embedding Dimension ($D$)** | 768 | Hidden state size |
| **Vocabulary Size ($V$)** | 50,304 | GPT-2 BPE (padded to nearest multiple of 64) |
| **Context Length ($T$)** | 1024 | Maximum block sequence length |
| **Normalization** | `RMSNorm` | `nn.RMSNorm` ($\epsilon=10^{-5}$) |
| **Positional Encoding** | Decoupled `RoPE` | Real-valued `cos`/`sin` RoPE on `qk_rope_head_dim=32` ($\theta_{\text{base}}=10000.0$, in `nanollm/rope.py`) |
| **Attention Kernel** | PyTorch SDPA | V zero-padded to match $D_{qk}$ + zero-copy `.expand()` for absorbed KV head; `FLASH_ATTENTION` / `EFFICIENT_ATTENTION` (no `MATH` fallback on CUDA/ROCm) |
| **Weight Initialization** | Untied `trunc_normal_` | Linear `1/sqrt(fan_in)` (`wo`/`w2` scaled by `1/sqrt(2L)`), `wte` `std=1.0`, `lm_head` zero-init (`[-3σ, 3σ]`, `bias=False`) |
| **Weight Tying** | Disabled | Untied `wte` and `lm_head` |
| **Compilation** | `torch.compile` | Inductor backend with Triton-ROCm |
| **Precision** | `torch.bfloat16` | Autocast for forward & loss computation |
| **Optimizer** | Fused AdamW | $\text{lr}=6\times 10^{-4}, \beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}, \text{decay}=0.1$ |
| **LR Schedule** | Cosine Annealing | 50-step linear warmup down to $10\%$ minimum LR |

---

## Hardware Platform

Training and inference benchmarks are run on an 8x AMD Instinct MI300X node:

* **Accelerators**: 8x AMD Instinct MI300X OAM (`gfx942`, 750W TDP)
* **VRAM**: 192 GB HBM3 per GPU (**1.536 TB total VRAM**)
* **Memory Bandwidth**: 5.3 TB/s per GPU (**42.4 TB/s aggregate**)
* **Interconnect**: 8-way fully-connected Infinity Fabric mesh (896 GB/s bidirectional per GPU)
* **CPUs**: 128 cores AMD EPYC
* **Software**: ROCm 7.0 (`HIP 7.0.51831`) + PyTorch `2.10.0+rocm7.0` + RCCL (NCCL backend)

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
python climbmix.py --output-dir climbmix_small --workers 15
```

### 3. Distributed Training on 8x MI300X

Run training directly with `torchrun`:

```bash
python -m torch.distributed.run \
  --standalone \
  --nnodes=1 \
  --nproc-per-node=8 \
  base_train.py
```
