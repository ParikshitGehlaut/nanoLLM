# PyTorch libraries
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

# Import the GPTConfig dataclass
from nanollm.model_args import GPTConfig

# RoPE functions
from nanollm.rope import precompute_freqs_cis, apply_rotary_emb

_CUDA_SDPA_BACKENDS = [
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.CUDNN_ATTENTION,
]


def _sdpa_no_math(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    v_head_dim: int,
    scale: float,
    start_pos: int,
    seq_len: int,
) -> torch.Tensor:
    if v.size(-1) < k.size(-1):
        v = F.pad(v, (0, k.size(-1) - v.size(-1)))
        if k.size(1) == q.size(1):
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()
    if k.size(1) != q.size(1):
        k = k.expand(-1, q.size(1), -1, -1)
    if v.size(1) != q.size(1):
        v = v.expand(-1, q.size(1), -1, -1)

    if start_pos == 0:
        sdpa_kwargs = {"is_causal": True}
    elif seq_len == 1:
        sdpa_kwargs = {"is_causal": False}
    else:
        if q.is_cuda and k.size(-1) == 96:
            pad = 128 - 96
            q = F.pad(q, (0, pad))
            k = F.pad(k, (0, pad))
            v = F.pad(v, (0, pad))
        total_len = start_pos + seq_len
        q_pos = torch.arange(start_pos, total_len, device=q.device)[:, None]
        k_pos = torch.arange(total_len, device=k.device)[None, :]
        sdpa_kwargs = {"attn_mask": q_pos >= k_pos}

    if q.is_cuda:
        with sdpa_kernel(_CUDA_SDPA_BACKENDS, set_priority=True):
            y = F.scaled_dot_product_attention(q, k, v, scale=scale, **sdpa_kwargs)
    else:
        y = F.scaled_dot_product_attention(q, k, v, scale=scale, **sdpa_kwargs)

    if y.size(-1) != v_head_dim:
        y = y[..., :v_head_dim]
    return y

# MLA : Multi-Latent Attention
class CausalSelfAttention(nn.Module):
    def __init__(self, model_args : GPTConfig):
        super().__init__()
        self.model_args = model_args
        self.dim = model_args.dim
        self.n_heads = model_args.n_heads

        # MLA specific parameters 
        self.q_lora_rank = model_args.q_lora_rank # 0 
        self.kv_lora_rank = model_args.kv_lora_rank # 128
        self.qk_nope_head_dim = model_args.qk_nope_head_dim # 64
        self.qk_rope_head_dim = model_args.qk_rope_head_dim # 32
        self.qk_head_dim = (
            self.qk_nope_head_dim + self.qk_rope_head_dim
        ) # 64 + 32 = 96
        self.v_head_dim = model_args.v_head_dim # 64

        assert self.q_lora_rank == 0, "q_lora_rank must be 0 for MLA"

        self.wq = nn.Linear(self.dim, self.n_heads * self.qk_head_dim, bias=False)

        self.wkv_a = nn.Linear(self.dim, self.kv_lora_rank + self.qk_rope_head_dim, bias=False)
        self.kv_norm = nn.RMSNorm(self.kv_lora_rank, eps=model_args.norm_eps)
        self.wkv_b = nn.Linear(self.kv_lora_rank, self.n_heads * (self.qk_nope_head_dim + self.v_head_dim), bias=False)

        self.register_buffer("cache_kv", None, persistent=False)                                                 
        self.softmax_scale = 1 / (self.qk_head_dim ** 0.5)                           
        self.wq_abs = None                                                                                       
        self.wo_abs = None

        # KV cache (lazily allocated during inference)
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)
    
        # Output projection
        self.wo = nn.Linear(self.n_heads * self.v_head_dim, model_args.dim, bias=False)
        self.wo.NANOLLM_SCALE_INIT = 1 # For residual connections, scale the initialization of the weights by 1/sqrt(2 * n_layers)
    
    def forward(self, x, freqs_cis, start_pos: int = 0, use_cache: bool = False):
        if not self.training and self.wq_abs is not None and self.wo_abs is not None:
            return self.forward_absorbed(x, freqs_cis, start_pos=start_pos, use_cache=use_cache)
        
        batch_size, seq_len, _ = x.size() # [batch_size, seq_len, dim]

        # Query Projection
        q = self.wq(x) # [batch_size, seq_len, n_heads * qk_head_dim]
        q = q.view(batch_size, seq_len, -1, self.qk_head_dim) # [batch_size, seq_len, n_heads, qk_head_dim]
        # q_nope [batch_size, seq_len, n_heads, qk_nope_head_dim], q_rope [batch_size, seq_len, n_heads, qk_rope_head_dim]
        q_nope, q_rope = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)

        # [RoPE] Rotate only the rope part of the Q tokens using freqs_cis[start_pos : start_pos + seq_len]
        q_rope = apply_rotary_emb(q_rope, freqs_cis) # [batch_size, seq_len, n_heads, qk_rope_head_dim]

        q = torch.cat([q_nope, q_rope], dim=-1) # [batch_size, seq_len, n_heads, qk_head_dim]

        # Key and Value Projections
        # kv : [batch_size, seq_len, kv_lora_rank + qk_rope_head_dim]
        kv = self.wkv_a(x) 

        kv, k_rope = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        # kv : [batch_size, seq_len, kv_lora_rank] --> This is compressed latent
        # k_rope : [batch_size, seq_len, qk_rope_head_dim] --> This is the decoupled RoPE part of K

        kv = self.kv_norm(kv) # [batch_size, seq_len, kv_lora_rank]
        kv = self.wkv_b(kv).view(batch_size, seq_len, self.n_heads, self.qk_nope_head_dim + self.v_head_dim) 
        k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)   

        # [RoPE] Rotate only the rope part of K tokens using freqs_cis[start_pos : start_pos + seq_len]
        k_rope = apply_rotary_emb(k_rope.unsqueeze(2), freqs_cis) # [batch_size, seq_len, 1, qk_rope_head_dim]

        k = torch.cat([k_nope, k_rope.expand(-1, -1, self.n_heads, -1)], dim=-1) # [batch_size, seq_len, n_heads, qk_head_dim]

        v = v.view(batch_size, seq_len, self.n_heads, self.v_head_dim) # [batch_size, seq_len, n_heads, v_head_dim]

        assert use_cache or start_pos == 0, "start_pos > 0 is only valid when use_cache is True"
        if use_cache:
            # [Cache Alloc] Lazily allocate cache matching current batch_size, device, and dtype (e.g. bf16)
            if (self.cache_k is None
                or self.cache_k.size(0) < batch_size
                or self.cache_k.device != k.device
                or self.cache_k.dtype != k.dtype):
                self.cache_k = torch.zeros((batch_size, self.model_args.max_seq_len, self.n_heads, self.qk_head_dim), device=k.device, dtype=k.dtype)
                self.cache_v = torch.zeros((batch_size, self.model_args.max_seq_len, self.n_heads, self.v_head_dim), device=v.device, dtype=v.dtype)

            # [Cache Write] Save new post-RoPE K and V into slots [start_pos : start_pos + seq_len]
            self.cache_k[:batch_size, start_pos : start_pos + seq_len] = k
            self.cache_v[:batch_size, start_pos : start_pos + seq_len] = v

            # [Cache Read] Read full valid prefix [0 : start_pos + seq_len] for attention (skip empty tail)
            k = self.cache_k[:batch_size, : start_pos + seq_len] # [batch_size, total_len, n_kv_heads, head_dim]
            v = self.cache_v[:batch_size, : start_pos + seq_len] # [batch_size, total_len, n_kv_heads, head_dim]

        q = q.transpose(1, 2) # [batch_size, n_heads, seq_len, qk_head_dim]
        k = k.transpose(1, 2) # [batch_size, n_heads, seq_len, qk_head_dim]
        v = v.transpose(1, 2) # [batch_size, n_heads, seq_len, v_head_dim]

        # Using Flash / Efficient Attention via PyTorch SDPA (no MATH fallback on CUDA/ROCm)
        y = _sdpa_no_math(
            q, k, v,
            v_head_dim=self.v_head_dim,
            scale=self.softmax_scale,
            start_pos=start_pos,
            seq_len=seq_len,
        )

        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, self.n_heads * self.v_head_dim)
        y = self.wo(y)

        return y

    @torch.no_grad()
    def absorb_mla_weights(self) -> None:
        if self.q_lora_rank != 0:
            raise NotImplementedError()

        n_heads = self.n_heads
        dim = self.dim
        qk_nope_head_dim = self.qk_nope_head_dim
        qk_rope_head_dim = self.qk_rope_head_dim
        v_head_dim = self.v_head_dim
        kv_lora_rank = self.kv_lora_rank

        device = self.wq.weight.device
        dtype = self.wq.weight.dtype

        # wq is stored as [n_heads * qk_head_dim, dim] i.e. (out_features, in_features), we need to reshape it to [n_heads, qk_head_dim, dim]
        wq = self.wq.weight.view(
            n_heads,
            qk_nope_head_dim + qk_rope_head_dim,
            dim
        )

        # wq_nope: [n_heads, qk_nope_head_dim, dim]
        wq_nope, wq_rope = torch.split(wq, [qk_nope_head_dim, qk_rope_head_dim], dim=1)

        wkv_b = self.wkv_b.weight.view(
            n_heads,
            qk_nope_head_dim + v_head_dim,
            kv_lora_rank
        )

        # w_uk: [n_heads, qk_nope_head_dim, kv_lora_rank]
        # w_uv: [n_heads, v_head_dim, kv_lora_rank]
        w_uk, w_uv = torch.split(wkv_b, [qk_nope_head_dim, v_head_dim], dim=1)

        # We are interseted in wq_nope and w_uk, which are the weights for the up linear projections of q and k without RoPE.
        # (w_uk).T @ (wq_nope)
        wq_abs_nope = torch.bmm(
            w_uk.float().transpose(1, 2), # [n_heads, kv_lora_rank, qk_nope_head_dim]
            wq_nope.float() # [n_heads, qk_nope_head_dim, dim]
        ).to(device=device, dtype=dtype) # [n_heads, kv_lora_rank, dim]

        # each new query head is [absorbed_nope : original RoPE]
        wq_abs = torch.cat(
            [wq_abs_nope, wq_rope], dim=1
        ).reshape(n_heads * (kv_lora_rank + qk_rope_head_dim), dim)

        self.wq_abs = nn.Linear(
            dim,
            n_heads * (kv_lora_rank + qk_rope_head_dim),
            bias=False,
            device=device,
            dtype=dtype
        )

        self.wq_abs.weight.copy_(wq_abs)
        self.wq_abs.requires_grad_(False)

        # Now, another absorption of wo and w_uv
        # wo : [dim, n_heads * v_head_dim] --> [dim, n_heads, v_head_dim]
        wo = self.wo.weight.view(
            dim,
            n_heads,
            v_head_dim
        ).permute(1, 0, 2) # [n_heads, dim, v_head_dim]

        # Doing BMM per head
        # wo @ w_uv : [n_heads, dim, v_head_dim] @ [n_heads, v_head_dim, kv_lora_rank] --> [n_heads, dim, kv_lora_rank]
        w_o_abs_per_head = torch.bmm(
            wo.float(), # [n_heads, dim, v_head_dim]
            w_uv.float() # [n_heads, v_head_dim, kv_lora_rank]
        ).to(device=device, dtype=dtype) # [n_heads, dim, kv_lora_rank]

        # Reshape back to [dim, n_heads * kv_lora_rank]
        # [n_heads, dim, kv_lora_rank] --> [dim, n_heads, kv_lora_rank] --> [dim, n_heads * kv_lora_rank]
        w_o_abs = w_o_abs_per_head.permute(1, 0, 2).reshape(dim, n_heads * kv_lora_rank)

        self.wo_abs = nn.Linear(
            n_heads * kv_lora_rank,
            dim,
            bias=False,
            device=device,
            dtype=dtype
        )

        self.wo_abs.weight.copy_(w_o_abs)
        self.wo_abs.requires_grad_(False)

    def forward_absorbed(self, x : torch.Tensor, freqs_cis : torch.Tensor, start_pos : int = 0, use_cache : bool = False) -> torch.Tensor:
        """
        Forward pass using the absorbed weights (wq_abs and wo_abs).
        """
        assert self.wq_abs is not None and self.wo_abs is not None, "Absorbed weights are not initialized. Call absorb_mla_weights() first."

        batch_size, seq_len, _ = x.size() # [batch_size, seq_len, dim]

        # Query projection 
        # [batch_size, seq_len, dim] @ [dim, n_heads * (kv_lora_rank + qk_rope_head_dim)]
        q = self.wq_abs(x) # [batch_size, seq_len, n_heads * (kv_lora_rank + qk_rope_head_dim)]
        q = q.view(batch_size, seq_len, self.n_heads, self.kv_lora_rank + self.qk_rope_head_dim)
        q_nope, q_rope = torch.split(q, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        # [RoPE] Rotate only the rope part of the Q tokens using freqs_cis[start_pos : start_pos + seq_len]
        q_rope = apply_rotary_emb(q_rope, freqs_cis) # [batch_size, seq_len, n_heads, qk_rope_head_dim]
        q = torch.cat([q_nope, q_rope], dim=-1) # [batch_size, seq_len, n_heads, kv_lora_rank + qk_rope_head_dim]

        # Key and Value Projections
        latent_raw , k_rope = torch.split(self.wkv_a(x), [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        # latent should be cached
        latent = self.kv_norm(latent_raw) # [batch_size, seq_len, kv_lora_rank]

        k_rope = apply_rotary_emb(k_rope.unsqueeze(2), freqs_cis) # [batch_size, seq_len, 1, qk_rope_head_dim]

        # Pack latent and rope into one share head [B, S, 1, kv_lora_rank + qk_rope_head_dim]
        kv = torch.cat([latent.unsqueeze(2), k_rope], dim=-1)

        assert use_cache or start_pos == 0, "start_pos > 0 is only valid when use_cache is True"
        if use_cache:
             # [Cache Alloc] Lazily allocate compressed cache matching current batch_size, device, and dtype
            if (self.cache_kv is None
                or self.cache_kv.size(0) < batch_size
                or self.cache_kv.device != kv.device
                or self.cache_kv.dtype != kv.dtype):
                self.cache_kv = torch.zeros((batch_size, self.model_args.max_seq_len, 1, self.kv_lora_rank + self.qk_rope_head_dim), device=kv.device, dtype=kv.dtype)

            # [Cache Write] Save new [latent | k_rope] into slots [start_pos : start_pos + seq_len]
            self.cache_kv[:batch_size, start_pos : start_pos + seq_len] = kv

            # [Cache Read] Read valid prefix [0 : start_pos + seq_len]
            kv = self.cache_kv[:batch_size, : start_pos + seq_len] # [batch_size, total_len, 1, kv_lora_rank + qk_rope_head_dim] 

        q = q.transpose(1, 2) # [batch_size, n_heads, seq_len, kv_lora_rank + qk_rope_head_dim]
        kv = kv.transpose(1, 2) # [batch_size, 1, total_len, kv_lora_rank + qk_rope_head_dim]
        k = kv
        v = kv[..., :self.kv_lora_rank] # [batch_size, 1, total_len, kv_lora_rank]

        # Flash / Efficient Attention via PyTorch SDPA (V zero-padded & 1 KV head expanded to n_heads; no MATH on CUDA/ROCm)
        y = _sdpa_no_math(
            q, k, v,
            v_head_dim=self.kv_lora_rank,
            scale=self.softmax_scale,
            start_pos=start_pos,
            seq_len=seq_len,
        )

        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, self.n_heads * self.kv_lora_rank)
        y = self.wo_abs(y)

        return y

# SwiGLU MLP
class MLP(nn.Module):
    def __init__(self, model_args : GPTConfig):
        super().__init__()
        self.model_args = model_args
        assert model_args.inter_dim > 0, "inter_dim must be positive"

        self.w1 = nn.Linear(model_args.dim, model_args.inter_dim, bias=False) # gate projection
        self.w3 = nn.Linear(model_args.dim, model_args.inter_dim, bias=False) # up projection
        self.w2 = nn.Linear(model_args.inter_dim, model_args.dim, bias=False) # down projection
        self.w2.NANOLLM_SCALE_INIT = 1 # For residual connections, scale the initialization of the weights by 1/sqrt(2 * n_layers)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

# Decoder Layer
class Block(nn.Module):
    def __init__(self, model_args : GPTConfig):
        super().__init__()
        self.ln_1 = nn.RMSNorm(model_args.dim, eps=model_args.norm_eps)
        self.attn = CausalSelfAttention(model_args)
        self.ln_2 = nn.RMSNorm(model_args.dim, eps=model_args.norm_eps)
        self.mlp = MLP(model_args)

    def forward(self, x, freqs_cis, start_pos: int = 0, use_cache: bool = False):
        x = x + self.attn(self.ln_1(x), freqs_cis, start_pos=start_pos, use_cache=use_cache)
        x = x + self.mlp(self.ln_2(x))
        return x

# Model 
class GPT(nn.Module):
    def __init__(self, model_args : GPTConfig):
        super().__init__()
        self.model_args = model_args

        self.transformer = nn.ModuleDict(dict(
            wte = nn.Embedding(model_args.vocab_size, model_args.dim),
            h = nn.ModuleList([Block(model_args) for _ in range(model_args.n_layers)]),
            ln_f = nn.RMSNorm(model_args.dim, eps=model_args.norm_eps),
        ))

        self.lm_head = nn.Linear(model_args.dim, model_args.vocab_size, bias=False)

        # init params
        self.apply(self._init_weights)

        # Non-persistent buffer: moves with model.to(device), excluded from optimizer params and checkpoints
        self.register_buffer("freqs_cis", precompute_freqs_cis(model_args), persistent=False)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            if module is self.lm_head:
                nn.init.zeros_(module.weight)
                return
            std = module.in_features ** -0.5 # 1 / sqrt(n) fan-in scaling
            if hasattr(module, 'NANOLLM_SCALE_INIT'):
                std *= (2 * self.model_args.n_layers) ** -0.5 # 1 / sqrt(2L) depth scaling
            nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            std = 1.0
            nn.init.trunc_normal_(module.weight, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)

    def forward(self, idx, targets=None, start_pos: int = 0, use_cache: bool = False):
        # idx is shape : [batch_size, seq_len]
        batch_size, seq_len = idx.size()
        assert start_pos + seq_len <= self.model_args.max_seq_len, f"Cannot forward sequence of length {start_pos + seq_len}, block size is only {self.model_args.max_seq_len}"
        assert start_pos >= 0, f"start_pos must be non-negative, got {start_pos}"

        x = self.transformer.wte(idx) # [batch_size, seq_len, dim]
        freqs_cis = self.freqs_cis[start_pos :seq_len + start_pos, :]

        for block in self.transformer.h:
            x = block(x, freqs_cis, start_pos=start_pos, use_cache=use_cache)

        x = self.transformer.ln_f(x) # [batch_size, seq_len, dim]
        logits = self.lm_head(x) # [batch_size, seq_len, vocab_size]
        loss = None 

        if targets is not None:
            # Logits are of shape [batch_size, seq_len, vocab_size], targets are of shape [batch_size, seq_len]
            # logits [batch_size, seq_len, vocab_size] --> [batch_size * seq_len, vocab_size]
            # targets [batch_size, seq_len] --> [batch_size * seq_len]
            # ignore_index=-1 means that the loss will ignore the positions where the target is -1 (padding)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        return logits, loss

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_k: int | None = 100,
        eos_token_id: int | None = None,
        use_cache: bool = True,
        vocab_limit: int | None = None,
    ) -> torch.Tensor:
        """
        Autoregressively generate up to `max_new_tokens` tokens conditioned on `idx` ([batch_size, prompt_len]).
        """
        assert idx.ndim == 2 and idx.size(1) > 0, "idx must have shape [batch_size, prompt_len] with prompt_len > 0"
        assert max_new_tokens >= 0, "max_new_tokens must be non-negative"
        assert temperature >= 0.0, "temperature must be non-negative"
        assert top_k is None or top_k > 0, "top_k must be positive or None"
        assert idx.size(1) <= self.model_args.max_seq_len, (
            f"Prompt length {idx.size(1)} exceeds max_seq_len {self.model_args.max_seq_len}"
        )

        # Save train/eval mode and ensure eval mode during generation
        was_training = self.training
        self.eval()
        if use_cache:
            self.reset_kv_cache()

        # Clamp generation so total sequence length never exceeds max_seq_len
        tokens_to_generate = min(max_new_tokens, self.model_args.max_seq_len - idx.size(1))

        try:
            for step in range(tokens_to_generate):
                if use_cache:
                    if step == 0:
                        # [Prefill] Process full prompt from pos 0 and fill KV cache
                        idx_cond = idx
                        start_pos = 0
                    else:
                        # [Decode] Feed only the single newest token at its absolute position
                        idx_cond = idx[:, -1:]
                        start_pos = idx.size(1) - 1
                else:
                    # [Uncached] Recompute the full prefix from pos 0 at every step
                    idx_cond = idx
                    start_pos = 0

                logits, _ = self(idx_cond, start_pos=start_pos, use_cache=use_cache)
                logits = logits[:, -1, :] # [batch_size, vocab_size]

                # Exclude padded vocab slots (e.g. 50304 -> 50257 for GPT-2) when specified
                if vocab_limit is not None:
                    logits = logits[:, :vocab_limit]

                if temperature == 0.0:
                    next_token = torch.argmax(logits, dim=-1, keepdim=True)
                else:
                    logits = logits / temperature
                    if top_k is not None:
                        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                        logits[logits < v[:, [-1]]] = -float("inf")
                    probs = F.softmax(logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)

                idx = torch.cat((idx, next_token), dim=1)

                if eos_token_id is not None and (next_token == eos_token_id).all():
                    break
        finally:
            if use_cache:
                self.reset_kv_cache()
            if was_training:
                self.train()

        return idx

    @torch.no_grad()
    def absorb_mla_weights(self):
        # Clear any existing KV caches before switching to absorbed weights
        self.reset_kv_cache()
        for block in self.transformer.h:
            block.attn.absorb_mla_weights()

    def reset_kv_cache(self):
        # Free lazily allocated KV caches across all transformer blocks
        for block in self.transformer.h:
            block.attn.cache_k = None
            block.attn.cache_v = None
            block.attn.cache_kv = None

    def configure_optimizers(self, weight_decay, learning_rate, device):
        # Start with all of the candidate parameters (that requires grad)
        param_dict = {name: param for name, param in self.named_parameters() if param.requires_grad}
        # Create optimizer groups for weight decay and no weight decay
        # Any parameters that is 2D (like matmuls + embeddings) will be weight decayed, all bias and LayerNorm weights will not be weight decayed
        decay_params = [param for name, param in param_dict.items() if param.ndim >= 2]
        no_decay_params = [param for name, param in param_dict.items() if param.ndim < 2]
        optim_groups = [
            {"params": decay_params, "weight_decay": weight_decay},
            {"params": no_decay_params, "weight_decay": 0.0},
        ]

        num_decay_params = sum(p.numel() for p in decay_params)
        num_no_decay_params = sum(p.numel() for p in no_decay_params)

        # if master_process:
        #     print(f"num decayed parameter tensors: {len(decay_params)}, num decayed parameters: {num_decay_params}")
        #     print(f"num non-decayed parameter tensors: {len(no_decay_params)}, num non-decayed parameters: {num_no_decay_params}")

        # Using Fused Adam optimizer from PyTorch
        use_fused = True if device.type == 'cuda' else False
        # if master_process:
        #     print(f"Using Fused Adam: {use_fused}")
        optimizer = torch.optim.AdamW(optim_groups, lr=learning_rate, betas=(0.9, 0.95), eps=1e-8, fused=use_fused)
        return optimizer