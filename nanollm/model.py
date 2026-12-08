# PyTorch libraries
import torch
from torch import nn
from torch.nn import functional as F

# Import the GPTConfig dataclass
from nanollm.model_args import GPTConfig

# RoPE functions
from nanollm.rope import precompute_freqs_cis, apply_rotary_emb

# GQA : Grouped Query Attention
class CausalSelfAttention(nn.Module):
    def __init__(self, model_args : GPTConfig):
        super().__init__()
        assert model_args.dim % model_args.n_heads == 0
        assert model_args.n_heads % model_args.n_kv_heads == 0, "n_heads must be divisible by n_kv_heads for GQA"
        self.model_args = model_args
        self.dim = model_args.dim
        self.n_heads = model_args.n_heads
        self.n_kv_heads = model_args.n_kv_heads
        self.head_dim = self.dim // self.n_heads

        self.n_rep = self.n_heads // self.n_kv_heads # number of query heads per key/value head

        self.wq = nn.Linear(self.dim, self.dim, bias=False)
        self.wk = nn.Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(self.dim, self.n_kv_heads * self.head_dim, bias=False)

        # KV cache (lazily allocated during inference)
        self.register_buffer("cache_k", None, persistent=False)
        self.register_buffer("cache_v", None, persistent=False)
    
        # Output projection
        self.c_proj = nn.Linear(model_args.dim, model_args.dim, bias=False)
        self.c_proj.NANOLLM_SCALE_INIT = 1 # For residual connections, scale the initialization of the weights by 1/sqrt(2 * n_layers)

    def repeat_kv(self, x, n_rep):
        assert self.n_kv_heads * n_rep == self.n_heads, "n_kv_heads * n_rep must equal n_heads"
        if n_rep == 1:
            return x
        batch_size, n_kv_heads, seq_len, head_dim = x.size()
        return (
            x[:, :, None, :, :].expand(batch_size, n_kv_heads, n_rep, seq_len, head_dim).reshape(batch_size, n_kv_heads * n_rep, seq_len, head_dim)
        )
    
    def forward(self, x, freqs_cis, start_pos: int = 0, use_cache: bool = False):
        batch_size, seq_len, _ = x.size() # [batch_size, seq_len, dim]

        q = self.wq(x).view(batch_size, seq_len, self.n_heads, self.head_dim) # [batch_size, seq_len, n_heads, head_dim]
        k = self.wk(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim) # [batch_size, seq_len, n_kv_heads, head_dim]
        v = self.wv(x).view(batch_size, seq_len, self.n_kv_heads, self.head_dim) # [batch_size, seq_len, n_kv_heads, head_dim]

        # [RoPE] Rotate only the Q and K tokens using freqs_cis[start_pos : start_pos + seq_len]
        q = apply_rotary_emb(q, freqs_cis) # [batch_size, seq_len, n_heads, head_dim]
        k = apply_rotary_emb(k, freqs_cis) # [batch_size, seq_len, n_kv_heads, head_dim]

        assert use_cache or start_pos == 0, "start_pos > 0 is only valid when use_cache is True"
        if use_cache:
            # [Cache Alloc] Lazily allocate cache matching current batch_size, device, and dtype (e.g. bf16)
            if (self.cache_k is None
                or self.cache_k.size(0) < batch_size
                or self.cache_k.device != k.device
                or self.cache_k.dtype != k.dtype):
                cache_shape = (batch_size, self.model_args.max_seq_len, self.n_kv_heads,self.head_dim)
                self.cache_k = torch.zeros(cache_shape, device=k.device, dtype=k.dtype)
                self.cache_v = torch.zeros(cache_shape, device=v.device, dtype=v.dtype)

            # [Cache Write] Save new post-RoPE K and V into slots [start_pos : start_pos + seq_len]
            self.cache_k[:batch_size, start_pos : start_pos + seq_len] = k
            self.cache_v[:batch_size, start_pos : start_pos + seq_len] = v

            # [Cache Read] Read full valid prefix [0 : start_pos + seq_len] for attention (skip empty tail)
            k = self.cache_k[:batch_size, : start_pos + seq_len] # [batch_size, total_len, n_kv_heads, head_dim]
            v = self.cache_v[:batch_size, : start_pos + seq_len] # [batch_size, total_len, n_kv_heads, head_dim]

        # Transpose for attention computation
        # Note: q still has seq_len (new tokens only), while k and v now have total_len = start_pos + seq_len
        q = q.transpose(1, 2) # [batch_size, n_heads, seq_len, head_dim]
        k = k.transpose(1, 2) # [batch_size, n_kv_heads, total_len, head_dim]
        v = v.transpose(1, 2) # [batch_size, n_kv_heads, total_len, head_dim]

        k = self.repeat_kv(k, self.n_rep) # [batch_size, n_heads, total_len, head_dim]
        v = self.repeat_kv(v, self.n_rep) # [batch_size, n_heads, total_len, head_dim]

        # Using Flash Attention via PyTorch SDPA
        if start_pos == 0:
            # Training or Prefill: q and k align from token 0 -> fast built-in causal FlashAttention
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True) # [batch_size, n_heads, seq_len, head_dim]
        elif seq_len == 1:
            # Inference: single-token decode
            y = F.scaled_dot_product_attention(q, k, v, is_causal=False) # [batch_size, n_heads, 1, head_dim]
        else:
            # Multi-token decode / Chunked prefill: manually mask out the future tokens in the attention matrix
            total_len = start_pos + seq_len
            q_pos = torch.arange(start_pos, total_len, device=q.device)[:, None] # [seq_len, 1] 
            k_pos = torch.arange(total_len, device=k.device)[None, :] # [1, total_len]
            causal_mask = q_pos >= k_pos # [seq_len, total_len]
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=causal_mask) # [batch_size, n_heads, seq_len, head_dim]

        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dim) # [batch_size, seq_len, dim]
        y = self.c_proj(y) # [batch_size, seq_len, dim]

        return y

# SwiGLU MLP
class MLP(nn.Module):
    def __init__(self, model_args : GPTConfig):
        super().__init__()
        self.model_args = model_args
        hidden_dim = int(2 * 4 * model_args.dim / 3)
        if model_args.ffn_dim_multiplier is not None:
            hidden_dim = int(model_args.ffn_dim_multiplier * hidden_dim)
        hidden_dim = model_args.multiple_of * ((hidden_dim + model_args.multiple_of - 1) // model_args.multiple_of)

        self.w1 = nn.Linear(model_args.dim, hidden_dim, bias=False) # gate projection
        self.w3 = nn.Linear(model_args.dim, hidden_dim, bias=False) # up projection
        self.w2 = nn.Linear(hidden_dim, model_args.dim, bias=False) # down projection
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

    def reset_kv_cache(self):
        # Free lazily allocated KV caches across all transformer blocks
        for block in self.transformer.h:
            block.attn.cache_k = None
            block.attn.cache_v = None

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