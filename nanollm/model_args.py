from dataclasses import dataclass
from torch import nn

@dataclass
class GPTConfig:
    max_seq_len : int = 1024 # block size
    vocab_size : int = 50257
    dim : int = 768 # dim or n_embd, embedding dimension
    n_layers : int = 12 # number of dense layers
    n_heads : int = 12 # number of query heads
    inter_dim : int = 2048 # SwiGLU intermediate dimension
    norm_eps : float = 1e-5 # epsilon for RMSNorm

    # RoPE
    rope_theta_base : float = 10000.0 # base for RoPE frequency calculation

    # MLA
    q_lora_rank: int = 0
    kv_lora_rank: int = 128
    qk_nope_head_dim: int = 64
    qk_rope_head_dim: int = 32
    v_head_dim: int = 64

    def get_nparams_and_flops(self, model : nn.Module, seq_len : int) -> tuple[int, int]:
        """
        Returns (total_unique_params, num_flops_per_token) for the dense GPT+MLA+RoPE model.
        """

        nparams = 0
        nparams_embedding = 0

        for name, p in model.named_parameters():
            numel = p.numel()
            nparams += numel
            if "wte" in name or "wpe" in name:
                nparams_embedding += numel

        # Unwrap DDP and torch.compile wrappers if called on a wrapped model
        unwrapped_model = getattr(model, "module", model)
        unwrapped_model = getattr(unwrapped_model, "_orig_mod", unwrapped_model)
        is_tied = (
            hasattr(unwrapped_model, "lm_head")
            and hasattr(unwrapped_model, "transformer")
            and unwrapped_model.lm_head.weight is unwrapped_model.transformer.wte.weight
        )

        # When tied, lm_head shares wte's unique tensor: wte lookup = 0 FLOPs, lm_head projection = 6*V*D
        nparams_matmul = nparams if is_tied else (nparams - nparams_embedding)

        assert self.qk_rope_head_dim > 0 and self.qk_rope_head_dim % 2 == 0, "qk_rope_head_dim must be positive and even for RoPE"
        qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim

        # 6 * N_matmul (linear fwd+bwd) + 6 * n_layers * n_heads * (D_qk + D_v) * seq_len (QK^T + PV fwd+bwd)
        num_flops_per_token = (
            6 * nparams_matmul
            + 6 * self.n_layers * self.n_heads * (qk_head_dim + self.v_head_dim) * seq_len
        )

        return nparams, num_flops_per_token