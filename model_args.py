from dataclasses import dataclass
from torch import nn

@dataclass
class GPTConfig:
    max_seq_len : int = 1024 # block size
    vocab_size : int = 50257
    n_layers : int = 12 # number of dense layers
    n_heads : int = 12 # number of query heads
    n_kv_heads : int = 4 # number of key/value heads for GQA
    dim : int = 768 # dim or n_embd, embedding dimension
    multiple_of : int = 256 # SwiGLU hidden_dim alignment multiple
    ffn_dim_multiplier : float | None = None # optional multiplier for SwiGLU hidden_dim
    norm_eps : float = 1e-5 # epsilon for RMSNorm
    rope_theta_base : float = 10000.0 # base for RoPE frequency calculation

    def get_nparams_and_flops(self, model : nn.Module, seq_len : int) -> tuple[int, int]:
        """
        Returns (total_unique_params, num_flops_per_token) for the dense GPT+RoPE model.
        """
        assert self.dim % self.n_heads == 0, "dim must be divisible by n_heads"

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

        head_dim = self.dim // self.n_heads
        # 6 * N_matmul (linear fwd+bwd) + 12 * n_layers * n_heads * head_dim * seq_len (QK^T + PV fwd+bwd)
        num_flops_per_token = (
            6 * nparams_matmul
            + 12 * self.n_layers * self.n_heads * head_dim * seq_len
        )

        return nparams, num_flops_per_token