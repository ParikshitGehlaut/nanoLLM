import torch
import math
from model_args import GPTConfig

def precompute_freqs_cis(args : GPTConfig) -> torch.Tensor:
    """
    Precompute the frequencies for the RoPE (Rotary Positional Embedding) mechanism.

    Args:
        args : The model arguments containing the necessary parameters. 

    Returns:
        torch.Tensor: The precomputed frequencies for the RoPE mechanism.
    """

    assert args.dim % args.n_heads == 0, "Head dimension must be divisible by the number of heads."
    head_dim = args.dim // args.n_heads
    assert head_dim % 2 == 0, "Head dimension must be even for RoPE."
    base = args.rope_theta_base
    seq_len = args.max_seq_len

    # Basic RoPE frequency calculation
    # 10000 ** ((-2) * (i-1) / d) for i in range(1, d/2 + 1)
    freqs = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)) # [1, 2, 3, ..., head_dim/2]

    # Create positional indices
    t = torch.arange(seq_len, dtype=torch.float32) # [0, 1, 2, ..., seq_len-1]

    # Compute the outer product : Positions x Frequencies
    freqs = torch.outer(t, freqs) # [seq_len, head_dim/2]

    # Convert to complex numbers (cosine and sine components)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs) # [seq_len, head_dim/2] in complex form
    return freqs_cis

def apply_rotary_emb(x : torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """
    Apply the RoPE (Rotary Positional Embedding) to the input tensor.

    Args:
        x (torch.Tensor): The input tensor of shape [batch_size, seq_len, num_heads, head_dim].
        freqs_cis (torch.Tensor): The precomputed frequencies in complex form of shape [seq_len, head_dim/2].

    Returns:
        torch.Tensor: The tensor after applying RoPE, with the same shape as the input.
    """

    # Ensure the input tensor has the correct shape
    assert x.ndim == 4, "Input tensor must be 4-dimensional [batch_size, seq_len, num_heads, head_dim]"

    # x [B, S, H, D] --> [B, S, H, D/2, 2]
    dtype = x.dtype
    x = torch.view_as_complex(x.float().view(*x.shape[:-1], x.shape[-1] // 2, 2)) # [B, S, H, D/2] in complex form

    # freqs_cis [S, D/2] --> [1, S, 1, D/2]
    freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1)) # [1, S, 1, D/2] in complex form

    # Apply the RoPE by multiplying the complex representations and then converting back to real form
    y = torch.view_as_real(x * freqs_cis).flatten(3) # [B, S, H, D] back to real form

    return y.to(dtype) # Return to original dtype