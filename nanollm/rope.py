import torch
from nanollm.model_args import GPTConfig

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
    freqs_cis = torch.stack((freqs.cos(), freqs.sin()), dim=-1) # [seq_len, head_dim // 2, 2]
    return freqs_cis

def apply_rotary_emb(x : torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """
    Apply the RoPE (Rotary Positional Embedding) to the input tensor.

    Args:
        x (torch.Tensor): The input tensor of shape [batch_size, seq_len, num_heads, head_dim].
        freqs_cis (torch.Tensor): Sliced cos/sin frequencies of shape [seq_len, head_dim/2, 2].

    Returns:
        torch.Tensor: The tensor after applying RoPE, with the same shape as the input.
    """

    assert x.ndim == 4, "Input tensor must be 4-dimensional [batch_size, seq_len, num_heads, head_dim]"
    assert freqs_cis.size(0) == x.size(1), "Sequence length of freqs_cis must match the input tensor"
    dtype = x.dtype

    # x [B, S, H, D] --> [B, S, H, D/2]
    x1, x2 = x.float().view(*x.shape[:-1], -1, 2).unbind(-1)

    cos, sin = freqs_cis.view(1, x.size(1), 1, -1, 2).unbind(-1)
  
    out1 = x1 * cos - x2 * sin
    out2 = x1 * sin + x2 * cos
    y = torch.stack((out1, out2), dim=-1).flatten(3)                                                                                
    return y.to(dtype)