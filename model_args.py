from dataclasses import dataclass

@dataclass
class GPTConfig:
    max_seq_len : int = 1024 # block size
    vocab_size : int = 50257
    n_layers : int = 12 # number of dense layers
    n_heads : int = 12 # number of attention heads
    dim : int = 768 # dim or n_embd, embedding dimension
    norm_eps : float = 1e-5 # epsilon for RMSNorm
    rope_theta_base : float = 10000.0 # base for RoPE frequency calculation