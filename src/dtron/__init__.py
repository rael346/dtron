import dtok
import torch
from torch.nn.attention.varlen import varlen_attn


def main():
    print(dtok.add(2, 3))
    print(torch.cuda.is_available())

    device = "cuda"

    batch_size, max_seq_len, embed_dim, num_heads = 2, 512, 1024, 16
    head_dim = embed_dim // num_heads
    seq_lengths = []
    for _ in range(batch_size):
        length = torch.randint(1, max_seq_len // 64 + 1, (1,)).item() * 64
        seq_lengths.append(min(length, max_seq_len))
    seq_lengths = torch.tensor(seq_lengths, device=device)
    total_tokens = seq_lengths.sum().item()
    # Create packed query, key, value tensors
    query = torch.randn(
        total_tokens, num_heads, head_dim, dtype=torch.float16, device=device
    )
    key = torch.randn(
        total_tokens, num_heads, head_dim, dtype=torch.float16, device=device
    )
    value = torch.randn(
        total_tokens, num_heads, head_dim, dtype=torch.float16, device=device
    )
    # Build cumulative sequence tensor
    cu_seq = torch.zeros(batch_size + 1, device=device, dtype=torch.int32)
    cu_seq[1:] = seq_lengths.cumsum(0)
    max_len = seq_lengths.max().item()
    # Call varlen_attn
    output = varlen_attn(query, key, value, cu_seq, cu_seq, max_len, max_len)
    print(output)
