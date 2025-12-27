import torch
from models.attention import MultiHeadAttention

batch_size = 2
seq_len = 9
d_model = 64
n_heads = 4

x = torch.randn(batch_size, seq_len, d_model)

mha = MultiHeadAttention(d_model, n_heads)

out, attn = mha(x, x, x)

print(out.shape)   
print(attn.shape)   
