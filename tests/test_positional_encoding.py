import torch
from models.positional_encoding import (
    LearnedPositionalEncoding,
    SpatialPositionalEncoding
)

batch = 2
seq_len = 9
d_model = 64

x = torch.zeros(batch, seq_len, d_model)

pe = LearnedPositionalEncoding(d_model)
out = pe(x)
print(out.shape)  

spe = SpatialPositionalEncoding(d_model)
out2 = spe(x)
print(out2.shape)  
