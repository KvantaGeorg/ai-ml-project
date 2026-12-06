"""Small character (byte) transformer over the hostname. Written out explicitly so it can be ported to JS."""
import math
import torch
from torch import nn
import torch.nn.functional as F

MAX_LEN = 64


class Block(nn.Module):
    """Pre-norm transformer block: x + MHA(LN(x)), then x + FFN(LN(x))."""
    def __init__(self, d, heads, ff):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.out = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff1, self.ff2 = nn.Linear(d, ff), nn.Linear(ff, d)
        self.drop = nn.Dropout(.1)

    def forward(self, x, pad):  # x [B,L,d], pad [B,L] True where padding
        B, L, d = x.shape
        h = self.heads
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (t.view(B, L, h, d // h).transpose(1, 2) for t in (q, k, v))
        att = q @ k.transpose(-1, -2) / math.sqrt(d // h)
        att = att.masked_fill(pad[:, None, None, :], -1e9).softmax(-1)
        y = (self.drop(att) @ v).transpose(1, 2).reshape(B, L, d)
        x = x + self.drop(self.out(y))
        return x + self.drop(self.ff2(F.gelu(self.ff1(self.ln2(x)))))


class HostTransformer(nn.Module):
    def __init__(self, d=64, heads=4, ff=128, layers=2):
        super().__init__()
        self.emb = nn.Embedding(257, d, padding_idx=0)
        self.pos = nn.Parameter(torch.zeros(MAX_LEN, d))
        nn.init.normal_(self.pos, std=.02)
        self.blocks = nn.ModuleList(Block(d, heads, ff) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, 1)

    def forward(self, x):  # x [B, MAX_LEN] byte ids (+1), 0 = padding
        pad = x == 0
        pad[:, 0] = False  # never mask everything
        z = self.emb(x) + self.pos[: x.shape[1]]
        for b in self.blocks:
            z = b(z, pad)
        z = self.ln(z)
        keep = (~pad).unsqueeze(-1).float()
        pooled = (z * keep).sum(1) / keep.sum(1)
        return self.head(pooled).squeeze(-1)


def encode_hosts(texts):
    import numpy as np
    out = np.zeros((len(texts), MAX_LEN), dtype=np.int64)
    for i, t in enumerate(texts):
        b = list(t.encode('utf-8')[:MAX_LEN])
        out[i, :len(b)] = np.array(b, dtype=np.int64) + 1
    return out
