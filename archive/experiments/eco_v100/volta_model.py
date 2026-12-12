"""Volta FP16 compute port of the project model; E4M3 operands use software conversion."""
import torch
from torch import nn
from torch.nn import functional as F

def row_quant(x, stochastic):
    values = x.float()
    amax = values.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 448, 1.0)
    v = (values / scale).clamp(-448, 448)
    if stochastic:
        mag = v.abs()
        spacing = torch.exp2((torch.floor(torch.log2(mag.clamp_min(2**-6))) - 3))
        index = mag / spacing
        low = index.floor()
        v = v.sign() * (low + (torch.rand_like(mag) < index - low)) * spacing
    return (v.to(torch.float8_e4m3fn).float() * scale).to(torch.float16)


class Quantize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, stochastic):
        return row_quant(x, stochastic)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None


class Projection(nn.Linear):
    def forward(self, x):
        return F.linear(Quantize.apply(x, False), Quantize.apply(self.weight, True))


class Block(nn.Module):
    def __init__(self, width, heads, ffn):
        super().__init__()
        self.heads = heads
        self.q, self.k, self.v, self.o = [Projection(width, width, bias=False) for _ in range(4)]
        self.gate, self.up = [Projection(width, ffn, bias=False) for _ in range(2)]
        self.down = Projection(ffn, width, bias=False)
        self.norm1, self.norm2 = nn.RMSNorm(width, eps=1e-5), nn.RMSNorm(width, eps=1e-5)

    def forward(self, x, cos, sin):
        a = self.norm1(x).to(torch.float16)
        def heads(y):
            return y.view(y.size(0), y.size(1), self.heads, 128).transpose(1, 2)
        def rotate(y):
            left, right = y.chunk(2, dim=-1)
            return torch.cat((left*cos-right*sin, left*sin+right*cos), dim=-1)
        attention = F.scaled_dot_product_attention(rotate(heads(self.q(a))), rotate(heads(self.k(a))), heads(self.v(a)), is_causal=True)
        x = x + self.o(attention.transpose(1, 2).reshape_as(x))
        a = self.norm2(x).to(torch.float16)
        return x + self.down(F.silu(self.gate(a))*self.up(a))


class Model(nn.Module):
    def __init__(self, vocab, layers, width, heads, ffn):
        super().__init__()
        self.embed = nn.Embedding(vocab, width)
        self.blocks = nn.ModuleList(Block(width, heads, ffn) for _ in range(layers))
        self.norm = nn.RMSNorm(width, eps=1e-5)
        self.head = nn.Linear(width, vocab, bias=False)
        freq = torch.outer(torch.arange(512), 10000 ** (-torch.arange(0, 128, 2)/128))
        self.register_buffer("cos", freq.cos().half())
        self.register_buffer("sin", freq.sin().half())
        with torch.no_grad():
            for p in self.parameters():
                if p.ndim == 2:
                    p.normal_(0, 0.02)

    def forward(self, tokens):
        x = self.embed(tokens).to(torch.float16)
        for block in self.blocks:
            x = block(x, self.cos[:tokens.size(1)], self.sin[:tokens.size(1)])
        return self.head(self.norm(x))
