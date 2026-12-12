"""Emulate reduction-axis NVFP4 operands; GEMMs accumulate in FP32."""
import random
import torch

SEEDS = random.Random()
LIB = None
SHADER = """
#include <metal_stdlib>
using namespace metal;
kernel void fp4(device const float* x, device float* y, device const float* amax,
                constant int& seed, constant int& stochastic,
                uint i [[thread_position_in_grid]]) {
    float v = x[i], m = abs(v);
    for (ushort d=1; d<16; d*=2) m=max(m,simd_shuffle_xor(m,d));
    float tensor_scale = max(amax[0]/2688.f, 1.e-30f);
    float b = clamp(m/(6.f*tensor_scale), 0.f, 448.f);
    float u = exp2(max(-9.f, floor(log2(max(b,1.e-30f)))-3.f));
    float scale = min(448.f,rint(b/u)*u)*tensor_scale;
    float z = min(6.f,abs(v)/max(scale,1.e-30f));
    float step = z<2.f ? 0.5f : (z<4.f ? 1.f : 2.f);
    // E2M1 has an additional change in spacing at 1? Both adjacent steps are 0.5.
    float code=z/step;
    uint h=i ^ uint(seed);
    h ^= h>>16; h*=0x7feb352d; h^=h>>15; h*=0x846ca68b; h^=h>>16;
    float draw=float(h>>8)*0x1p-24f;
    float rounded=stochastic ? floor(code)+float(draw<fract(code)) : rint(code);
    y[i]=copysign(rounded*step*scale,v);
}
"""

def q4(x, stochastic=False):
    global LIB
    if LIB is None:
        LIB = torch.mps.compile_shader(SHADER)
    x = x.contiguous()
    assert x.shape[-1] % 16 == 0 and x.numel() % 32 == 0
    y = torch.empty_like(x)
    LIB.fp4(x, y, x.detach().abs().amax(), SEEDS.randrange(2**30) if stochastic else 0,
            int(stochastic), threads=x.numel(), group_size=min(256, x.numel()))
    return y

def bf(x):
    return x.to(torch.bfloat16).float()

def rotate(x, signs, had):
    return ((x.reshape(-1, 16) * signs) @ had).reshape_as(x)

class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, mode, had):
        ctx.save_for_backward(x, w, had)
        ctx.mode = mode
        encode = q4 if mode == 'nvfp4' else bf
        return encode(x) @ encode(w).T

    @staticmethod
    def backward(ctx, grad):
        x, w, had = ctx.saved_tensors
        dy = grad.reshape(-1, w.shape[0])
        xt = x.reshape(-1, w.shape[1]).T
        if ctx.mode == 'nvfp4':
            dx = q4(dy, True) @ q4(w.T, True).T
            # Same orthogonal transform on both operands along the token dimension.
            signs = torch.randint(0, 2, (16,), device=x.device).float()*2-1
            dw = q4(rotate(dy.T, signs, had), True) @ q4(rotate(xt, signs, had), True).T
        else:
            dx = bf(dy) @ bf(w)
            dw = bf(dy).T @ bf(xt).T
        return dx.reshape_as(x), dw, None, None
