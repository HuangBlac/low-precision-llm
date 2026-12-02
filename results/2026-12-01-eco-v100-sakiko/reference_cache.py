"""Reuse deterministic FP8 grid endpoints across A's eight microbatches per update."""

import torch
import volta_model


class ReferenceGrid:
    def __init__(self):
        self.original = volta_model.row_quant
        self.cache = {}

    def clear(self):
        self.cache.clear()

    def __call__(self, x, stochastic):
        if not stochastic:
            return self.original(x, False)
        key = (x.data_ptr(), x._version)
        grid = self.cache.get(key)
        if grid is None:
            w = x.float()
            amax = w.abs().amax(dim=-1, keepdim=True)
            scale = torch.where(amax > 0, amax / 448, 1.0)
            v = (w / scale).clamp(-448, 448)
            mag = v.abs()
            spacing = torch.exp2(torch.floor(torch.log2(mag.clamp_min(2**-6))) - 3)
            index = mag / spacing
            low = index.floor()
            probability = index - low
            sign = v.sign()

            def operand(level):
                code = (sign * level * spacing).clamp(-448, 448).to(torch.float8_e4m3fn)
                return (code.float() * scale).to(torch.float16)

            grid = probability, operand(low), operand(low + 1)
            self.cache[key] = grid
        probability, lower, upper = grid
        # This draw occupies exactly the same position in the default device RNG.
        return torch.where(torch.rand_like(probability) < probability, upper, lower)
