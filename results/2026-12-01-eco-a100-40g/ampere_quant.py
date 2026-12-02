"""E4M3 finite rounding for SM80 when Triton cannot lower the FP8 cast."""
import torch


def round_e4m3(values):
    magnitude = values.abs()
    spacing = torch.exp2(torch.floor(torch.log2(magnitude.clamp_min(2**-6))) - 3)
    return values.sign() * (magnitude / spacing).round() * spacing


@torch.compile(fullgraph=True)
def row_quant(x, stochastic):
    values = x.float()
    amax = values.abs().amax(dim=-1, keepdim=True)
    scale = torch.where(amax > 0, amax / 448, 1.0)
    normalized = (values / scale).clamp(-448, 448)
    if stochastic:
        magnitude = normalized.abs()
        spacing = torch.exp2(torch.floor(torch.log2(magnitude.clamp_min(2**-6))) - 3)
        index = magnitude / spacing
        low = index.floor()
        normalized = normalized.sign() * (low + (torch.rand_like(magnitude) < index - low)) * spacing
    return (round_e4m3(normalized) * scale).to(torch.bfloat16)


def check(device):
    # Every finite E4M3 grid point, every midpoint, and both adjacent FP32 values.
    codes = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    middle = (codes[:-1] + codes[1:]) / 2
    values = torch.cat((codes, middle, torch.nextafter(middle, codes[:-1]),
                        torch.nextafter(middle, codes[1:]), torch.linspace(0, 448, 65537)))
    values = torch.cat((values, -values)).to(device)
    expected = values.cpu().to(torch.float8_e4m3fn).float().to(device)
    torch.testing.assert_close(round_e4m3(values), expected, atol=0, rtol=0)
    print(f"{device}: {values.numel()} finite inputs match E4M3 exactly", flush=True)


if __name__ == "__main__":
    import eco_memory_gate as gate
    check("cuda")
    gate.row_quant = row_quant
    gate.main()
