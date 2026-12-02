"""Check Volta operand rounding, matched writeback and exact checkpoint continuation."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

import train
from volta_compact import _decode_rows, _encode_rows


def run(device):
    torch.set_num_threads(1)
    # Include every finite positive grid point and tie, both signs and both neighbours.
    levels = torch.arange(127, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    middle = (levels[1:] + levels[:-1])/2
    values = torch.cat([levels, middle, torch.nextafter(middle, levels[:-1]), torch.nextafter(middle, levels[1:])])
    values = torch.cat([values, -values]).reshape(1, -1)
    codes = _encode_rows(values.to(device), 1)
    assert torch.equal(codes.cpu(), values.to(torch.float8_e4m3fn).view(torch.uint8))
    torch.testing.assert_close(_decode_rows(codes, 1).cpu(), values.to(torch.float8_e4m3fn).float(), rtol=0, atol=0)
    data = np.arange(321, dtype=np.int64) % 128
    first_losses, first_codes, validations = {}, {}, {}
    with TemporaryDirectory() as work:
        for branch in ("A","C","F"):
            model, opt, compact = train.setup(branch, device, tiny=True)
            first_losses[branch] = train.update(model, opt, compact, data, device, 1, 128., length=16, microbatches=2)[0]
            if compact is not None:
                first_codes[branch] = [p.codes.cpu().clone() for p in compact.projections]
            ckpt = Path(work)/f"{branch}.pt"
            signature = {"test": True}
            train.save(ckpt, model, opt, compact, device, 1, branch, [], 128., signature)
            loss = train.update(model, opt, compact, data, device, 2, 128., length=16, microbatches=2)[0]
            ref = {key: val.clone() for key,val in model.state_dict().items()}
            other, opt2, comp2 = train.setup(branch, device, tiny=True)
            step, _, scale = train.restore(ckpt, other, opt2, comp2, device, branch, signature)
            again = train.update(other,opt2,comp2,data,device,step+1,scale,length=16,microbatches=2)[0]
            assert loss == again
            for key,val in other.state_dict().items():
                torch.testing.assert_close(val, ref[key], atol=0, rtol=0)
            if comp2 is not None:
                for expected, restored in zip(compact._groups, comp2._groups, strict=True):
                    for name in ("exp_avg", "exp_avg_sq"):
                        torch.testing.assert_close(getattr(expected,name), getattr(restored,name), atol=0,rtol=0)
            validations[branch] = train.evaluate(other, data, device, windows=2, length=16)
        assert len(set(first_losses.values())) == 1, first_losses
        assert all(torch.equal(c,f) for c,f in zip(first_codes["C"],first_codes["F"],strict=True))
    return dict(device=str(device),torch=str(torch.__version__),matched_initial_loss=first_losses,
                codec_inputs=values.numel(),continued_branches=list(validations),validation=validations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["cpu","cuda"],required=True)
    args = parser.parse_args()
    print(json.dumps(run(torch.device(args.device)),indent=2,allow_nan=False))
