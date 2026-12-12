"""Whole-model equivalence and checkpoint checks on the same small Volta graph."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from eco_followup import run_volta
import train as pilot


class FollowupModelTest(unittest.TestCase):
    def test_training_and_resume(self):
        torch.set_num_threads(1)
        device = torch.device("cpu")
        data = np.arange(641, dtype=np.int64) % 128
        expected = pilot.setup("A", device, tiny=True)
        start = pilot.update(
            *expected, data, device, 1, 128.0, length=16, microbatches=2
        )[0]
        with TemporaryDirectory() as temp:
            for branch in "BDE":
                with self.subTest(branch=branch):
                    model, opt, target = run_volta.setup(device, branch, tiny=True)
                    loss, _, scale, _ = pilot.update(
                        model,
                        opt,
                        target,
                        data,
                        device,
                        1,
                        128.0,
                        length=16,
                        microbatches=2,
                    )
                    self.assertEqual(loss, start)
                    for step in range(2, 8):
                        _, _, scale, _ = pilot.update(
                            model,
                            opt,
                            target,
                            data,
                            device,
                            step,
                            scale,
                            length=16,
                            microbatches=2,
                        )
                    ckpt = Path(temp) / f"{branch}.pt"
                    identity = {"branch": branch}
                    run_volta.checkpoint(
                        ckpt, model, opt, target, device, 7, scale, [], identity
                    )
                    ref = pilot.update(
                        model,
                        opt,
                        target,
                        data,
                        device,
                        8,
                        scale,
                        length=16,
                        microbatches=2,
                    )
                    new, newopt, newtarget = run_volta.setup(device, branch, tiny=True)
                    n, scale, evs = run_volta.restore(
                        ckpt, new, newopt, newtarget, device, identity
                    )
                    got = pilot.update(
                        new,
                        newopt,
                        newtarget,
                        data,
                        device,
                        n + 1,
                        scale,
                        length=16,
                        microbatches=2,
                    )
                    self.assertEqual(ref, got)
                    self.assertEqual(newtarget.count, 8)
                    self.assertEqual(bool(newtarget.last_diagnostics), branch == "D")
                    for name, v in model.state_dict().items():
                        torch.testing.assert_close(
                            new.state_dict()[name], v, atol=0, rtol=0
                        )
                    self.assertEqual(
                        pilot.evaluate(model, data, device, windows=2, length=16),
                        pilot.evaluate(new, data, device, windows=2, length=16),
                    )


if __name__ == "__main__":
    unittest.main()
