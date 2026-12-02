"""Exploratory key ablation added after the plain and BF16-small trajectories were seen."""
import argparse
from pathlib import Path

import torch
import pilot


class UnigramTable(pilot.Table):
    def read(self, tokens):
        assert self.kind == "bf16"
        # Independent hash/key spaces, same row counts and concatenation as the two suffix heads.
        first = (tokens * 1000003) % self.counts[0]
        second = (tokens * 1009837) % self.counts[1] + self.counts[0]
        rows, inverse = torch.unique(torch.stack((first, second), -1), return_inverse=True)
        values = self.master[rows].float()
        if torch.is_grad_enabled():
            values.requires_grad_()
            self.pending = rows, values
        return values[inverse].flatten(-2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    pilot.ARM["unigram_small"] = ("bf16", False)
    pilot.Table = UnigramTable
    pilot.run("unigram_small", args.output, pilot.SEED)
