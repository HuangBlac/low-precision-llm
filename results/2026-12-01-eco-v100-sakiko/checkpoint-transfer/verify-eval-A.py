"""Verify local A packages against V100 SHA-256 and reconstruct a delta."""

import hashlib
import json
from pathlib import Path
import shutil
import sys

import zstandard

from delta_a import digest, flatten, load, restore_delta


def inspect(log):
    lines = Path(log).read_text().splitlines()
    checksums = {}
    for line in lines:
        tokens = line.split()
        if len(tokens) == 2 and len(tokens[0]) == 64:
            checksums[Path(tokens[1]).name] = tokens[0]
    stamp = next(json.loads(l) for l in lines if l.startswith('{"staged"'))
    archived = Path(stamp["staged"])
    if hashlib.file_digest(archived.open("rb"), "sha256").hexdigest() != checksums[archived.name]:
        raise ValueError("Transferred compressed file does not match V100 SHA-256")
    output = archived.with_suffix("")
    if not output.exists():
        with archived.open("rb") as source, output.open("wb") as dest:
            with zstandard.ZstdDecompressor().stream_reader(source) as reader:
                shutil.copyfileobj(reader, dest, 1 << 20)
    if hashlib.file_digest(output.open("rb"), "sha256").hexdigest() != checksums[output.name]:
        raise ValueError("Decompressed file does not match V100 SHA-256")
    return load(output), checksums, output


base, base_checksums, base_path = inspect("stage-eval-A384.log")
current, current_checksums, current_path = inspect("stage-A-final-eval.log")
is_delta = "xor" in current
final = restore_delta(base, current) if is_delta else current
assert final["branch"] == "A" and final["seed"] == 135725581 and final["step"] == 640
print(json.dumps({
    "verified":True,
    "final_step":final["step"],
    "final_pack":current_path.name,
    "base_step":base["step"],
    "base_pack":base_path.name,
    "delta":is_delta,
    "base_tensor_sha256":digest(flatten(base)),
    "final_tensor_sha256":digest(flatten(final)),
    "byte_sha256":{**base_checksums,**current_checksums},
},indent=2))
