"""Cache the wheels recorded in a uv.lock before renting a Linux GPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
from pathlib import Path
from tempfile import NamedTemporaryFile
import time
import tomllib
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen


UV_WHEEL = {
    "url": "https://files.pythonhosted.org/packages/8b/99/fad906311e48fce22e4db71ee4c3df29bdb17b29eb36878f52b8dcd79237/uv-0.13.10-py3-none-manylinux_2_17_x86_64.manylinux2014_x86_64.whl",
    "size": 17653768,
    "hash": "sha256:7cc9c41b43d583e34c781fd3446405b06e9c5fa2db468ce2a534d353db6429e5",
}


def download(url, size, output):
    chunk_size = 8 * 1024 * 1024
    for start in range(0, size, chunk_size):
        end = min(start + chunk_size, size) - 1
        request = Request(url, headers={"Range": f"bytes={start}-{end}"})
        for attempt in range(4):
            try:
                with urlopen(request, timeout=25) as response:
                    if response.status == 206:
                        if response.headers.get("Content-Range") != f"bytes {start}-{end}/{size}":
                            raise OSError("Unexpected HTTP range")
                    elif start or size > chunk_size:
                        raise OSError("Range request was ignored")
                    data = response.read(end - start + 2)
                    if len(data) != end - start + 1:
                        raise OSError("Incomplete wheel download")
                break
            except (OSError, HTTPException):
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        output.write(data)


def fetch(wheel, directory):
    url = wheel["url"]
    target = directory / Path(unquote(urlsplit(url).path)).name
    expected = wheel["hash"].removeprefix("sha256:")

    def matches(path):
        if path.stat().st_size != wheel["size"]:
            return False
        with path.open("rb") as source:
            return hashlib.file_digest(source, "sha256").hexdigest() == expected

    if target.exists() and matches(target):
        return
    with NamedTemporaryFile(dir=directory, delete=False) as tmp:
        partial = Path(tmp.name)
    try:
        with partial.open("wb") as output:
            download(url, wheel["size"], output)
        if not matches(partial):
            raise ValueError(f"Wheel checksum mismatch: {target.name}")
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("profile", type=Path, help="directory containing uv.lock")
    parser.add_argument("destination", type=Path, help="persistent wheel directory")
    args = parser.parse_args()
    with (args.profile / "uv.lock").open("rb") as source:
        packages = tomllib.load(source)["package"]
    wheels = [wheel for package in packages for wheel in package.get("wheels", [])]
    wheels.append(UV_WHEEL)
    args.destination.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for _ in pool.map(lambda wheel: fetch(wheel, args.destination), wheels):
            pass
    print(f"Verified {len(wheels)} wheels in {args.destination.resolve()}")
