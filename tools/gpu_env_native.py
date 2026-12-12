"""Prepare and restore an offline uv environment for Linux x86_64 glibc."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import hashlib
from http.client import HTTPException
import json
import os
from pathlib import Path
import platform
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
from urllib.parse import unquote, urlsplit
from urllib.request import Request, urlopen
from uuid import uuid4
import zipfile


PROFILE_FILES = (".python-version", "pyproject.toml", "uv.lock")
DEFAULT_MIN_GLIBC = (2, 28)
TARGET_RE = re.compile(r"x86_64-manylinux_(\d+)_(\d+)")
GLIBC_RE = re.compile(r"(\d+)\.(\d+)")
MANIFEST = "manifest.json"
PYTHON_ARCHIVE = "python.tar.gz"
SHA256 = re.compile(r"[0-9a-f]{64}")
EXACT_VERSION = re.compile(r"[0-9]+\.[0-9]+\.[0-9]+")
GENERATION = re.compile(r"generation-[0-9a-f]{32}")
PINNED_REQUIREMENT = re.compile(r"([\w.-]+)(?:\[[\w.,-]+\])?==([^\s;\\]+)(?:\s|;|$)")
METADATA_URL = "https://raw.githubusercontent.com/astral-sh/uv/{version}/crates/{crate}/download-metadata.json"


def _parse_glibc(value):
    if value is None:
        return None
    if isinstance(value, tuple):
        return value
    match = GLIBC_RE.fullmatch(str(value).strip())
    if not match:
        raise ValueError(f"Expected glibc floor as 'MAJOR.MINOR' (e.g. '2.35'), got {value!r}")
    floor = tuple(map(int, match.groups()))
    if floor < DEFAULT_MIN_GLIBC:
        raise ValueError(f"glibc floor must be >= 2.28, got {value!r}")
    return floor


def _target_tag(glibc_floor):
    return f"x86_64-manylinux_{glibc_floor[0]}_{glibc_floor[1]}"


def _target_glibc(target):
    match = TARGET_RE.fullmatch(target or "")
    if not match:
        return None
    floor = tuple(map(int, match.groups()))
    return floor if floor >= DEFAULT_MIN_GLIBC else None


def _digest(path):
    result = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


@contextmanager
def _locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _wheel_name(url):
    parsed = urlsplit(url)
    name = unquote(parsed.path.rsplit("/", 1)[-1])
    if parsed.scheme != "https" or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Offline wheel sources must use HTTPS URLs without embedded credentials or query strings.")
    if not re.fullmatch(r"[A-Za-z0-9_.+-]+\.whl", name):
        raise ValueError(f"Unsupported wheel filename: {name!r}")
    return name


def _matches(path, digest, size=None):
    return path.is_file() and (size is None or path.stat().st_size == size) and _digest(path) == digest


def _download(url, output):
    offset = 0
    size = None
    chunk_size = 8 * 1024 * 1024
    while size is None or offset < size:
        end = min(offset + chunk_size, size) - 1 if size is not None else chunk_size - 1
        request = Request(url, headers={"Range": f"bytes={offset}-{end}"})
        for attempt in range(4):
            try:
                with urlopen(request, timeout=45) as response:
                    if response.status == 200 and offset == 0:
                        shutil.copyfileobj(response, output, length=1024 * 1024)
                        return
                    content_range = response.headers.get("Content-Range", "")
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", content_range)
                    if response.status != 206 or match is None:
                        raise OSError("server did not return the requested byte range")
                    start, stop, reported_size = map(int, match.groups())
                    if start != offset or stop != min(end, reported_size - 1) or (size is not None and size != reported_size):
                        raise OSError("server returned a different byte range")
                    block = response.read(stop - start + 2)
                    if len(block) != stop - start + 1:
                        raise OSError("incomplete byte range")
                break
            except (OSError, HTTPException):
                if attempt == 3:
                    raise
                output.seek(offset)
                output.truncate()
                time.sleep(2 ** attempt)
        output.write(block)
        offset = stop + 1
        size = reported_size


def _fetch(url, digest, size, cache, label):
    if not SHA256.fullmatch(digest):
        raise ValueError(f"A SHA-256 hash is required for {label}.")
    path = cache / "objects" / digest
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(cache / "locks" / digest):
        if _matches(path, digest, size):
            return path
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
            partial = Path(output.name)
        try:
            with partial.open("wb") as output:
                _download(url, output)
            if not _matches(partial, digest, size):
                raise OSError("download size or SHA-256 does not match")
            partial.replace(path)
            return path
        except (OSError, HTTPException) as error:
            message = getattr(error, "reason", str(error))
            raise RuntimeError(f"Unable to fetch and verify {label}: {message}") from None
        finally:
            partial.unlink(missing_ok=True)


def _json_url(url, cache):
    key = hashlib.sha256(url.encode()).hexdigest()
    path = cache / "metadata" / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(cache / "locks" / key):
        if path.is_file():
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except (UnicodeError, ValueError):
                pass
        with urlopen(url, timeout=30) as source:
            data = json.load(source)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            temporary = Path(output.name)
            json.dump(data, output)
        temporary.replace(path)
        return data


def _manylinux(tag):
    match = re.fullmatch(r"manylinux_(\d+)_(\d+)_x86_64", tag)
    if match:
        return tuple(map(int, match.groups()))
    return {"manylinux1_x86_64": (2, 5), "manylinux2010_x86_64": (2, 12), "manylinux2014_x86_64": (2, 17)}.get(tag)


def _wheel_min_glibc(name, python_version):
    _, python_tags, abi_tags, platform_tags = name[:-4].rsplit("-", 3)
    major, minor, _ = map(int, python_version.split("."))
    abi = set(abi_tags.split("."))
    native = f"cp{major}{minor}"
    generic = {f"py{major}", *(f"py{major}{value}" for value in range(minor + 1))}
    for python in python_tags.split("."):
        pure = python in generic and "none" in abi
        native_abi = python == native and bool(abi & {native, native + "m", "none"})
        stable_abi = "abi3" in abi and python.startswith(f"cp{major}") and python[3:].isdigit() and int(python[3:]) <= minor
        if pure or native_abi or stable_abi:
            break
    else:
        return None
    floors = []
    for tag in platform_tags.split("."):
        if tag == "any":
            return (0, 0)
        floor = _manylinux(tag)
        if floor is not None:
            floors.append(floor)
    return min(floors) if floors else None


def _linux_wheel(name, python_version, max_glibc=DEFAULT_MIN_GLIBC):
    floor = _wheel_min_glibc(name, python_version)
    return floor is not None and floor <= max_glibc


def _uv_environment():
    blocked = {"VIRTUAL_ENV", "CONDA_PREFIX", "PYTHONHOME", "PYTHONPATH", "PYTHONUSERBASE"}
    return {name: value for name, value in os.environ.items() if name not in blocked and not name.startswith("UV_")}


def _run(command, cwd=None):
    result = subprocess.run(command, cwd=cwd, env=_uv_environment(), capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip() or f"{command[0]} exited with status {result.returncode}")
    return result.stdout.strip()


def _check_uv(uv, version):
    reported = _run([uv, "--version"]).split()
    if reported[:2] != ["uv", version]:
        raise RuntimeError(f"Expected uv {version}, found {' '.join(reported)}.")


def _get_uv(version, python_version, cache, stage):
    release = _json_url(f"https://pypi.org/pypi/uv/{version}/json", cache)
    linux = []
    host = []
    for item in release["urls"]:
        name = item["filename"]
        if item["yanked"] or not name.endswith(".whl"):
            continue
        if _linux_wheel(name, python_version):
            linux.append(item)
        if sys.platform == "darwin" and re.search(rf"-macosx_[\d_]+_{platform.machine()}\.whl$", name):
            host.append(item)
    if len(linux) != 1 or (sys.platform == "darwin" and len(host) != 1):
        raise RuntimeError(f"uv {version} has no unambiguous wheel for the build host and Linux x86_64.")
    for item, output in [(linux[0], stage / "uv")] + ([(host[0], stage / "uv-host")] if host else []):
        archive = _fetch(item["url"], item["digests"]["sha256"], item["size"], cache, item["filename"])
        with zipfile.ZipFile(archive) as wheel, output.open("wb") as target:
            with wheel.open(f"uv-{version}.data/scripts/uv") as source:
                shutil.copyfileobj(source, target)
        output.chmod(0o755)
    host_uv = stage / "uv-host" if host else stage / "uv"
    _check_uv(host_uv, version)
    return host_uv


def _get_python(uv, uv_version, python_version, cache):
    key = f"cpython-{python_version}-linux-x86_64-gnu"
    request = json.loads(_run([uv, "python", "list", key, "--all-arches", "--all-platforms", "--all-versions", "--only-downloads", "--offline", "--no-config", "--output-format", "json"]))
    if len(request) != 1 or request[0]["key"] != key:
        raise ValueError(f"uv {uv_version} has no portable Linux x86_64 CPython {python_version} build. Select a profile with a published build.")
    metadata = None
    for crate in ("uv-python-managed", "uv-python"):
        try:
            metadata = _json_url(METADATA_URL.format(version=uv_version, crate=crate), cache)
            break
        except OSError:
            continue
    if metadata is None or key not in metadata:
        raise ValueError(f"Cannot obtain the Python SHA-256 metadata published by uv {uv_version} for {key}.")
    python = metadata[key]
    url = python["url"]
    mirror = url.replace("https://github.com/astral-sh/python-build-standalone/", "https://releases.astral.sh/github/python-build-standalone/")
    if request[0]["url"] not in (url, mirror) or not url.endswith(".tar.gz"):
        raise ValueError(f"uv {uv_version} did not publish a matching gzip archive for {key}.")
    archive = _fetch(url, python["sha256"], None, cache, key)
    with tarfile.open(archive, "r:gz") as contents:
        if not any(member.isfile() and member.name.startswith("python/include/") and member.name.endswith("/Python.h") for member in contents):
            raise ValueError(f"{key} lacks Python development headers.")
    return archive


def _host_python(uv, version, cache):
    try:
        found = _run([uv, "python", "find", version, "--offline", "--no-config", "--no-project"])
        return Path(found)
    except RuntimeError:
        install_dir = cache / "host-python"
        _run([uv, "python", "install", version, "--install-dir", install_dir, "--no-bin", "--no-config"])
        interpreters = list(install_dir.glob(f"cpython-{version}-*/bin/python3"))
        if len(interpreters) != 1:
            raise RuntimeError(f"uv did not identify a unique build-host CPython {version} in {install_dir}.")
        return interpreters[0]


def _link(source, destination):
    try:
        os.link(source, destination)
    except OSError:
        shutil.copyfile(source, destination)


def _auto_min_glibc(lock, requirements, python_version):
    names = set()
    for line in requirements.splitlines():
        if not line or line[0].isspace() or line.startswith("#"):
            continue
        requirement = PINNED_REQUIREMENT.match(line)
        if not requirement:
            raise ValueError("Offline profiles require pinned registry wheels. Paths, source repositories and direct URL requirements are unsupported.")
        name, version = requirement.groups()
        names.add((re.sub(r"[-_.]+", "-", name.lower()), version))
    required = DEFAULT_MIN_GLIBC
    for package in lock["package"]:
        if (package["name"], package["version"]) not in names:
            continue
        pkg_floors = []
        for wheel in package.get("wheels", []):
            name = _wheel_name(wheel["url"])
            floor = _wheel_min_glibc(name, python_version)
            if floor is not None:
                pkg_floors.append(floor)
        if pkg_floors:
            pkg_min = min(pkg_floors)
            if pkg_min > required:
                required = pkg_min
    return required


def _wheel_records(lock, requirements, python_version, max_glibc=DEFAULT_MIN_GLIBC):
    names = set()
    for line in requirements.splitlines():
        if not line or line[0].isspace() or line.startswith("#"):
            continue
        requirement = PINNED_REQUIREMENT.match(line)
        if not requirement:
            raise ValueError("Offline profiles require pinned registry wheels. Paths, source repositories and direct URL requirements are unsupported.")
        name, version = requirement.groups()
        names.add((re.sub(r"[-_.]+", "-", name.lower()), version))
    wheels = {}
    for package in lock["package"]:
        if (package["name"], package["version"]) not in names:
            continue
        for wheel in package.get("wheels", []):
            name = _wheel_name(wheel["url"])
            if not _linux_wheel(name, python_version, max_glibc):
                continue
            digest = wheel.get("hash", "").removeprefix("sha256:")
            if name in wheels and wheels[name]["digest"] != digest:
                raise ValueError(f"Ambiguous wheel with different SHA-256 hashes: {name}")
            wheels[name] = dict(url=wheel["url"], size=wheel.get("size"), digest=digest)
    return wheels


def _pip_sync(uv, bundle, options):
    return _run([
        uv, "pip", "sync", "--offline", "--no-config", "--no-cache", "--no-index",
        "--no-python-downloads", "--only-binary", ":all:", "--require-hashes", "--strict",
        "--allow-empty-requirements", "--find-links", bundle / "wheels", *options,
        bundle / "requirements.txt",
    ])


def _manifest(bundle):
    with (bundle / MANIFEST).open(encoding="utf-8") as source:
        manifest = json.load(source)
    if not isinstance(manifest, dict) or manifest.get("schema") != 1 or _target_glibc(manifest.get("target")) is None:
        raise ValueError("Unsupported offline GPU bundle format or wheel platform.")
    for key in ("python", "uv"):
        version = manifest.get(key)
        if not isinstance(version, str) or not EXACT_VERSION.fullmatch(version):
            raise ValueError(f"Bundle has no exact {key} version.")
    expected = {"uv", PYTHON_ARCHIVE, "requirements.txt", *(f"profile/{name}" for name in PROFILE_FILES)}
    files = manifest.get("files")
    if not isinstance(files, dict) or expected != set(files) or not isinstance(manifest.get("wheels"), dict):
        raise ValueError("Offline bundle has incomplete profile or bootstrap metadata.")
    for name, digest in files.items():
        if not isinstance(digest, str) or not SHA256.fullmatch(digest) or not _matches(bundle / name, digest):
            raise ValueError(f"Offline bundle checksum failed: {name}")
    return manifest


def _check_wheels(bundle, manifest):
    expected = manifest["wheels"]
    directory = bundle / "wheels"
    if set(expected) != {path.name for path in directory.iterdir()}:
        raise ValueError("Offline wheelhouse differs from its manifest. Recreate or retransmit the bundle.")
    for name, digest in expected.items():
        if not re.fullmatch(r"[A-Za-z0-9_.+-]+\.whl", name) or not _matches(directory / name, digest):
            raise ValueError(f"Offline bundle wheel checksum failed: {name}")


def prepare(profile: Path, bundle: Path, wheel_cache: Path, glibc: str | None = None):
    """Build or verify a portable bundle using public wheel and standalone Python metadata."""
    import tomllib

    profile, bundle, wheel_cache = (path.resolve() for path in (profile, bundle, wheel_cache))
    requested_glibc = _parse_glibc(glibc)
    if sys.platform != "darwin" and (sys.platform != "linux" or platform.machine() != "x86_64"):
        raise RuntimeError("Offline preparation requires macOS or Linux x86_64.")
    bundle.parent.mkdir(parents=True, exist_ok=True)
    bundle_key = hashlib.sha256(os.fsencode(bundle)).hexdigest()
    with _locked(wheel_cache / "locks" / bundle_key):
        if (bundle / MANIFEST).is_file():
            manifest = _manifest(bundle)
            if any(_digest(profile / name) != manifest["files"][f"profile/{name}"] for name in PROFILE_FILES):
                raise ValueError("Offline bundle belongs to a different profile. Choose an empty bundle directory.")
            if requested_glibc is not None and _target_glibc(manifest["target"]) != requested_glibc:
                raise ValueError(f"Offline bundle targets {manifest['target']}, not glibc {glibc}. Choose an empty bundle directory.")
            _check_wheels(bundle, manifest)
            return
        if bundle.exists() and (not bundle.is_dir() or any(bundle.iterdir())):
            raise ValueError("Offline bundle path must be an empty directory or a verified bundle.")
        with tempfile.TemporaryDirectory(prefix=".gpu-env-", dir=bundle.parent) as temp:
            stage = Path(temp)
            (stage / "profile").mkdir()
            (stage / "wheels").mkdir()
            for name in PROFILE_FILES:
                shutil.copyfile(profile / name, stage / "profile" / name)
            python_version = (stage / "profile/.python-version").read_text(encoding="utf-8").strip().removeprefix("cpython-")
            config = tomllib.loads((stage / "profile/pyproject.toml").read_text(encoding="utf-8"))
            tool_cfg = config.get("tool", {})
            required_uv = tool_cfg.get("uv", {}).get("required-version", "")
            cfg_glibc = _parse_glibc(tool_cfg.get("gpu-env", {}).get("min-glibc"))
            uv_version = required_uv[2:].strip() if isinstance(required_uv, str) and required_uv.startswith("==") else ""
            if not EXACT_VERSION.fullmatch(python_version) or not EXACT_VERSION.fullmatch(uv_version):
                raise ValueError("Set an exact CPython version in .python-version and tool.uv.required-version to '==X.Y.Z'.")
            host_uv = _get_uv(uv_version, python_version, wheel_cache, stage)
            interpreter = _host_python(host_uv, python_version, wheel_cache)
            requirements = _run([
                host_uv, "export", "--locked", "--offline", "--no-config", "--no-dev",
                "--no-emit-project", "--no-header", "--no-annotate", "--python", interpreter,
                "--format", "requirements-txt",
            ], cwd=stage / "profile")
            (stage / "requirements.txt").write_text(requirements + "\n", encoding="utf-8")
            lock = tomllib.loads((stage / "profile/uv.lock").read_text(encoding="utf-8"))
            min_required = _auto_min_glibc(lock, requirements, python_version)
            glibc_floor = requested_glibc or cfg_glibc or min_required
            if glibc_floor < min_required:
                raise ValueError(
                    f"Profile requires at least glibc {min_required[0]}.{min_required[1]} for Linux x86_64 wheels, "
                    f"cannot pack for {glibc_floor[0]}.{glibc_floor[1]}."
                )
            target_tag = _target_tag(glibc_floor)
            wheels = _wheel_records(lock, requirements, python_version, glibc_floor)
            _link(_get_python(host_uv, uv_version, python_version, wheel_cache), stage / PYTHON_ARCHIVE)

            def fetch(item):
                name, wheel = item
                _link(_fetch(wheel["url"], wheel["digest"], wheel["size"], wheel_cache, name), stage / "wheels" / name)

            with ThreadPoolExecutor(max_workers=4) as worker:
                list(worker.map(fetch, wheels.items()))
            try:
                with tempfile.TemporaryDirectory(prefix=".check-", dir=stage) as target:
                    _pip_sync(host_uv, stage, [
                        "--dry-run", "--python", interpreter, "--python-version", python_version,
                        "--python-platform", target_tag, "--target", target,
                    ])
            except RuntimeError as error:
                raise RuntimeError(
                    f"The lock cannot be installed from Linux x86_64 glibc {glibc_floor[0]}.{glibc_floor[1]} wheels: {error}"
                ) from None
            (stage / "uv-host").unlink(missing_ok=True)
            files = ["uv", PYTHON_ARCHIVE, "requirements.txt", *(f"profile/{name}" for name in PROFILE_FILES)]
            manifest = dict(schema=1, target=target_tag, python=python_version, uv=uv_version,
                            files={name: _digest(stage / name) for name in files},
                            wheels={name: wheel["digest"] for name, wheel in wheels.items()})
            (stage / MANIFEST).write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
            stage.replace(bundle)


def _check_interpreter(python, version, base):
    check = """
import json
from pathlib import Path
import platform
import sys
import sysconfig
print(json.dumps([platform.python_implementation(), platform.python_version(),
                  (Path(sysconfig.get_path('include')) / 'Python.h').is_file(),
                  str(Path(sys.base_prefix).resolve())]))
"""
    actual = json.loads(_run([python, "-I", "-B", "-c", check]))
    if actual != ["CPython", version, True, str(base.resolve())]:
        raise RuntimeError(f"Expected CPython {version} with Python.h under {base}, found {actual}.")


def _installed_state(generation):
    """Detect changed installed files without rereading several GB of CUDA libraries."""
    digest = hashlib.sha256()
    for directory in (generation / "python", generation / "venv"):
        for current, dirs, files in os.walk(directory):
            dirs[:] = sorted(name for name in dirs if name != "__pycache__")
            for name in sorted(dirs + files):
                path = Path(current) / name
                relative = path.relative_to(generation)
                if relative == Path("venv/.lock") or path.suffix == ".pyc":
                    continue
                info = path.lstat()
                if stat.S_ISDIR(info.st_mode):
                    continue
                digest.update(os.fsencode(relative) + b"\0")
                digest.update(f"{info.st_mode}:{info.st_size}:{info.st_mtime_ns}:{info.st_ctime_ns}\0".encode())
                if stat.S_ISLNK(info.st_mode):
                    digest.update(os.fsencode(os.readlink(path)) + b"\0")
    return digest.hexdigest()


def _cached_python(ready, uv, bundle, manifest):
    try:
        name = ready.read_text(encoding="utf-8").strip()
        if not GENERATION.fullmatch(name):
            return None
        generation = ready.parent / name
        expected = (generation / ".installed").read_text(encoding="utf-8").strip()
        if expected != _installed_state(generation):
            return None
        python = generation / "venv/bin/python"
        _check_interpreter(python, manifest["python"], generation / "python")
        _pip_sync(uv, bundle, ["--check", "--python", python])
        return python
    except (OSError, RuntimeError, ValueError):
        pass
    return None


def restore(bundle: Path, cache_root: Path) -> Path:
    """Restore the bundle without network access and return its installed Python executable."""
    if sys.platform != "linux" or platform.machine() != "x86_64":
        raise RuntimeError("Offline restoration requires Linux x86_64 with glibc.")
    bundle, cache_root = bundle.resolve(), cache_root.resolve()
    manifest = _manifest(bundle)
    required_glibc = _target_glibc(manifest["target"])
    try:
        libc = os.confstr("CS_GNU_LIBC_VERSION") or ""
    except (ValueError, OSError):
        libc = ""
    match = re.fullmatch(r"glibc (\d+)\.(\d+)", libc)
    if not match or tuple(map(int, match.groups())) < required_glibc:
        raise RuntimeError(
            f"Offline restoration requires glibc {required_glibc[0]}.{required_glibc[1]} or newer "
            f"(host reported {libc or 'unknown'})."
        )
    uv = bundle / "uv"
    _check_uv(uv, manifest["uv"])
    key = _digest(bundle / MANIFEST)
    root = cache_root / "environments" / key
    ready = root / ".ready"
    with _locked(cache_root / "locks" / key):
        cached = _cached_python(ready, uv, bundle, manifest)
        if cached is not None:
            return cached
        _check_wheels(bundle, manifest)
        # Existing jobs can retain a previous generation while the new one is built.
        generation = root / f"generation-{uuid4().hex}"
        generation.mkdir(parents=True)
        python = generation / "venv/bin/python"
        try:
            _run(["tar", "-xzf", bundle / PYTHON_ARCHIVE, "--no-same-owner", "-C", generation])
            base = generation / "python"
            base_python = base / "bin/python3"
            _check_interpreter(base_python, manifest["python"], base)
            _run([
                uv, "venv", "--offline", "--no-config", "--no-project", "--no-python-downloads",
                "--python", base_python, generation / "venv",
            ])
            _pip_sync(uv, bundle, ["--link-mode", "copy", "--python", python])
            _check_interpreter(python, manifest["python"], base)
            _pip_sync(uv, bundle, ["--check", "--python", python])
            (generation / ".installed").write_text(_installed_state(generation) + "\n", encoding="utf-8")
            pending = generation / ".pending"
            pending.write_text(generation.name + "\n", encoding="utf-8")
            pending.replace(ready)
        except BaseException:
            shutil.rmtree(generation)
            raise
    return python
