#!/usr/bin/env python3
"""Extend the installed ai-galaxy-compute MCP with SSH artifact operations."""

import argparse
import hashlib
import ipaddress
import json
import os
import re
import shlex
import shutil
import socket
import subprocess
import tempfile
import time
import tomllib
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlencode
from urllib.request import urlopen

from ai_galaxy_compute.mcp_server import get_instance, main, mcp
from mcp.types import ToolAnnotations


def load_compute_env():
    """Restore only this server's non-secret settings if the launcher omitted them."""
    keys = ("AI_GALAXY_CREDENTIALS_FILE", "AI_GALAXY_STATE_DIR", "AI_GALAXY_SSH_INTERFACE")
    config = Path.home() / ".codex/config.toml"
    if all(os.environ.get(k) for k in keys) or not config.is_file():
        return
    with config.open("rb") as stream:
        server = tomllib.load(stream).get("mcp_servers", {}).get("aiGalaxyCompute", {})
    for k in keys:
        v = server.get("env", {}).get(k)
        if not os.environ.get(k) and isinstance(v, str) and v:
            os.environ[k] = v


def check_connection():
    """Use the same credential validation and API client as the MCP, without printing keys."""
    from ai_galaxy_compute.mcp_server import _client
    from urllib.parse import urlsplit

    stage = "credentials"
    try:
        client = _client()
        print("credentials: loaded")
        if os.environ.get("CODEX_SANDBOX_NETWORK_DISABLED") == "1":
            print("network: disabled by Codex sandbox")
            return 2
        stage = "DNS"
        host = urlsplit(client.base_url).hostname
        socket.getaddrinfo(host, 443, type=socket.SOCK_STREAM)
        print(f"DNS: {host} resolved")
        stage = "API"
        client.get_apikey_info()
        print("API: authenticated")
        return 0
    except Exception as exc:
        print(f"{stage}: failed ({type(exc).__name__})")
        return 1


RESULTS = Path(__file__).resolve().parents[1] / "results"
NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]*\Z")
HOST_KEY_NAME = re.compile(r"(?:[A-Za-z0-9_][A-Za-z0-9_.-]*|\[[A-Za-z0-9_.-]+\]:[0-9]+)\Z")
RUN_PATH = re.compile(r"/[A-Za-z0-9_./-]+\Z")
ARTIFACT_SUFFIXES = (".json", ".jsonl", ".log", ".out", ".err", ".txt", ".md", ".csv", ".tsv", ".sha256", ".sh")
READ_ONLY = ToolAnnotations(readOnlyHint=True, destructiveHint=False, openWorldHint=True)
TRANSIENT_SSH = re.compile(r"connection (?:closed|reset|refused|timed out)|operation timed out|broken pipe", re.I)
PROXY_DNS_POOL = ipaddress.IPv4Network("198.18.0.0/15")

REMOTE_MANIFEST = """
import hashlib, json, os, sys
from pathlib import Path
root = Path(sys.argv[1])
suffixes, selected = json.loads(sys.argv[2])
if not root.is_dir():
    sys.exit("Remote run directory does not exist: " + str(root))
files = []
for path in sorted(root.iterdir()):
    if selected and path.name not in selected:
        continue
    if path.is_symlink() or not path.is_file() or not path.name.endswith(tuple(suffixes)):
        continue
    with path.open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        digest = hashlib.sha256()
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    files.append({"name": path.name, "bytes": size, "sha256": digest.hexdigest()})
print(json.dumps(files))
"""


def galaxy_ssh_address(host):
    if not host.endswith(".blockelite.cn"):
        return host
    resolved = socket.getaddrinfo(host, None, socket.AF_INET, socket.SOCK_STREAM)
    if not resolved or not all(ipaddress.IPv4Address(item[4][0]) in PROXY_DNS_POOL for item in resolved):
        return host

    # Some local proxies synthesize a DNS address for this TCP service.
    query = urlencode({"name": host, "type": "A"})
    with urlopen(f"https://dns.alidns.com/resolve?{query}", timeout=7) as response:
        answer = json.load(response)
    for record in answer.get("Answer", []):
        if record["type"] == 1 and record["name"].rstrip(".") == host:
            address = ipaddress.IPv4Address(record["data"])
            if address.is_global:
                return str(address)
    raise RuntimeError(f"Could not recover a public IPv4 address for {host}.")


def ssh_command(instance_name, ssh_alias, host_key_alias):
    if not instance_name and not ssh_alias:
        raise ValueError("Provide an instance_name or a configured ssh_alias.")
    options = [
        "/usr/bin/ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
        "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=10", "-o", "ServerAliveCountMax=2",
        "-o", "ClearAllForwardings=yes",
    ]
    for value in (instance_name, ssh_alias):
        if value and not NAME.fullmatch(value):
            raise ValueError("Invalid SSH alias or instance name.")
    if host_key_alias:
        if not HOST_KEY_NAME.fullmatch(host_key_alias):
            raise ValueError("Invalid known_hosts entry name.")
        options.extend(["-o", f"HostKeyAlias={host_key_alias}"])
    if not instance_name:
        return [*options, "--", ssh_alias]

    info = get_instance(instance_name)
    if str(info.get("status")) != "1":
        raise ValueError(f"Instance is not running (provider status {info.get('status')}).")
    host, user = info.get("host"), info.get("username")
    port = int(info.get("ssh_port") or 0)
    if not host or not user or not NAME.fullmatch(host) or not NAME.fullmatch(user) or not 0 < port < 65536:
        raise ValueError("Provider did not return a valid SSH endpoint.")
    address = galaxy_ssh_address(host)
    if address != host:
        if not host_key_alias:
            original_address = host if port == 22 else f"[{host}]:{port}"
            options.extend(["-o", f"HostKeyAlias={original_address}"])
        interface = os.environ.get("AI_GALAXY_SSH_INTERFACE")
        if interface:
            socket.if_nametoindex(interface)
            options.extend(["-4", "-B", interface])
    return [*options, "-o", f"HostName={address}", "-p", str(port), "-l", user, "--", ssh_alias or host]


def remote(ssh, argv, *, output=subprocess.PIPE, timeout=35):
    command = [*ssh, shlex.join(argv)]
    for attempt in range(3):
        result = subprocess.run(
            command, stdin=subprocess.DEVNULL, stdout=output,
            stderr=subprocess.PIPE, timeout=timeout, check=False,
        )
        if not result.returncode:
            return result.stdout
        error = result.stderr.decode(errors="replace").strip()
        if attempt == 2 or result.returncode != 255 or not TRANSIENT_SSH.search(error):
            raise RuntimeError(error or f"SSH exit {result.returncode}")
        if output != subprocess.PIPE:
            output.seek(0)
            output.truncate()
        time.sleep(attempt + 1)


def manifest(ssh, run_path, names):
    if not RUN_PATH.fullmatch(run_path) or ".." in PurePosixPath(run_path).parts:
        raise ValueError("Provide an absolute remote run directory without parent traversal.")
    if any(not NAME.fullmatch(name) for name in names):
        raise ValueError("Artifact names must be plain filenames.")
    selection = json.dumps([ARTIFACT_SUFFIXES, names])
    files = json.loads(remote(ssh, ["python3", "-c", REMOTE_MANIFEST, run_path, selection]))
    if any(not NAME.fullmatch(entry["name"]) for entry in files):
        raise ValueError("Remote artifact contains an unsupported filename.")
    missing = set(names) - {entry["name"] for entry in files}
    if missing:
        raise FileNotFoundError(f"Remote artifacts missing or unsupported: {', '.join(sorted(missing))}")
    return files


def file_digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@mcp.tool(annotations=READ_ONLY)
def ssh_probe(instance_name: str = "", ssh_alias: str = "", host_key_alias: str = "") -> dict[str, Any]:
    """Verify SSH using existing local keys and known_hosts. An instance name supplies the current endpoint; an optional SSH alias supplies the local identity profile. Set host_key_alias only to a verified existing known_hosts entry."""
    ssh = ssh_command(instance_name, ssh_alias, host_key_alias)
    hostname = remote(ssh, ["hostname"]).decode().strip()
    return {"status": "connected", "hostname": hostname}


@mcp.tool(annotations=READ_ONLY)
def run_artifacts(
    run_path: str, instance_name: str = "", ssh_alias: str = "", host_key_alias: str = "",
    names: list[str] | None = None,
) -> dict[str, Any]:
    """List SHA-256 hashes and sizes of saved metrics and logs in one remote run directory."""
    ssh = ssh_command(instance_name, ssh_alias, host_key_alias)
    return {"run_path": run_path, "files": manifest(ssh, run_path, names or [])}


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, idempotentHint=True, openWorldHint=True))
def pull_run_artifacts(
    run_path: str, archive_name: str, instance_name: str = "", ssh_alias: str = "",
    host_key_alias: str = "", names: list[str] | None = None,
) -> dict[str, Any]:
    """Copy a remote run's saved metrics and logs to a new local results directory, with SHA-256 verification and no overwrite."""
    if not NAME.fullmatch(archive_name):
        raise ValueError("Provide a single archive directory name under results/.")
    ssh = ssh_command(instance_name, ssh_alias, host_key_alias)
    files = manifest(ssh, run_path, names or [])
    if not files:
        return {"status": "no_saved_artifacts", "run_path": run_path, "files": []}
    target = RESULTS / archive_name
    if target.exists() or target.is_symlink():
        if target.is_symlink() or not target.is_dir():
            raise FileExistsError(str(target))
        if all(
            (entry_path := target / entry["name"]).is_file()
            and not entry_path.is_symlink()
            and file_digest(entry_path) == entry["sha256"]
            for entry in files
        ):
            return {"status": "already_verified", "directory": str(target), "files": files}
        raise FileExistsError(f"Archive differs from the remote run: {target}")

    with tempfile.TemporaryDirectory(prefix="compute-mcp-") as temporary:
        staged = Path(temporary) / "artifacts"
        staged.mkdir()
        for entry in files:
            path = staged / entry["name"]
            source = str(PurePosixPath(run_path, entry["name"]))
            with path.open("xb") as handle:
                remote(ssh, ["cat", "--", source], output=handle, timeout=120)
            if path.stat().st_size != entry["bytes"] or file_digest(path) != entry["sha256"]:
                raise RuntimeError(f"Remote artifact changed during transfer: {entry['name']}")

        # Claim the final name exclusively before publishing any verified file.
        target.mkdir(exist_ok=False)
        try:
            for path in staged.iterdir():
                with path.open("rb") as source, (target / path.name).open("xb") as dest:
                    shutil.copyfileobj(source, dest)
        except Exception:
            for path in target.iterdir():
                path.unlink()
            target.rmdir()
            raise
    return {"status": "archived", "directory": str(target), "files": files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--query", choices=("check", "costs", "kept_disks", "catalog"),
                        help="Run a read-only query instead of starting the MCP server")
    args = parser.parse_args()
    load_compute_env()
    if args.query:
        from ai_galaxy_compute import mcp_server
        if args.query == "check" or os.environ.get("CODEX_SANDBOX_NETWORK_DISABLED") == "1":
            raise SystemExit(check_connection())
        print(json.dumps(getattr(mcp_server, args.query)(), ensure_ascii=False, indent=2))
        raise SystemExit(0)
    main()
