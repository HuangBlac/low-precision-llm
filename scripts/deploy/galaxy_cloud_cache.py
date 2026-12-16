"""Low-priority OpenSSH SFTP cache for the December 16 Qwen3-4B release. Linux only."""

import argparse
import getpass
import hashlib
import os
import pty
import re
import select
import shutil
import subprocess
import sys
import tempfile
import termios
import time
from pathlib import Path

MANIFEST = "c4a557a2c448c392239914ae5b92b8956781925fde7dfb20a37b74d131073d28"
VERSION = "qwen3-4b-infer-" + MANIFEST[:12]
HOST = "pan.blockelite.cn"
KEY = "[pan.blockelite.cn]:15022 ssh-ed25519 AAAAC3NzaC1lZDI1NTE5AAAAID8jg73XO5vAivWsGWqbIbWDMsIbNBXvua0VbuqByI8M"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Cloud:
    def __init__(self, user, password, tmp, limit):
        pin = tmp / "known_hosts"
        pin.write_text(KEY + "\n")
        self.pid, self.fd = pty.fork()
        if not self.pid:
            os.environ["TERM"] = "dumb"
            os.execvp(
                "sftp",
                [
                    "sftp",
                    "-F",
                    "/dev/null",
                    "-P",
                    "15022",
                    "-v",
                    "-l",
                    str(limit),
                    "-o",
                    "UserKnownHostsFile=" + str(pin),
                    "-o",
                    "StrictHostKeyChecking=yes",
                    "-o",
                    "HostKeyAlgorithms=ssh-ed25519",
                    "-o",
                    "ConnectTimeout=15",
                    "-o",
                    "ServerAliveInterval=20",
                    "-o",
                    "NumberOfPasswordPrompts=1",
                    "-o",
                    "PreferredAuthentications=password",
                    user + "@" + HOST,
                ],
            )
        self.receive(b"password:", 40)
        if termios.tcgetattr(self.fd)[3] & termios.ECHO:
            raise RuntimeError("refusing an unmasked password prompt")
        os.write(self.fd, password + b"\n")
        self.receive(b"sftp> ", 45)
        print("SFTP connected", flush=True)

    def receive(self, marker, timeout):
        data = b""
        end = time.monotonic() + timeout
        while not data.rstrip().lower().endswith(marker.rstrip()):
            if not select.select([self.fd], [], [], max(0, end - time.monotonic()))[0]:
                raise TimeoutError("SFTP response timed out")
            try:
                b = os.read(self.fd, 8192)
            except OSError:
                b = b""
            if not b:
                for tag in [
                    b"Authenticated to ",
                    b"Authentication succeeded",
                    b"Authentications that can continue",
                    b"No more authentication methods",
                    b"Exit status",
                    b"subsystem request failed",
                    b"Connection refused",
                    b"Connection closed by remote host",
                    b"Too many authentication failures",
                    b"Permission denied",
                    b"Received disconnect",
                    b"Broken pipe",
                    b"Connection reset by peer",
                    b"Sending subsystem",
                ]:
                    if tag in data:
                        print("sftp status:", tag.decode(), flush=True)
                for problem in [
                    b"Permission denied",
                    b"Connection closed",
                    b"Connection reset",
                    b"Disconnected",
                    b"Connection refused",
                    b"Host key verification failed",
                    b"Broken pipe",
                ]:
                    if problem.lower() in data.lower():
                        raise RuntimeError("SFTP: " + problem.decode())
                raise RuntimeError("SFTP ended before expected prompt")
            data = (data + b)[-131072:]
        return data.decode(errors="replace").replace("\r", "")

    def cmd(self, cmd):
        os.write(self.fd, cmd.encode() + b"\n")
        msg = self.receive(b"sftp> ", 600)
        msg = "\n".join(l for l in msg.splitlines() if not l.startswith("debug1:"))
        if re.search(
            r"not found|no such|fail|permission denied|cannot|couldn.t|error|quota|invalid|not a directory",
            msg,
            re.IGNORECASE,
        ):
            raise RuntimeError("SFTP command failed: " + cmd.split()[0])
        return msg

    def names(self):
        return {s.strip() for s in self.cmd("ls -1").splitlines()}

    def close(self):
        try:
            os.write(self.fd, b"bye\n")
        except OSError:
            pass
        os.close(self.fd)
        os.waitpid(self.pid, 0)


def transfer(a, cloud, tmp):
    root = a.path.resolve()
    if not re.fullmatch(r"[/a-zA-Z0-9._-]+", str(root)):
        raise ValueError("use plain ASCII paths without spaces")
    if "CloudData" in {v.rstrip("/") for v in cloud.names()}:
        cloud.cmd("cd CloudData")
    print("cloud root", cloud.cmd("pwd").strip(), flush=True)
    upload = a.mode == "publish"
    if VERSION not in cloud.names():
        if not upload:
            raise FileNotFoundError(VERSION)
        cloud.cmd("mkdir " + VERSION)
    cloud.cmd("cd " + VERSION)
    existing = cloud.names()
    manifest = tmp / "SHA256SUMS"
    if upload:
        shutil.copyfile(a.manifest, manifest)
    else:
        cloud.cmd(f"get SHA256SUMS {manifest}")
        if any(
            (root / d).exists()
            for d in ["Qwen3-4B", "w3a16_gptq_cot", "reasoning-infer-v1"]
        ):
            raise FileExistsError("restore to a fresh directory")
        root.mkdir(mode=0o700, parents=True, exist_ok=True)
        (root / "chunks").mkdir(exist_ok=True)
    if digest(manifest) != MANIFEST:
        raise ValueError("manifest hash mismatch")
    items = [line.split() for line in manifest.read_text().splitlines()]
    if upload:
        items.append((MANIFEST, "SHA256SUMS"))
    start = time.monotonic()
    for i, (sha, name) in enumerate(items, 1):
        chunk = name.startswith(("model.", "env."))
        path = root / "chunks" / name if chunk else root / name
        if name == "SHA256SUMS":
            path = manifest
        if upload:
            until = time.monotonic() + 5400
            while not path.is_file():
                if time.monotonic() > until:
                    raise FileNotFoundError(path)
                time.sleep(10)
            if digest(path) != sha:
                raise ValueError("incomplete source: " + name)
            if name not in existing:
                cloud.cmd(f"put {path} {name}.partial")
            source = name if name in existing else name + ".partial"
            target = tmp / "readback"
        else:
            if path.exists():
                if digest(path) != sha:
                    raise ValueError("conflicting local file: " + name)
                continue
            target = path.with_name(name + ".partial")
            source = name
        cloud.cmd(f"get {source} {target}")
        if digest(target) != sha:
            raise ValueError("readback mismatch: " + name)
        if upload:
            target.unlink()
            if name not in existing:
                cloud.cmd(f"rename {source} {name}")
        else:
            target.rename(path)
        print(
            time.strftime("%T"),
            i,
            len(items),
            name,
            "SHA256_OK",
            round(time.monotonic() - start, 1),
            flush=True,
        )
    if upload and not {n for _, n in items} <= cloud.names():
        raise RuntimeError("incomplete cloud inventory")
    print("VERIFIED", VERSION, MANIFEST, flush=True)
    if not upload:
        for stem, dirs in [
            ("env", ["reasoning-infer-v1"]),
            ("model", ["Qwen3-4B", "w3a16_gptq_cot"]),
        ]:
            if any((root / d).exists() for d in dirs):
                raise FileExistsError("extract only in fresh directory")
            with subprocess.Popen(
                ["tar", "--no-same-owner", "-xf", "-", "-C", str(root)],
                stdin=subprocess.PIPE,
            ) as tar:
                for _, name in items:
                    if name.startswith(stem + "."):
                        with (root / "chunks" / name).open("rb") as f:
                            shutil.copyfileobj(f, tar.stdin, 1024 * 1024)
                tar.stdin.close()
                if tar.wait():
                    raise RuntimeError("failed to extract " + stem)
        env = root / "reasoning-infer-v1"
        subprocess.run([env / "gpu-env", "warm", env], check=True)
        subprocess.run(
            [
                env / "gpu-env",
                "check",
                env,
                "--",
                "python",
                "-c",
                "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name())",
            ],
            check=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["publish", "restore"])
    p.add_argument("path", type=Path)
    p.add_argument("--user", required=True)
    p.add_argument("--manifest", type=Path, default=Path("SHA256SUMS"))
    p.add_argument("--limit", type=int, default=90000, help="OpenSSH limit in Kbit/s")
    a = p.parse_args()
    if not a.user.isdecimal() or not 1 <= a.limit <= 1000000:
        p.error("invalid user or bandwidth")
    os.umask(0o077)
    password = (
        getpass.getpass("智星云个人云盘 SFTP 专用密码（非 Mac 密码）: ").encode()
        if sys.stdin.isatty()
        else sys.stdin.buffer.readline().rstrip(b"\r\n")
    )
    if not password or b"\n" in password:
        sys.exit("No password")
    with tempfile.TemporaryDirectory(prefix="lpcloud-") as d:
        client = Cloud(a.user, password, Path(d), a.limit)
        del password
        try:
            transfer(a, client, Path(d))
        finally:
            client.close()
