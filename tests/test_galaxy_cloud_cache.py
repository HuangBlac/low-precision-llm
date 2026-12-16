"""Offline cloud storage and integrity tests. No account or GPU required."""

import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/deploy"))
import galaxy_cloud_cache as cache


class Folder:
    def __init__(self, path):
        self.path = path

    def names(self):
        return {p.name for p in self.path.iterdir()}

    def cmd(self, command):
        verb, *args = command.split()
        if verb == "pwd":
            return "/"
        if verb == "cd":
            self.path /= args[0]
        if verb == "mkdir":
            (self.path / args[0]).mkdir()
        if verb == "get":
            Path(args[1]).write_bytes((self.path / args[0]).read_bytes())
        if verb == "put":
            (self.path / args[1]).write_bytes(Path(args[0]).read_bytes())
        if verb == "rename":
            (self.path / args[0]).rename(self.path / args[1])


class TestCache(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.cloud = self.root / "cloud"
        self.cloud.mkdir()
        self.inputs = self.root / "source"
        self.inputs.mkdir()
        (self.inputs / "chunks").mkdir()
        (self.inputs / "chunks/env.aa").write_bytes(b"abc")
        (self.inputs / "chunks/model.aa").write_bytes(b"def")
        self.manifest = self.root / "manifest"
        self.manifest.write_text(
            "".join(
                f"{cache.digest(p)}  {p.name}\n"
                for p in sorted((self.inputs / "chunks").iterdir())
            )
        )
        self.a = SimpleNamespace(
            mode="publish", path=self.inputs, manifest=self.manifest
        )
        self.run_transfer()

    def run_transfer(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(cache, "MANIFEST", cache.digest(self.manifest)),
            redirect_stdout(StringIO()),
        ):
            cache.transfer(self.a, Folder(self.cloud), Path(tmp))

    def test_verified_manifest_is_last_and_repeatable(self):
        self.run_transfer()
        d = self.cloud / cache.VERSION
        self.assertEqual(
            {p.name for p in d.iterdir()}, {"SHA256SUMS", "env.aa", "model.aa"}
        )
        self.assertEqual((d / "SHA256SUMS").read_bytes(), self.manifest.read_bytes())

    def test_invalid_chunk_prevents_extraction(self):
        (self.cloud / cache.VERSION / "env.aa").write_bytes(b"corrupt")
        self.a.mode = "restore"
        self.a.path = self.root / "restored"
        with self.assertRaisesRegex(ValueError, "readback mismatch"):
            self.run_transfer()
        self.assertFalse((self.a.path / "chunks/env.aa").exists())

    def test_invalid_manifest_fails_closed(self):
        (self.cloud / cache.VERSION / "SHA256SUMS").write_text("bad")
        self.a.mode = "restore"
        self.a.path = self.root / "restored"
        with self.assertRaisesRegex(ValueError, "manifest hash"):
            self.run_transfer()

    def test_restore_does_not_touch_live_model(self):
        self.a.mode = "restore"
        self.a.path = self.root / "restored"
        (self.a.path / "Qwen3-4B").mkdir(parents=True)
        with self.assertRaises(FileExistsError):
            self.run_transfer()
