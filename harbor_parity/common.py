"""Shared helpers for the Harbor parity scripts in this directory (standard library only)."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

# Every Docker object these scripts create carries this prefix, so that clean-up
# never touches anything else on a shared Docker daemon.
DOCKER_PREFIX = "olmocr-parity"
MANIFEST_NAME = "tasks.json"
MANIFEST_SCHEMA = 1
HERE = Path(__file__).resolve().parent


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path: Path, payload: object) -> None:
    """Write JSON atomically, so an interrupted run never leaves a half-written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def die(message: str, code: int = 2) -> None:
    print(f"error: {message}", file=sys.stderr)
    raise SystemExit(code)


@dataclass
class Scrubber:
    """Replaces secret values with ``***`` before text is written anywhere."""

    secrets: list[str] = field(default_factory=list)

    def add(self, value: str | None) -> None:
        if value and len(value) >= 6 and value not in self.secrets:
            self.secrets.append(value)
            # Longest first, so that a secret containing another one is fully masked.
            self.secrets.sort(key=len, reverse=True)

    def clean(self, text: str) -> str:
        for secret in self.secrets:
            text = text.replace(secret, "***")
        return text


@dataclass
class Completed:
    returncode: int
    stdout: str
    stderr: str
    timed_out: bool = False
    duration_sec: float = 0.0


def run(
    command: list[str],
    *,
    env: dict[str, str] | None = None,
    timeout: float | None = None,
    input_text: str | None = None,
) -> Completed:
    """Run a host command and capture its output; never raises on a non-zero exit."""
    started = time.monotonic()
    process = subprocess.Popen(
        command,
        stdin=subprocess.PIPE if input_text is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    try:
        stdout, stderr = process.communicate(input=input_text, timeout=timeout)
        timed_out = False
    except subprocess.TimeoutExpired:
        process.kill()
        stdout, stderr = process.communicate()
        timed_out = True
    return Completed(process.returncode, stdout or "", stderr or "", timed_out, time.monotonic() - started)


def docker(*args: str, timeout: float | None = None, env: dict[str, str] | None = None) -> Completed:
    return run(["docker", *args], timeout=timeout, env=env)


def docker_ok(*args: str, timeout: float | None = None) -> str:
    """Run a docker command that must succeed and return its standard output."""
    result = docker(*args, timeout=timeout)
    if result.returncode != 0 or result.timed_out:
        detail = "timed out" if result.timed_out else f"exit {result.returncode}"
        raise RuntimeError(f"docker {' '.join(args[:3])} ... failed ({detail}): {result.stderr.strip()[:500]}")
    return result.stdout


def load_manifest(work_dir: Path) -> dict:
    path = work_dir / MANIFEST_NAME
    if not path.is_file():
        die(f"{path} not found; run prepare.py first")
    manifest = read_json(path)
    if not isinstance(manifest, dict) or manifest.get("schema") != MANIFEST_SCHEMA:
        die(f"{path} has an unexpected format")
    return manifest


def candidate_markdown_path(bench_data: Path, candidate: str, source_pdf: str) -> Path:
    """Where the original harness expects the output for one single-page PDF.

    ``olmocr/bench/convert.py`` names files ``<pdf name without .pdf>_pg<page>_repeat<n>.md``
    inside the candidate folder, keeping the PDF's sub-folder.
    """
    relative = Path(source_pdf)
    return bench_data / candidate / relative.parent / f"{relative.stem}_pg1_repeat1.md"
