"""Read the output of the unmodified ``olmocr/bench/benchmark.py``."""

from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

BASELINE_SOURCE = "baseline"
_FAIL = re.compile(r"^\s*\[FAIL\] Test (\S+) on (\S+) page (\d+) average pass ratio: ([0-9.]+) \((\d+)/(\d+) repeats passed\)")
_ERROR = re.compile(r"^\s*\[ERROR\] (.*)$")
_HEADLINE = re.compile(r"^(\S+)\s*: Average Score: (.+?) \(average of per-JSONL scores\)")
_TYPE = re.compile(r"^\s+(\w+)\s*: ([0-9.]+)% average pass rate over (\d+) tests")
_SOURCE = re.compile(r"^\s+(\S+)\s*: ([0-9.]+)% \((\d+)/(\d+) tests\)\s*$")


def expected_tests(bench_data: Path) -> dict[tuple[str, str], str]:
    """Every graded test as ``(pdf, test id) -> group``, as benchmark.py builds the list.

    Groups are the JSONL file names; a PDF without a baseline record of its own gets
    the automatic test ``<pdf>_baseline`` in the group ``baseline``.
    """
    tests: dict[tuple[str, str], str] = {}
    has_baseline: dict[str, bool] = defaultdict(bool)
    for path in sorted(bench_data.glob("*.jsonl")):
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                if not line.strip():
                    continue
                record = json.loads(line)
                tests[(record["pdf"], record["id"])] = path.name
                has_baseline[record["pdf"]] |= record.get("type") == "baseline"
    for pdf_path in sorted((bench_data / "pdfs").rglob("*.pdf")):
        pdf = pdf_path.relative_to(bench_data / "pdfs").as_posix()
        if not has_baseline[pdf]:
            tests[(pdf, f"{pdf}_baseline")] = BASELINE_SOURCE
    return tests


def parse(text: str, candidate: str) -> dict:
    """Extract the final summary and the failed tests of one candidate."""
    lines = [part for line in text.splitlines() for part in line.split("\r")]
    failures: list[tuple[str, str]] = []
    errors: list[str] = []
    in_candidate = False
    for line in lines:
        if line.startswith("Candidate: "):
            in_candidate = line.strip() == f"Candidate: {candidate}"
            continue
        if line.startswith("=" * 20):
            in_candidate = False
        if not in_candidate:
            continue
        match = _FAIL.match(line)
        if match:
            failures.append((match.group(2) + ".pdf", match.group(1)))
            continue
        match = _ERROR.match(line)
        if match:
            errors.append(match.group(1))

    headline, by_type, by_source = None, {}, {}
    in_summary = in_block = False
    for line in lines:
        if line.startswith("Final Summary"):
            in_summary = True
            continue
        if not in_summary:
            continue
        match = _HEADLINE.match(line)
        if match:
            in_block = match.group(1) == candidate
            if in_block:
                headline = match.group(2).strip()
            continue
        if not in_block:
            continue
        match = _TYPE.match(line)
        if match:
            by_type[match.group(1)] = {"pass_rate_percent": float(match.group(2)), "total": int(match.group(3))}
            continue
        match = _SOURCE.match(line)
        if match:
            by_source[match.group(1)] = {"passed": int(match.group(3)), "total": int(match.group(4))}

    half_width = None
    if headline:
        match = re.search(r"± ([0-9.]+)%", headline)
        half_width = float(match.group(1)) if match else None
    return {"headline": headline, "ci_half_width_percent": half_width, "by_type": by_type, "by_source": by_source, "failures": failures, "errors": errors}
