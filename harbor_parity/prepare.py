"""Derive the original-side task set from a generated Harbor dataset.

Both sides of the parity experiment must run on the same pages, with the same
instruction and in the same image. This script therefore takes everything from the
Harbor tasks themselves and writes, into a work directory:

* ``tasks.json``    one entry per task: PDF, original relative path, instruction file,
                    Docker build context and the limits declared in ``task.toml``;
* ``bench_data/``   the directory layout the original harness expects, holding exactly
                    those PDFs and exactly their test records, copied from a local
                    snapshot of the ``allenai/olmOCR-bench`` dataset.

Cross-checks (any failure aborts): the PDF inside each Harbor task is byte-identical
to the PDF in the dataset snapshot, and the test records shipped with each Harbor
task are the same lines as the snapshot's records for that PDF.

    python3 harbor_parity/prepare.py \\
        --harbor-dataset <harbor repo>/datasets/olmocr-bench-parity \\
        --dataset-snapshot <snapshot dir containing bench_data/> \\
        --work-dir <work dir>
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import MANIFEST_NAME, MANIFEST_SCHEMA, die, sha256_bytes, sha256_file, utc_now, write_json


def read_task(task_dir: Path) -> dict:
    config = tomllib.loads((task_dir / "task.toml").read_text(encoding="utf-8"))
    metadata = config.get("metadata", {})
    source_pdf = metadata.get("source_pdf")
    if not source_pdf:
        die(f"{task_dir.name}: task.toml has no [metadata] source_pdf")
    agent = config.get("agent", {})
    environment = config.get("environment", {})
    instruction_path = task_dir / "instruction.md"
    environment_dir = task_dir / "environment"
    for required in (instruction_path, environment_dir / "Dockerfile", environment_dir / "document.pdf"):
        if not required.is_file():
            die(f"{task_dir.name}: missing {required.relative_to(task_dir)}")
    oracle_path = task_dir / "solution" / "oracle.md"
    return {
        "task_id": task_dir.name,
        "task_name": config.get("task", {}).get("name"),
        "source_pdf": source_pdf,
        "category": Path(source_pdf).parent.as_posix(),
        "task_dir": str(task_dir),
        "environment_dir": str(environment_dir),
        "instruction_path": str(instruction_path),
        "instruction_sha256": sha256_file(instruction_path),
        "solution_dir": str(task_dir / "solution") if oracle_path.is_file() else None,
        "pdf_sha256": sha256_file(environment_dir / "document.pdf"),
        "agent_timeout_sec": float(agent["timeout_sec"]) if "timeout_sec" in agent else None,
        "agent_network_mode": agent.get("network_mode", "public"),
        "agent_allowed_hosts": list(agent.get("allowed_hosts", [])),
        "agent_user": agent.get("user"),
        "cpus": environment.get("cpus"),
        "memory_mb": environment.get("memory_mb"),
        "build_timeout_sec": float(environment.get("build_timeout_sec", 600.0)),
    }


def read_jsonl_lines(path: Path) -> list[str]:
    """Non-blank lines of a JSONL file, without the line terminator.

    The file is iterated the way the original loader reads it, so that only real
    line breaks separate records (``str.splitlines`` would also split on separators
    that may legally occur inside a JSON string).
    """
    with path.open(encoding="utf-8") as handle:
        return [line.rstrip("\r\n") for line in handle if line.strip()]


def harbor_task_records(task_dir: Path) -> dict[str, list[dict]]:
    """Test records shipped inside the Harbor task, parsed, keyed by JSONL file name."""
    return {path.name: [json.loads(line) for line in read_jsonl_lines(path)] for path in sorted((task_dir / "tests" / "bench_data").glob("*.jsonl"))}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--harbor-dataset", type=Path, required=True, help="Generated Harbor dataset directory (one sub-directory per task)")
    parser.add_argument("--dataset-snapshot", type=Path, required=True, help="Local copy of allenai/olmOCR-bench at the pinned revision (contains bench_data/)")
    parser.add_argument("--work-dir", type=Path, required=True, help="Output directory (created if missing)")
    parser.add_argument("--task-ids", nargs="+", default=None, help="Only these Harbor task IDs")
    parser.add_argument("--per-category", type=int, default=None, help="Only the first N tasks of each category, in task-ID order (for the small sanity check)")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing tasks.json and bench_data/ (candidate folders are kept)")
    args = parser.parse_args()

    dataset_dir = args.harbor_dataset.resolve()
    snapshot_bench = args.dataset_snapshot.resolve()
    if (snapshot_bench / "bench_data").is_dir():
        snapshot_bench = snapshot_bench / "bench_data"
    if not (snapshot_bench / "pdfs").is_dir() or not list(snapshot_bench.glob("*.jsonl")):
        die(f"{snapshot_bench} does not look like olmOCR-bench bench_data (expected pdfs/ and *.jsonl)")

    task_dirs = sorted(path for path in dataset_dir.iterdir() if (path / "task.toml").is_file())
    if not task_dirs:
        die(f"no Harbor tasks found in {dataset_dir}")
    tasks = [read_task(path) for path in task_dirs]
    if args.task_ids is not None:
        wanted = set(args.task_ids)
        unknown = wanted - {task["task_id"] for task in tasks}
        if unknown:
            die(f"unknown task IDs: {', '.join(sorted(unknown))}")
        tasks = [task for task in tasks if task["task_id"] in wanted]
    if args.per_category is not None:
        seen: dict[str, int] = defaultdict(int)
        kept = []
        for task in tasks:
            if seen[task["category"]] < args.per_category:
                seen[task["category"]] += 1
                kept.append(task)
        tasks = kept
    if not tasks:
        die("the selection is empty")

    work_dir = args.work_dir.resolve()
    bench_out = work_dir / "bench_data"
    manifest_path = work_dir / MANIFEST_NAME
    if manifest_path.exists() and not args.overwrite:
        die(f"{manifest_path} exists; pass --overwrite to replace it")

    # 1. Same pages: the PDF in every Harbor task must be the snapshot's PDF.
    by_pdf = {}
    for task in tasks:
        snapshot_pdf = snapshot_bench / "pdfs" / task["source_pdf"]
        if not snapshot_pdf.is_file():
            die(f"{task['task_id']}: {task['source_pdf']} is not in the dataset snapshot")
        if sha256_file(snapshot_pdf) != task["pdf_sha256"]:
            die(f"{task['task_id']}: environment/document.pdf differs from the snapshot's {task['source_pdf']}")
        if task["source_pdf"] in by_pdf:
            die(f"{task['source_pdf']} is used by two tasks")
        by_pdf[task["source_pdf"]] = task

    # 2. Same tests: select the snapshot's records for these PDFs, in file order.
    selected: dict[str, list[str]] = {}
    per_pdf: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for jsonl_path in sorted(snapshot_bench.glob("*.jsonl")):
        lines = []
        for line in read_jsonl_lines(jsonl_path):
            pdf = json.loads(line)["pdf"]
            if pdf in by_pdf:
                lines.append(line)
                per_pdf[pdf][jsonl_path.name].append(line)
        if lines:
            selected[jsonl_path.name] = lines
    for task in tasks:
        shipped = harbor_task_records(Path(task["task_dir"]))
        expected = {name: [json.loads(line) for line in lines] for name, lines in per_pdf[task["source_pdf"]].items()}
        if shipped != expected:
            die(f"{task['task_id']}: the test records inside the Harbor task differ from the snapshot's records for {task['source_pdf']}")
        records = [record for parsed in expected.values() for record in parsed]
        task["n_test_records"] = len(records)
        task["has_explicit_baseline"] = any(record.get("type") == "baseline" for record in records)

    # 3. Materialise bench_data/ for the original harness.
    work_dir.mkdir(parents=True, exist_ok=True)
    if (bench_out / "pdfs").exists():
        shutil.rmtree(bench_out / "pdfs")
    for stale in bench_out.glob("*.jsonl"):
        stale.unlink()
    for task in tasks:
        target = bench_out / "pdfs" / task["source_pdf"]
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(snapshot_bench / "pdfs" / task["source_pdf"], target)
    for name, lines in selected.items():
        (bench_out / name).write_text("".join(line + "\n" for line in lines), encoding="utf-8")

    instructions = {task["instruction_sha256"] for task in tasks}
    manifest = {
        "schema": MANIFEST_SCHEMA,
        "created": utc_now(),
        "harbor_dataset": str(dataset_dir),
        "dataset_snapshot_bench_data": str(snapshot_bench),
        "n_tasks": len(tasks),
        "n_test_records": sum(task["n_test_records"] for task in tasks),
        "n_graded_tests": sum(task["n_test_records"] + (0 if task["has_explicit_baseline"] else 1) for task in tasks),
        "records_per_jsonl": {name: len(lines) for name, lines in selected.items()},
        "bench_data_sha256": sha256_bytes("".join(f"{name}\n" + "\n".join(lines) + "\n" for name, lines in sorted(selected.items())).encode()),
        "distinct_instructions": len(instructions),
        "tasks": tasks,
    }
    write_json(manifest_path, manifest)

    categories: dict[str, int] = defaultdict(int)
    for task in tasks:
        categories[task["category"]] += 1
    print(f"tasks: {len(tasks)} ({', '.join(f'{name} {count}' for name, count in sorted(categories.items()))})")
    print(f"test records: {manifest['n_test_records']} in {len(selected)} JSONL file(s); graded tests incl. automatic baselines: {manifest['n_graded_tests']}")
    print(f"distinct instruction texts: {len(instructions)}")
    limits = {(task["agent_timeout_sec"], task["cpus"], task["memory_mb"], task["agent_network_mode"]) for task in tasks}
    for timeout, cpus, memory, network in sorted(limits, key=str):
        print(f"limits from task.toml: agent timeout {timeout} s, {cpus} CPUs, {memory} MB, agent-phase network '{network}'")
    print("checked: every task PDF equals the snapshot PDF; every task's test records equal the snapshot's")
    print(f"wrote {manifest_path} and {bench_out}")


if __name__ == "__main__":
    main()
