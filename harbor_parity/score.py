"""Score one candidate with the unmodified original harness, inside the task image.

The script

1. checks the state of the run that produced the candidate (``run_agent.py``): every
   page must have been handed over, and pages whose agent command failed are only
   scored when ``--include-failed`` is given;
2. builds the scoring image: the Harbor task image plus three packages that
   ``olmocr/bench/benchmark.py`` imports (see ``scoring/Dockerfile``);
3. runs ``python3 -m olmocr.bench.benchmark --dir <bench_data> --candidate <name>``
   in it, with this repository mounted read-only and without network access, and
   saves the complete output to ``<work dir>/scores/<candidate>/benchmark.log``;
4. prints the result in the layout of the Harbor adapter's ``olmocr-bench-score`` and
   writes ``score.json`` next to the log.

    python3 harbor_parity/score.py --work-dir <work dir> --candidate <name>
"""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchlog
from common import DOCKER_PREFIX, HERE, candidate_markdown_path, die, docker, docker_ok, load_manifest, read_json, run, utc_now, write_json

SCOREABLE = ("completed", "agent_timeout", "agent_failed")


def check_run(work_dir: Path, candidate: str, tasks: list[dict], include_failed: bool) -> dict:
    """Refuse to score a candidate whose run is incomplete or contains failed pages."""
    run_dir = work_dir / "runs" / candidate
    state = {"failed": [], "timeout": [], "unfinished": [], "anomalies": [], "missing_files": []}
    for task in tasks:
        record_path = run_dir / "pages" / task["task_id"] / "record.json"
        record = read_json(record_path) if record_path.is_file() else None
        if record is None or record["status"] not in SCOREABLE:
            state["unfinished"].append(task["task_id"])
            continue
        if record["status"] == "agent_failed":
            state["failed"].append(task["task_id"])
        if record["status"] == "agent_timeout":
            state["timeout"].append(task["task_id"])
        output = record.get("output") or {}
        if output.get("status") == "unreadable":
            state["anomalies"].append({"task_id": task["task_id"], "kind": output.get("kind"), "utf8": output.get("utf8")})
        if not candidate_markdown_path(work_dir / "bench_data", candidate, task["source_pdf"]).is_file():
            state["missing_files"].append(task["task_id"])
    if state["unfinished"] or state["missing_files"]:
        pages = sorted(set(state["unfinished"]) | set(state["missing_files"]))
        die(f"{len(pages)} page(s) have not been handed over by run_agent.py: {', '.join(pages[:10])}{' ...' if len(pages) > 10 else ''}")
    if state["failed"] and not include_failed:
        die(
            f"{len(state['failed'])} page(s) have a failed agent command: {', '.join(state['failed'][:10])}{' ...' if len(state['failed']) > 10 else ''}.\n"
            "Their output is not a normal result. Re-run them (run_agent.py --retry failed) or pass --include-failed to score them as they are."
        )
    return state


def scoring_image(first_task: dict) -> str:
    """Build the scoring image on top of the task image (shared build cache)."""
    base = f"{DOCKER_PREFIX}-task:scoring-base"
    docker_ok("build", "-q", "-t", base, first_task["environment_dir"], timeout=first_task.get("build_timeout_sec") or 1800)
    dockerfile = HERE / "scoring" / "Dockerfile"
    base_id = docker_ok("image", "inspect", base, "--format", "{{.Id}}").strip()
    tag = f"{DOCKER_PREFIX}-score:" + hashlib.sha256(dockerfile.read_bytes() + base_id.encode()).hexdigest()[:12]
    if docker("image", "inspect", tag).returncode != 0:
        docker_ok("build", "-q", "-t", tag, "--build-arg", f"TASK_IMAGE={base}", str(dockerfile.parent), timeout=1800)
    docker("rmi", base)
    return tag


def summarize(parsed: dict, tests: dict[tuple[str, str], str], candidate: str) -> dict:
    by_source = parsed["by_source"]
    rates = [entry["passed"] / entry["total"] for entry in by_source.values() if entry["total"]]
    failed = set(parsed["failures"])
    per_pdf_total: dict[str, int] = defaultdict(int)
    per_pdf_failed: dict[str, int] = defaultdict(int)
    failed_by_source: dict[str, int] = defaultdict(int)
    for (pdf, test_id), source in tests.items():
        per_pdf_total[pdf] += 1
        if (pdf, test_id) in failed:
            per_pdf_failed[pdf] += 1
            failed_by_source[source] += 1
    fractions = {pdf: 1 - per_pdf_failed[pdf] / total for pdf, total in per_pdf_total.items()}
    # The failed-test lines and the per-file counts are printed independently by
    # benchmark.py; they must describe the same outcome.
    consistent = not (failed - set(tests)) and all(
        by_source.get(source, {}).get("total") == sum(1 for value in tests.values() if value == source)
        and by_source[source]["total"] - by_source[source]["passed"] == failed_by_source[source]
        for source in set(tests.values())
    )
    return {
        "candidate": candidate,
        "scored": utc_now(),
        "overall_percent": 100 * sum(rates) / len(rates) if rates else None,
        "headline": parsed["headline"],
        "ci_half_width_percent": parsed["ci_half_width_percent"],
        "n_tests": len(tests),
        "by_source": {name: {**entry, "pass_rate_percent": 100 * entry["passed"] / entry["total"]} for name, entry in sorted(by_source.items())},
        "by_type": parsed["by_type"],
        "mean_page_pass_fraction": sum(fractions.values()) / len(fractions) if fractions else None,
        "n_pages": len(fractions),
        "pages_at_full_score": sum(1 for value in fractions.values() if value == 1.0),
        # Fraction of the page's tests that passed: the same number as the Harbor reward of that page.
        "page_pass_fraction": dict(sorted(fractions.items())),
        "log_consistent": consistent,
        "errors": parsed["errors"],
        "failing_tests": sorted([pdf, test_id] for pdf, test_id in failed),
    }


def format_summary(score: dict) -> str:
    """Same layout as the Harbor adapter's ``olmocr-bench-score``."""
    half_width = "" if score["ci_half_width_percent"] is None else f"± {score['ci_half_width_percent']:0.1f}% "
    lines = [
        "Final Summary with 95% Confidence Intervals:",
        f"{score['candidate']:20s} : Average Score: {score['overall_percent']:0.1f}% {half_width}(average of per-JSONL scores) over {score['n_tests']} tests",
    ]
    for test_type, entry in sorted(score["by_type"].items()):
        lines.append(f"    {test_type:8s}: {entry['pass_rate_percent']:0.1f}% average pass rate over {entry['total']} tests")
    lines += ["", "    Results by JSONL file:"]
    for source, entry in score["by_source"].items():
        lines.append(f"        {source:30s}: {entry['pass_rate_percent']:0.1f}% ({entry['passed']}/{entry['total']} tests)")
    lines += [
        "",
        f"    Harbor mean reward (mean of per-task pass fractions): {score['mean_page_pass_fraction']:.4f} over {score['n_pages']} scored page(s)",
        f"    Overall, unrounded: {score['overall_percent']:.4f}%",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--candidate", required=True, help="Candidate folder inside <work dir>/bench_data")
    parser.add_argument("--include-failed", action="store_true", help="Score pages whose agent command failed with whatever output they left")
    parser.add_argument("--no-run-check", action="store_true", help="Score a candidate folder that was not produced by run_agent.py")
    parser.add_argument("--keep-image", action="store_true", help="Keep the scoring image for the next call")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    bench_data = work_dir / "bench_data"
    manifest = load_manifest(work_dir)
    tasks = manifest["tasks"]
    if not (bench_data / args.candidate).is_dir():
        die(f"{bench_data / args.candidate} does not exist")
    state = None if args.no_run_check else check_run(work_dir, args.candidate, tasks, args.include_failed)
    if state and state["anomalies"]:
        print(
            f"note: {len(state['anomalies'])} unreadable output(s) (not a regular file or not UTF-8) are scored as empty documents: {', '.join(item['task_id'] for item in state['anomalies'][:10])}",
            file=sys.stderr,
        )

    image = scoring_image(tasks[0])
    out_dir = work_dir / "scores" / args.candidate
    out_dir.mkdir(parents=True, exist_ok=True)
    name = f"{DOCKER_PREFIX}-score-" + hashlib.sha256(f"{work_dir}\0{args.candidate}".encode()).hexdigest()[:10]
    docker("rm", "-f", name)
    command = [
        "docker", "run", "--rm", "--name", name, "--network", "none",
        "-v", f"{HERE.parent}:/olmocr:ro", "-v", f"{bench_data}:/data:ro",
        "-w", "/olmocr", "-e", "PYTHONDONTWRITEBYTECODE=1",
        image, "python3", "-m", "olmocr.bench.benchmark", "--dir", "/data", "--candidate", args.candidate,
    ]  # fmt: skip
    result = run(command)
    log_text = result.stdout + ("\n--- standard error ---\n" + result.stderr if result.stderr else "")
    (out_dir / "benchmark.log").write_text(log_text, encoding="utf-8")
    if not args.keep_image:
        docker("rmi", image)
    if result.returncode != 0:
        die(f"benchmark.py exited with status {result.returncode}; see {out_dir / 'benchmark.log'}", code=4)

    parsed = benchlog.parse(result.stdout, args.candidate)
    if parsed["errors"] or not parsed["by_source"]:
        write_json(
            out_dir / "score.json",
            {"candidate": args.candidate, "scored": utc_now(), "overall_percent": None, "errors": parsed["errors"], "headline": parsed["headline"]},
        )
        print(f"The original harness reported errors and printed no score ({parsed['headline']}):", file=sys.stderr)
        for error in parsed["errors"][:20]:
            print(f"  {error}", file=sys.stderr)
        die(
            "Average Score: FAILED (errors) - a test raised an error; the original harness gives no score for this run. See README, 'Known differences'", code=4
        )

    score = summarize(parsed, benchlog.expected_tests(bench_data), args.candidate)
    if state is not None:
        score["run_state"] = {"failed_pages_included": state["failed"], "timed_out_pages": state["timeout"], "output_anomalies": state["anomalies"]}
    write_json(out_dir / "score.json", score)
    print(format_summary(score))
    if state and (state["failed"] or state["timeout"]):
        print(f"\n    NOTE: {len(state['failed'])} page(s) with a failed agent command and {len(state['timeout'])} timed-out page(s) are part of this score.")
    if not score["log_consistent"]:
        die("the failed tests listed in benchmark.log do not add up to its per-file counts", code=5)
    print(f"\nfull output of the original harness: {out_dir / 'benchmark.log'}\nnumbers: {out_dir / 'score.json'}")


if __name__ == "__main__":
    main()
