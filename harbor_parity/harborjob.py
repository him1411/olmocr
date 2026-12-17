"""Read a Harbor job directory produced by the olmOCR-Bench adapter."""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

RESULTS_NAME = "olmocr_bench_results.json"


def load(job_dir: Path) -> dict:
    """Per-task facts of a Harbor job (or of a run made of several jobs): output file, per-test outcomes, exceptions.

    Returns ``{"trials": {task_id: {...}}, "duplicates": [...], "exceptions": Counter,
    "unscored": [...]}``. A task that occurs in more than one trial is reported in
    ``duplicates`` and only its first trial is kept.
    """
    trials: dict[str, dict] = {}
    duplicates, unscored = [], []
    exceptions: Counter = Counter()
    test_errors = 0
    output_status: Counter = Counter()
    # A run is one Harbor job, or a directory whose sub-directories are the jobs of one
    # run made in parts (for example to renew short-lived credentials between parts).
    # Trial results are the result.json files that name a task; job-level ones do not.
    for result_path in sorted([*job_dir.glob("*/result.json"), *job_dir.glob("*/*/result.json")]):
        trial_dir = result_path.parent
        result = json.loads(result_path.read_text(encoding="utf-8"))
        if "task_name" not in result:
            continue
        task_id = str(result.get("task_name", trial_dir.name)).rsplit("__", 1)[-1]
        exception = (result.get("exception_info") or {}).get("exception_type")
        if exception:
            exceptions[exception] += 1
        if task_id in trials:
            duplicates.append(task_id)
            continue
        artifact = trial_dir / "artifacts" / "workspace" / "output.md"
        output = artifact.read_bytes() if artifact.is_file() and not artifact.is_symlink() else None
        results_path = trial_dir / "verifier" / RESULTS_NAME
        tests = None
        if results_path.is_file():
            results = json.loads(results_path.read_text(encoding="utf-8"))
            tests = {(results["pdf"], test["id"]): (bool(test["passed"]), test["source"]) for test in results["tests"]}
            test_errors += sum(1 for test in results["tests"] if test.get("error"))
            if "output_status" in results:
                output_status[results["output_status"]] += 1
        else:
            unscored.append(task_id)
        reward = ((result.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        trials[task_id] = {"trial": trial_dir.name, "output": output, "tests": tests, "exception": exception, "reward": reward}
    return {
        "trials": trials,
        "duplicates": duplicates,
        "exceptions": exceptions,
        "unscored": unscored,
        "test_errors": test_errors,
        "output_status": output_status,
    }


def score(job: dict) -> dict:
    """Overall (mean of the per-group pass rates, in percent) and the group counts."""
    groups: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    rewards = []
    for trial in job["trials"].values():
        if trial["tests"] is None:
            continue
        for passed, source in trial["tests"].values():
            groups[source][1] += 1
            groups[source][0] += int(passed)
        if trial["reward"] is not None:
            rewards.append(trial["reward"])
    by_source = {name: {"passed": passed, "total": total, "pass_rate_percent": 100 * passed / total} for name, (passed, total) in sorted(groups.items())}
    rates = [entry["pass_rate_percent"] for entry in by_source.values()]
    return {
        "overall_percent": sum(rates) / len(rates) if rates else None,
        "by_source": by_source,
        "n_tests": sum(entry["total"] for entry in by_source.values()),
        "mean_reward": sum(rewards) / len(rewards) if rewards else None,
        "n_scored_trials": len(rewards),
    }
