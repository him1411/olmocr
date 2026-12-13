"""Lay the runs of both sides next to each other and compute the parity numbers.

Inputs are, per run, the original side's ``score.json`` (written by ``score.py``) and
the Harbor side's job directory. For both, the score of a run is the original
benchmark's headline number: the unweighted mean of the eight per-group pass rates, in
percent.

The script prints the per-run scores, mean and sample SEM of each side, whether the
run-score ranges overlap (the matching criterion of the Harbor adapter guide), and the
values for ``parity_experiment.json``:

    sample SEM = sqrt( sum (x_i - mean)^2 / ( n (n - 1) ) )
    match      = max(original) >= min(harbor) and max(harbor) >= min(original)
    MSE        = mean over pages of (mean of the page's score over the original runs
                 - mean over the Harbor runs)^2, with the page score = fraction of its
                 tests passed (the Harbor reward); only pages scored in every run count

    python3 harbor_parity/parity_report.py \\
        --original <work dir>/scores/<run1>/score.json <work dir>/scores/<run2>/score.json ... \\
        --harbor <harbor repo>/jobs/<job1> <harbor repo>/jobs/<job2> ...
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import harborjob
from common import die, read_json

METRIC = "Overall (mean of per-source pass rates, %)"


def mean_and_sem(values: list[float]) -> tuple[float, float | None]:
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, None
    return mean, math.sqrt(sum((value - mean) ** 2 for value in values) / (len(values) * (len(values) - 1)))


def load_original(path: Path) -> dict:
    score = read_json(path)
    if score.get("overall_percent") is None:
        die(f"{path}: the original harness printed no score for this run")
    notes = []
    state = score.get("run_state") or {}
    if state.get("failed_pages_included"):
        notes.append(f"{len(state['failed_pages_included'])} page(s) with a failed agent command")
    if state.get("timed_out_pages"):
        notes.append(f"{len(state['timed_out_pages'])} timed-out page(s)")
    pages = score.get("page_pass_fraction")
    if pages is None:
        notes.append("score.json has no per-page scores (scored before page_pass_fraction existed); rescore it for the MSE")
    return {"name": score["candidate"], "overall": score["overall_percent"], "by_source": score["by_source"], "n_tests": score["n_tests"], "notes": notes, "pages": pages}


def load_harbor(path: Path, allow_unscored: bool = False) -> dict:
    job = harborjob.load(path)
    score = harborjob.score(job)
    if score["overall_percent"] is None:
        die(f"{path}: no scored trials found")
    notes = []
    if job["exceptions"]:
        notes.append("trials with an exception: " + ", ".join(f"{count} {name}" for name, count in sorted(job["exceptions"].items())))
    if job["unscored"] and not allow_unscored:
        die(f"{path}: {len(job['unscored'])} trial(s) have no verifier result and must be rerun: {', '.join(job['unscored'][:10])}")
    if job["unscored"]:
        notes.append(f"{len(job['unscored'])} trial(s) without verifier results")
    if job["test_errors"]:
        notes.append(f"{job['test_errors']} test(s) raised an error (the original harness would report FAILED (errors))")
    if job["duplicates"]:
        die(f"{path}: {len(job['duplicates'])} task(s) occur in more than one trial. Each parity run must be its own Harbor job")
    pages = {}
    for trial in job["trials"].values():
        if trial["tests"] and trial["reward"] is not None:
            pdfs = {pdf for pdf, _ in trial["tests"]}
            if len(pdfs) == 1:
                pages[pdfs.pop()] = float(trial["reward"])
    return {"name": path.name, "overall": score["overall_percent"], "by_source": score["by_source"], "n_tests": score["n_tests"], "notes": notes, "pages": pages}


def page_mse(original: list[dict], harbor: list[dict]) -> tuple[float | None, int]:
    """Mean squared difference of the per-page run means of the two sides."""
    runs = original + harbor
    if any(run["pages"] is None for run in runs):
        return None, 0
    common = set.intersection(*(set(run["pages"]) for run in runs))
    if not common:
        return None, 0

    def side_mean(side: list[dict], page: str) -> float:
        return sum(run["pages"][page] for run in side) / len(side)

    squares = [(side_mean(original, page) - side_mean(harbor, page)) ** 2 for page in common]
    return sum(squares) / len(squares), len(common)


def describe(label: str, runs: list[float], decimals: int) -> str:
    mean, sem = mean_and_sem(runs)
    spread = "n/a (needs at least two runs)" if sem is None else f"{sem:.4f}"
    return f"{label:9s} n={len(runs)}  mean {mean:.{decimals}f}  sample SEM {spread}  range [{min(runs):.{decimals}f}, {max(runs):.{decimals}f}]"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--original", type=Path, nargs="+", required=True, help="score.json files of the original side, one per run")
    parser.add_argument("--harbor", type=Path, nargs="+", required=True, help="Harbor job directories, one per run")
    parser.add_argument("--decimals", type=int, default=2, help="Decimals kept for the per-run scores (default: 2)")
    parser.add_argument("--allow-unscored", action="store_true", help="Accept Harbor jobs in which some trials have no verifier result")
    parser.add_argument("--json", type=Path, default=None, help="Also write the parity_experiment.json values to this file")
    args = parser.parse_args()

    original = [load_original(path.resolve()) for path in args.original]
    harbor = [load_harbor(path.resolve(), args.allow_unscored) for path in args.harbor]
    # The reported strings are computed from the rounded run arrays, so that anyone can
    # recompute them from parity_experiment.json.
    original_runs = [round(run["overall"], args.decimals) for run in original]
    harbor_runs = [round(run["overall"], args.decimals) for run in harbor]

    print(f"Metric: {METRIC}\n")
    print(f"{'run':>3s}  {'original harness':>34s}  {'Harbor':>34s}")
    for index in range(max(len(original), len(harbor))):
        left = f"{original[index]['name'][:24]:24s} {original_runs[index]:9.{args.decimals}f}" if index < len(original) else ""
        right = f"{harbor[index]['name'][:24]:24s} {harbor_runs[index]:9.{args.decimals}f}" if index < len(harbor) else ""
        print(f"{index + 1:3d}  {left:>34s}  {right:>34s}")
    print()
    print(describe("original", original_runs, args.decimals))
    print(describe("Harbor", harbor_runs, args.decimals))
    overlap = max(original_runs) >= min(harbor_runs) and max(harbor_runs) >= min(original_runs)
    print(f"run-score ranges overlap: {'yes' if overlap else 'NO'}")
    mse, n_pages = page_mse(original, harbor)
    if mse is None:
        print("per-page MSE: not available (a run has no per-page scores)")
    else:
        print(f"per-page MSE between the sides' run means: {mse:.6f} over {n_pages} pages (page score = fraction of tests passed, 0 to 1)")
    if len(original_runs) != len(harbor_runs):
        print("warning: the two sides have a different number of runs")
    tests = {run["n_tests"] for run in original + harbor}
    if len(tests) != 1:
        print(f"warning: the runs do not grade the same number of tests: {sorted(tests)}")

    print(f"\n{'group':28s} {'original mean %':>16s} {'Harbor mean %':>16s}")
    for source in sorted({name for run in original + harbor for name in run["by_source"]}):
        left = [run["by_source"][source]["pass_rate_percent"] for run in original if source in run["by_source"]]
        right = [run["by_source"][source]["pass_rate_percent"] for run in harbor if source in run["by_source"]]
        print(f"{source:28s} {sum(left) / len(left) if left else float('nan'):16.2f} {sum(right) / len(right) if right else float('nan'):16.2f}")

    for side, runs in (("original", original), ("Harbor", harbor)):
        for run in runs:
            for note in run["notes"]:
                print(f"note ({side} run {run['name']}): {note}")

    def reported(values: list[float]) -> str | None:
        mean, sem = mean_and_sem(values)
        return None if sem is None else f"{mean:.{args.decimals}f} ± {sem:.4f}"

    entry = {
        "number_of_runs": len(original_runs) if len(original_runs) == len(harbor_runs) else None,
        "metrics": [
            {
                "benchmark_name": "olmOCR-Bench",
                "metric": METRIC,
                "original": reported(original_runs),
                "harbor": reported(harbor_runs),
                "original_runs": original_runs,
                "harbor_runs": harbor_runs,
            }
        ],
        "ranges_overlap": overlap,
        "per_page_mse": None if mse is None else round(mse, 6),
        "per_page_mse_pages": n_pages,
    }
    print("\nValues for parity_experiment.json (ranges_overlap and per_page_mse are informational, not fields of that file):")
    print(json.dumps(entry, indent=2, ensure_ascii=False))
    if args.json is not None:
        args.json.write_text(json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
