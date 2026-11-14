"""Compare one scored candidate of the original side with one Harbor job, page by page
and test by test.

Meant for runs in which both sides were given the same outputs (the stub agents here,
the oracle / nop agents or replaced ``solve.sh`` scripts on the Harbor side). For such
runs everything must be identical: the files that were scored and every single test
outcome. For real agent runs the comparison still shows where the two sides differ.

    python3 harbor_parity/compare_harbor.py --work-dir <work dir> --candidate <name> \\
        --harbor-job <harbor repo>/jobs/<job name>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import benchlog
import harborjob
from common import candidate_markdown_path, die, load_manifest, read_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--harbor-job", type=Path, required=True)
    parser.add_argument(
        "--task-set-only", action="store_true", help="Ignore Harbor trials of tasks that are not in the task set (for a Harbor job over the full dataset)"
    )
    parser.add_argument("--show", type=int, default=10, help="How many differences to list per kind")
    args = parser.parse_args()

    work_dir = args.work_dir.resolve()
    bench_data = work_dir / "bench_data"
    tasks = load_manifest(work_dir)["tasks"]
    score_path = work_dir / "scores" / args.candidate / "score.json"
    if not score_path.is_file():
        die(f"{score_path} not found; run score.py first")
    score = read_json(score_path)
    if score.get("overall_percent") is None:
        die("the original harness printed no score for this candidate")
    job = harborjob.load(args.harbor_job.resolve())
    if args.task_set_only:
        wanted = {task["task_id"] for task in tasks}
        job["trials"] = {task_id: trial for task_id, trial in job["trials"].items() if task_id in wanted}
        job["unscored"] = [task_id for task_id in job["unscored"] if task_id in wanted]
    harbor_score = harborjob.score(job)
    identical = True

    # 1. The files that were scored.
    same = equivalent = 0
    different, missing_trials = [], []
    for task in tasks:
        trial = job["trials"].get(task["task_id"])
        if trial is None:
            missing_trials.append(task["task_id"])
            continue
        ours = candidate_markdown_path(bench_data, args.candidate, task["source_pdf"]).read_bytes()
        if trial["output"] is None:
            # No file on the Harbor side is scored as an empty document there; this side
            # writes an empty file, as olmocr/bench/convert.py does.
            if ours == b"":
                equivalent += 1
            else:
                different.append(task["task_id"])
        elif trial["output"] == ours:
            same += 1
        else:
            different.append(task["task_id"])
    extra_trials = sorted(set(job["trials"]) - {task["task_id"] for task in tasks})
    print(f"pages: {len(tasks)} in the task set, {len(job['trials'])} in the Harbor job")
    print(f"scored files: {same} byte-identical, {equivalent} absent on the Harbor side and empty here, {len(different)} different")
    for name, items in (
        ("pages without a Harbor trial", missing_trials),
        ("Harbor trials outside the task set", extra_trials),
        ("pages with different files", different),
    ):
        if items:
            identical = False
            print(f"  {name}: {len(items)}: {', '.join(items[: args.show])}{' ...' if len(items) > args.show else ''}")
    if job["duplicates"]:
        identical = False
        print(f"  tasks with more than one Harbor trial: {len(job['duplicates'])}")
    if job["unscored"]:
        identical = False
        print(f"  Harbor trials without verifier results: {len(job['unscored'])}: {', '.join(job['unscored'][: args.show])}")
    if job["exceptions"]:
        print(f"  Harbor trials with an exception: {dict(job['exceptions'])}")

    # 2. Every test outcome.
    expected = benchlog.expected_tests(bench_data)
    failed_here = {(pdf, test_id) for pdf, test_id in score["failing_tests"]}
    harbor_tests = {key: value for trial in job["trials"].values() if trial["tests"] for key, value in trial["tests"].items()}
    only_here = sorted(set(expected) - set(harbor_tests))
    only_harbor = sorted(set(harbor_tests) - set(expected))
    outcome_differs = sorted(key for key in set(expected) & set(harbor_tests) if (key not in failed_here) != harbor_tests[key][0])
    group_differs = sorted(key for key in set(expected) & set(harbor_tests) if expected[key] != harbor_tests[key][1])
    print(
        f"tests: {len(expected)} graded here, {len(harbor_tests)} graded by Harbor; failed here {len(failed_here)}, failed on Harbor {sum(1 for passed, _ in harbor_tests.values() if not passed)}"
    )
    for name, items in (
        ("tests only on this side", only_here),
        ("tests only on the Harbor side", only_harbor),
        ("tests with a different outcome", outcome_differs),
        ("tests attributed to a different group", group_differs),
    ):
        if items:
            identical = False
            print(f"  {name}: {len(items)}")
            for pdf, test_id in items[: args.show]:
                print(f"    {pdf} {test_id}")

    # 3. The aggregates.
    print(f"{'group':28s} {'original harness':>18s} {'Harbor':>18s}")
    for source in sorted(set(score["by_source"]) | set(harbor_score["by_source"])):
        ours, theirs = score["by_source"].get(source), harbor_score["by_source"].get(source)
        left = f"{ours['passed']}/{ours['total']}" if ours else "-"
        right = f"{theirs['passed']}/{theirs['total']}" if theirs else "-"
        flag = "" if left == right else "   <-- differs"
        identical &= left == right
        print(f"{source:28s} {left:>18s} {right:>18s}{flag}")
    print(f"{'Overall (%)':28s} {score['overall_percent']:18.4f} {harbor_score['overall_percent']:18.4f}")
    if harbor_score["mean_reward"] is not None:
        print(f"{'mean page pass fraction':28s} {score['mean_page_pass_fraction']:18.4f} {harbor_score['mean_reward']:18.4f}")
    print("RESULT:", "IDENTICAL" if identical else "DIFFERENT")
    raise SystemExit(0 if identical else 1)


if __name__ == "__main__":
    main()
