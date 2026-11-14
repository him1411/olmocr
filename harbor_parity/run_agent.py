"""Run an agent on every page of the task set, the way Harbor 0.25.0 runs it.

For each page (one Harbor task) this script

1. builds the task's own image from the Harbor task's ``environment/`` directory;
2. starts the task container with the CPU and memory limits from ``task.toml``, behind
   an egress-control sidecar (``egress_sidecar/``, Harbor's own sidecar definition);
3. installs the agent while the network is open (the task's environment baseline);
4. switches the network to the task's agent-phase policy: with ``no-network`` only the
   agent's model endpoint stays reachable;
5. runs the agent with the unchanged ``instruction.md`` text under the task's time limit;
6. copies ``/workspace/output.md`` byte for byte to
   ``<work dir>/bench_data/<candidate>/<category>/<pdf name>_pg1_repeat1.md``, or writes
   an empty file when the agent produced none (as ``olmocr/bench/convert.py`` does);
7. records what happened in ``<work dir>/runs/<candidate>/pages/<task id>/``.

The run can be interrupted and started again: pages that already have a final record
are skipped. Credentials are read from the environment when the script runs and are
handed to the container by name; they are never written to a file, a log or a command
line.

    python3 harbor_parity/run_agent.py --work-dir <work dir> --candidate <name> \\
        --agent claude-code --model anthropic/<model id> --agent-version <x.y.z>
"""

from __future__ import annotations

import argparse
import atexit
import hashlib
import os
import re
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import (
    DOCKER_PREFIX,
    HERE,
    Scrubber,
    candidate_markdown_path,
    die,
    docker,
    docker_ok,
    load_manifest,
    read_json,
    sha256_bytes,
    sha256_file,
    utc_now,
    write_json,
)
from profiles import available_profiles
from profiles.base import AgentProfile, ExecResult, StepFailed

OUTPUT_PATH = "/workspace/output.md"
SIDECAR_READY_FILE = "/tmp/harbor-docker-egress-control-sidecar.ready"
SCOREABLE = ("completed", "agent_timeout", "agent_failed")
# Statuses after which nothing was handed to the scorer; such pages are always re-run.
UNFINISHED = ("setup_failed", "runner_error", "interrupted")
RESERVED_ENV = {"PATH", "HOME", "DOCKER_HOST", "DOCKER_CONFIG", "DOCKER_CONTEXT", "DOCKER_TLS_VERIFY", "DOCKER_CERT_PATH"}
TAIL_BYTES = 2_000_000

_active_lock = threading.Lock()
_active_containers: set[str] = set()
_active_networks: set[str] = set()
_stop = threading.Event()


def _remove_active() -> None:
    """Remove the containers and networks of pages that are still running."""
    with _active_lock:
        containers, networks = sorted(_active_containers), sorted(_active_networks)
    if containers:
        docker("rm", "-f", *containers)
    for network in networks:
        docker("network", "rm", network)


def _on_signal(signum, _frame) -> None:
    _stop.set()
    _remove_active()
    raise KeyboardInterrupt


class Page:
    """Everything needed to run one task once."""

    def __init__(self, task: Mapping, attempt_dir: Path, settings: Settings):
        self.task = task
        self.attempt_dir = attempt_dir
        self.settings = settings
        digest = hashlib.sha256(f"{settings.candidate}\0{task['task_id']}".encode()).hexdigest()[:10]
        stem = f"{DOCKER_PREFIX}-{task['task_id'][:40].strip('-')}-{digest}"
        self.main = f"{stem}-main"
        self.sidecar = f"{stem}-egress"
        self.network = f"{stem}-net"
        self.image = f"{DOCKER_PREFIX}-task:{task['task_id']}"
        self.commands: list[dict] = []
        self.deadline: float | None = None

    # -- container access for profiles -------------------------------------------
    def exec(
        self,
        command: str,
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
        secret_env: tuple[str, ...] = (),
        label: str = "",
        log_name: str = "setup.log",
        timeout: float | None = None,
        container: str | None = None,
        shell: tuple[str, ...] = ("bash", "-c"),
    ) -> ExecResult:
        """``docker exec`` with Harbor's conventions; values travel in the environment."""
        if _stop.is_set():
            raise KeyboardInterrupt
        args = ["docker", "exec"]
        process_env = dict(os.environ)
        for name, value in (env or {}).items():
            if name in RESERVED_ENV:
                raise ValueError(f"environment variable {name} cannot be set for the agent")
            args += ["-e", name]
            process_env[name] = value
        for name in secret_env:
            args += ["-e", name]
        if user:
            args += ["-u", user]
        args += [container or self.main, *shell, command]
        if self.deadline is not None:
            remaining = self.deadline - time.monotonic()
            timeout = remaining if timeout is None else min(timeout, remaining)

        scrub = self.settings.scrubber.clean
        log_path = self.attempt_dir / log_name
        started = time.monotonic()
        tail = bytearray()
        timed_out = False
        with log_path.open("a", encoding="utf-8") as log:
            names = sorted([*(env or {}), *secret_env])
            log.write(f"### {label or 'exec'} | user={user or 'default'} | env names={names}\n$ {scrub(command)}\n")
            log.flush()
            if timeout is not None and timeout <= 0:
                timed_out, returncode = True, -1
            else:
                process = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=process_env)

                def pump() -> None:
                    assert process.stdout is not None
                    for raw in process.stdout:
                        text = scrub(raw.decode("utf-8", errors="replace"))
                        log.write(text)
                        tail.extend(text.encode("utf-8"))
                        if len(tail) > 2 * TAIL_BYTES:
                            del tail[: len(tail) - TAIL_BYTES]

                reader = threading.Thread(target=pump, daemon=True)
                reader.start()
                try:
                    returncode = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    timed_out = True
                    process.kill()
                    returncode = process.wait()
                reader.join(timeout=10)
            duration = time.monotonic() - started
            log.write(f"\n### exit={returncode} timed_out={timed_out} duration={duration:.1f}s\n\n")
        self.commands.append(
            {"label": label, "user": user or "default", "exit_code": returncode, "timed_out": timed_out, "duration_sec": round(duration, 2), "env_names": names}
        )
        return ExecResult(returncode, tail.decode("utf-8", errors="replace"), timed_out, duration)

    def upload(self, host_path: Path | str, container_path: str) -> None:
        docker_ok("cp", f"{host_path}/.", f"{self.main}:{container_path}")

    def download(self, container_path: str, host_path: Path) -> bool:
        host_path.parent.mkdir(parents=True, exist_ok=True)
        result = docker("cp", f"{self.main}:{container_path}", str(host_path))
        if result.returncode != 0:
            return False
        self._scrub_tree(host_path)
        return True

    def _scrub_tree(self, path: Path) -> None:
        """Mask secret values in files copied out of the container."""
        secrets = [secret.encode() for secret in self.settings.scrubber.secrets]
        if not secrets:
            return
        files = [path] if path.is_file() else [item for item in path.rglob("*") if item.is_file() and not item.is_symlink()]
        for item in files:
            if item.stat().st_size > 200_000_000:
                continue
            data = item.read_bytes()
            cleaned = data
            for secret in secrets:
                cleaned = cleaned.replace(secret, b"***")
            if cleaned != data:
                item.write_bytes(cleaned)


class Settings:
    def __init__(self, args: argparse.Namespace, profile: AgentProfile, work_dir: Path, manifest: dict, sidecar_image: str | None):
        self.candidate: str = args.candidate
        self.profile = profile
        self.work_dir = work_dir
        self.bench_data = work_dir / "bench_data"
        self.run_dir = work_dir / "runs" / args.candidate
        self.manifest = manifest
        self.sidecar_image = sidecar_image
        self.agent_timeout_override: float | None = args.agent_timeout_sec
        self.timeout_multiplier: float = args.timeout_multiplier
        self.setup_timeout: float = args.setup_timeout_sec
        self.network: str = args.network
        self.extra_hosts: list[str] = args.allow_host or []
        self.sidecar_network: str = args.sidecar_network
        self.keep_containers: bool = args.keep_containers
        self.keep_images: bool = args.keep_images
        self.scrubber = Scrubber()
        for secret in profile.secret_values():
            self.scrubber.add(secret)

    def agent_timeout(self, task: Mapping) -> float | None:
        base = self.agent_timeout_override or task.get("agent_timeout_sec")
        return None if base is None else base * self.timeout_multiplier

    def phase_policy(self, task: Mapping) -> dict:
        """The agent-phase network policy, resolved as Harbor resolves it.

        ``public``: no restriction. ``no-network`` / ``allowlist``: only the task's own
        allow-list plus the agent's inference host; hosts given with ``--allow-host``
        replace the automatically added inference host.
        """
        mode = "public" if self.network == "public" else task.get("agent_network_mode", "public")
        if mode == "public":
            return {"mode": "public", "restricted": False, "allowed_hosts": []}
        hosts = list(task.get("agent_allowed_hosts") or []) if mode == "allowlist" else []
        hosts += self.extra_hosts if self.extra_hosts else (self.profile.model_hosts() if self.profile.uses_model else [])
        return {"mode": mode, "restricted": True, "allowed_hosts": list(dict.fromkeys(hosts))}


def build_sidecar_image() -> str:
    context = HERE / "egress_sidecar"
    digest = hashlib.sha256()
    for path in sorted(item for item in context.rglob("*") if item.is_file() and item.name != "README.md" and not item.name.startswith("LICENSE")):
        digest.update(path.relative_to(context).as_posix().encode() + b"\0" + path.read_bytes())
    tag = f"{DOCKER_PREFIX}-egress:{digest.hexdigest()[:12]}"
    if docker("image", "inspect", tag).returncode != 0:
        docker_ok("build", "-q", "-t", tag, str(context), timeout=900)
    return tag


def classify_output(page: Page) -> str:
    probe = (
        f'p={OUTPUT_PATH}; if [ -L "$p" ]; then echo symlink; elif [ -d "$p" ]; then echo directory; '
        'elif [ -f "$p" ]; then echo file; elif [ -e "$p" ]; then echo other; else echo missing; fi'
    )
    result = page.exec(probe, label="classify output", log_name="collect.log")
    kind = result.output.strip().splitlines()[-1] if result.output.strip() else "missing"
    return kind if kind in {"symlink", "directory", "file", "other", "missing"} else "missing"


def collect_output(page: Page) -> dict:
    """Copy the agent's output into the candidate folder.

    One rule, the same as in the Harbor adapter's verifier: an output that is missing,
    is not a regular file (directory, link, special file) or is not valid UTF-8 is
    scored as an empty document. The reason is recorded as ``status``: ``ok``,
    ``missing`` or ``unreadable``.
    """
    task, settings = page.task, page.settings
    kind = classify_output(page)
    data = b""
    if kind == "file":
        with tempfile.TemporaryDirectory(prefix="olmocr-parity-") as temporary:
            copy = Path(temporary) / "output.md"
            result = docker("cp", f"{page.main}:{OUTPUT_PATH}", str(copy))
            if result.returncode != 0 or not copy.is_file() or copy.is_symlink():
                kind = "missing"
            else:
                data = copy.read_bytes()
    try:
        data.decode("utf-8")
        is_utf8 = True
    except UnicodeDecodeError:
        is_utf8 = False
    status = "missing" if kind == "missing" else ("ok" if kind == "file" and is_utf8 else "unreadable")
    original = {"bytes": len(data), "sha256": sha256_bytes(data)}
    if status != "ok":
        data = b""
    target = candidate_markdown_path(settings.bench_data, settings.candidate, task["source_pdf"])
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary_target = target.with_name(target.name + ".tmp")
    temporary_target.write_bytes(data)
    os.replace(temporary_target, target)
    return {
        "status": status,
        "kind": kind,
        "utf8": is_utf8,
        "bytes": len(data),
        "sha256": sha256_bytes(data),
        "agent_file": original,
        "candidate_file": target.relative_to(settings.bench_data).as_posix(),
    }


def run_page(task: Mapping, attempt: int, settings: Settings) -> dict:
    page_dir = settings.run_dir / "pages" / task["task_id"]
    attempt_dir = page_dir / f"attempt-{attempt}"
    attempt_dir.mkdir(parents=True, exist_ok=True)
    page = Page(task, attempt_dir, settings)
    profile = settings.profile
    policy = settings.phase_policy(task)
    use_sidecar = policy["restricted"]
    record: dict = {
        "task_id": task["task_id"],
        "source_pdf": task["source_pdf"],
        "candidate": settings.candidate,
        "attempt": attempt,
        "status": "runner_error",
        "started": utc_now(),
        "agent": {"profile": profile.name, "model": profile.model, "requested_version": profile.version},
        "limits": {"agent_timeout_sec": settings.agent_timeout(task), "cpus": task.get("cpus"), "memory_mb": task.get("memory_mb")},
        "network": {**policy, "enforced_by_sidecar": use_sidecar, "sidecar_network": settings.sidecar_network if use_sidecar else None},
        "agent_exit_code": None,
        "timed_out": False,
        "failure_class": None,
        "output": None,
        "agent_report": None,
        "usage": None,
        "error": None,
    }
    timings: dict[str, float] = {}
    started_total = time.monotonic()

    def finish(status: str, error: str | None = None) -> dict:
        record.update({"status": status, "error": error, "finished": utc_now(), "commands": page.commands})
        timings["total_sec"] = round(time.monotonic() - started_total, 1)
        record["timings"] = timings
        write_json(attempt_dir / "record.json", record)
        write_json(page_dir / "record.json", record)
        return record

    try:
        if _stop.is_set():
            raise KeyboardInterrupt
        # 1. The task's own image, from the Harbor task's build context.
        phase = time.monotonic()
        instruction = Path(task["instruction_path"]).read_text(encoding="utf-8")
        if sha256_file(Path(task["instruction_path"])) != task["instruction_sha256"]:
            return finish("setup_failed", "instruction.md changed since prepare.py ran")
        build = docker("build", "-q", "-t", page.image, task["environment_dir"], timeout=task.get("build_timeout_sec") or 1800)
        if build.returncode != 0 or build.timed_out:
            return finish("setup_failed", f"image build failed: {build.stderr.strip()[-400:]}")
        record["image_id"] = build.stdout.strip()
        timings["build_sec"] = round(time.monotonic() - phase, 1)

        # 2. Containers. With a restricted agent phase the task container shares the
        #    network namespace of an egress-control sidecar, as in Harbor.
        phase = time.monotonic()
        if _stop.is_set():
            raise KeyboardInterrupt
        labels = ["--label", f"{DOCKER_PREFIX}.candidate={settings.candidate}", "--label", f"{DOCKER_PREFIX}.task={task['task_id']}"]
        with _active_lock:
            _active_networks.add(page.network)
            _active_containers.update({page.main, page.sidecar})
        docker_ok("network", "create", *labels, page.network)
        limits = []
        if task.get("cpus"):
            limits += ["--cpus", str(task["cpus"])]
        if task.get("memory_mb"):
            limits += ["--memory", f"{task['memory_mb']}m"]
        if use_sidecar:
            docker_ok(
                "run", "-d", "--name", page.sidecar, *labels, "--network", "bridge" if settings.sidecar_network == "bridge" else page.network, "--init",
                "--cap-add", "NET_ADMIN", "--cap-add", "NET_RAW",
                "-e", "EGRESS_CONTROL_INITIAL_NETWORK_MODE=public", "-e", "EGRESS_CONTROL_INITIAL_ALLOWED_HOSTS=",
                "--entrypoint", "/opt/egress-sidecar/entrypoint.sh", settings.sidecar_image,
            )  # fmt: skip
            ready_by = time.monotonic() + 60
            while docker("exec", page.sidecar, "test", "-f", SIDECAR_READY_FILE).returncode != 0:
                if time.monotonic() > ready_by:
                    return finish("setup_failed", "egress sidecar did not become ready")
                time.sleep(0.5)
            network_args = ["--network", f"container:{page.sidecar}"]
        else:
            network_args = ["--network", page.network]
        docker_ok("run", "-d", "--name", page.main, *labels, *network_args, *limits, page.image, "sh", "-c", "sleep infinity")
        timings["start_sec"] = round(time.monotonic() - phase, 1)

        # 3. Agent set-up with the baseline network policy (public for these tasks).
        phase = time.monotonic()
        page.deadline = time.monotonic() + settings.setup_timeout
        page.exec(
            "mkdir -p /logs/verifier /logs/agent /logs/artifacts && chmod 777 /logs/verifier /logs/agent /logs/artifacts", user="root", label="create log dirs"
        )
        try:
            record["setup"] = profile.setup(page, task)
        except StepFailed as exc:
            return finish("setup_failed", str(exc))
        if time.monotonic() > page.deadline:
            return finish("setup_failed", f"agent set-up exceeded {settings.setup_timeout:.0f} s")
        page.deadline = None
        record["agent"]["version"] = (record.get("setup") or {}).get("agent_version")
        timings["setup_sec"] = round(time.monotonic() - phase, 1)

        # 4. Agent-phase network policy.
        if use_sidecar:
            if policy["allowed_hosts"]:
                applied = page.exec(
                    "network-policy allow " + " ".join(policy["allowed_hosts"]),
                    container=page.sidecar,
                    shell=("sh", "-c"),
                    label="network policy",
                    log_name="network.log",
                )
            else:
                applied = page.exec("network-policy deny-all", container=page.sidecar, shell=("sh", "-c"), label="network policy", log_name="network.log")
            if applied.returncode != 0:
                return finish("setup_failed", "could not apply the agent-phase network policy")

        # 5. The agent, under the task's time limit.
        phase = time.monotonic()
        timeout = settings.agent_timeout(task)
        page.deadline = None if timeout is None else time.monotonic() + timeout
        exit_code, timed_out, tail = 0, False, ""
        for command in profile.agent_commands(instruction, web_tools_disabled=policy["restricted"]):
            result = page.exec(command.command, env=command.env, secret_env=command.secret_env, label=command.label, log_name="agent.log")
            exit_code, timed_out, tail = result.returncode, result.timed_out, result.output
            if timed_out or exit_code != 0:
                break
        page.deadline = None
        timings["agent_sec"] = round(time.monotonic() - phase, 1)
        record["agent_exit_code"] = None if timed_out else exit_code
        record["timed_out"] = timed_out

        # 6. Hand over the output. Harbor scores whatever is at the output path after a
        #    time-out or a failed agent command too, so the file is collected in all cases.
        phase = time.monotonic()
        if use_sidecar:
            page.exec("network-policy allow-all", container=page.sidecar, shell=("sh", "-c"), label="network policy", log_name="network.log")
        record["output"] = collect_output(page)
        record["agent_report"] = profile.after_run(page, attempt_dir)
        record["usage"] = record["agent_report"].get("usage")
        page.download("/logs/agent", attempt_dir / "logs-agent")
        timings["collect_sec"] = round(time.monotonic() - phase, 1)

        if timed_out:
            return finish("agent_timeout")
        if exit_code != 0:
            record["failure_class"] = profile.classify_failure(tail) or "nonzero_exit"
            return finish("agent_failed")
        return finish("completed")
    except KeyboardInterrupt:
        return finish("interrupted", "the run was interrupted")
    except Exception as exc:  # noqa: BLE001 - one page must not take the whole run down
        return finish("runner_error", settings.scrubber.clean(f"{type(exc).__name__}: {exc}"))
    finally:
        if not settings.keep_containers:
            docker("rm", "-f", page.main, page.sidecar)
            docker("network", "rm", page.network)
            with _active_lock:
                _active_containers.difference_update({page.main, page.sidecar})
                _active_networks.discard(page.network)
        if not settings.keep_images:
            docker("rmi", page.image)


def latest_record(run_dir: Path, task_id: str) -> dict | None:
    path = run_dir / "pages" / task_id / "record.json"
    return read_json(path) if path.is_file() else None


def summarize(settings: Settings, tasks: list[dict], wall_sec: float | None = None) -> dict:
    statuses: Counter = Counter()
    pages: dict[str, list[str]] = {name: [] for name in ("agent_failed", "agent_timeout", "setup_failed", "runner_error", "interrupted", "not_run")}
    anomalies, versions, failure_classes = [], Counter(), Counter()
    totals = {"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0, "total_cost_usd": 0.0}
    pages_with_usage = 0
    for task in tasks:
        record = latest_record(settings.run_dir, task["task_id"])
        status = record["status"] if record else "not_run"
        statuses[status] += 1
        if status in pages:
            pages[status].append(task["task_id"])
        if not record:
            continue
        if record.get("failure_class"):
            failure_classes[record["failure_class"]] += 1
        version = (record.get("agent") or {}).get("version")
        if version:
            versions[version] += 1
        output = record.get("output") or {}
        if output and output.get("status") == "unreadable":
            anomalies.append({"task_id": task["task_id"], "kind": output.get("kind"), "utf8": output.get("utf8")})
        usage = record.get("usage")
        if usage:
            pages_with_usage += 1
            for key in totals:
                totals[key] += usage.get(key) or 0
    summary = {
        "candidate": settings.candidate,
        "updated": utc_now(),
        "n_tasks": len(tasks),
        "statuses": dict(statuses),
        "scoreable": sum(statuses[name] for name in SCOREABLE),
        "failure_classes": dict(failure_classes),
        "pages": pages,
        "output_anomalies": anomalies,
        "agent_versions": dict(versions),
        "usage_totals": {**totals, "pages_with_usage": pages_with_usage} if pages_with_usage else None,
    }
    if wall_sec is not None:
        summary["last_invocation_wall_sec"] = round(wall_sec, 1)
    write_json(settings.run_dir / "summary.json", summary)
    return summary


def print_summary(summary: dict) -> None:
    print(f"\nRun '{summary['candidate']}': {summary['n_tasks']} pages")
    for status, count in sorted(summary["statuses"].items()):
        print(f"  {status:14s} {count}")
    if summary["agent_versions"]:
        print(f"  agent version(s): {summary['agent_versions']}")
    if summary["usage_totals"]:
        totals = summary["usage_totals"]
        print(
            f"  usage reported by the agent on {totals['pages_with_usage']} page(s): input {totals['input_tokens']}, output {totals['output_tokens']}, "
            f"cache write {totals['cache_creation_input_tokens']}, cache read {totals['cache_read_input_tokens']} tokens; cost ${totals['total_cost_usd']:.4f}"
        )
    labels = {
        "agent_failed": "FAILED pages (the agent command exited with an error; their output, if any, is NOT a normal result)",
        "agent_timeout": "Timed-out pages (the output present at the time limit was kept, as Harbor does)",
        "setup_failed": "Pages whose set-up failed (nothing was written for them)",
        "runner_error": "Pages with a runner error (nothing was written for them)",
        "interrupted": "Interrupted pages (nothing was written for them)",
        "not_run": "Pages not run yet",
    }
    for key, label in labels.items():
        if summary["pages"][key]:
            print(f"\n{label}: {len(summary['pages'][key])}")
            for task_id in summary["pages"][key]:
                print(f"  {task_id}")
    if summary["failure_classes"]:
        print(f"\nfailure classes: {summary['failure_classes']}")
    if summary["output_anomalies"]:
        print("\nUNREADABLE outputs (not a regular file or not UTF-8), scored as an empty document on both sides:")
        for item in summary["output_anomalies"]:
            print(f"  {item['task_id']}: kind={item['kind']} utf8={item['utf8']}")


def show_plan(settings: Settings, task: Mapping) -> None:
    """Print the agent phase for one page without running anything."""
    profile, policy = settings.profile, settings.phase_policy(task)
    instruction = Path(task["instruction_path"]).read_text(encoding="utf-8")
    print(f"page: {task['task_id']} ({task['source_pdf']})")
    print(
        f"image: built from the task's environment/ directory; limits: {task.get('cpus')} CPUs, {task.get('memory_mb')} MB, agent time limit {settings.agent_timeout(task)} s"
    )
    print(f"agent: {profile.describe()}")
    if policy["restricted"]:
        action = "allow " + " ".join(policy["allowed_hosts"]) if policy["allowed_hosts"] else "deny-all"
        print(f"agent-phase network: {policy['mode']} -> network-policy {action}; web tools disabled")
    else:
        print("agent-phase network: public (no restriction)")
    print(f"instruction: {len(instruction)} characters, passed unchanged")
    for command in profile.agent_commands(instruction, web_tools_disabled=policy["restricted"]):
        print(f"\n[{command.label}] docker exec <env by name> <task container> bash -c:")
        print(f"  {command.command}")
        for name, value in command.env.items():
            shown = f"<instruction, {len(value)} characters>" if value == instruction else value
            print(f"    {name}={shown}")
        for name in command.secret_env:
            print(f"    {name}=<from the environment, never logged>")


def parse_options(pairs: list[str]) -> dict[str, str]:
    options = {}
    for pair in pairs:
        name, separator, value = pair.partition("=")
        if not separator or not name:
            die(f"--agent-option expects name=value, got {pair!r}")
        options[name] = value
    return options


def main() -> None:
    profiles = available_profiles()
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True, help="Work directory written by prepare.py")
    parser.add_argument("--candidate", required=True, help="Name of this run; also the candidate folder the original harness scores")
    parser.add_argument("--agent", required=True, choices=sorted(profiles), help="Agent profile")
    parser.add_argument("--model", default=None, help="Model as given to Harbor's -m, e.g. anthropic/<model id>")
    parser.add_argument("--agent-version", default=None, help="Agent version to install (pin it for parity runs)")
    parser.add_argument("--agent-option", action="append", default=[], metavar="NAME=VALUE", help="Profile-specific option; repeatable")
    parser.add_argument("--concurrency", type=int, default=2, help="Pages run at the same time; each uses two containers (default: 2)")
    parser.add_argument("--task-ids", nargs="+", default=None, help="Only these task IDs")
    parser.add_argument("--limit", type=int, default=None, help="Only the first N selected tasks")
    parser.add_argument(
        "--retry",
        action="append",
        default=[],
        choices=["failed", "timeout", "all"],
        help="Also re-run pages whose agent failed, timed out, or all pages. Without this, only pages that have no final record are run",
    )
    parser.add_argument("--agent-timeout-sec", type=float, default=None, help="Override the agent time limit from task.toml")
    parser.add_argument("--timeout-multiplier", type=float, default=1.0, help="Multiplier for the agent time limit (Harbor's --timeout-multiplier)")
    parser.add_argument("--setup-timeout-sec", type=float, default=360.0, help="Time limit for installing the agent (Harbor's default: 360)")
    parser.add_argument(
        "--network", choices=["task", "public"], default="task", help="'task' applies the task's agent-phase network policy; 'public' disables it"
    )
    parser.add_argument(
        "--allow-host",
        action="append",
        metavar="HOST",
        help="Host to allow in the agent phase instead of the agent's own model host (Harbor's --allow-agent-host)",
    )
    parser.add_argument(
        "--sidecar-network",
        choices=["project", "bridge"],
        default="project",
        help="Network of the egress sidecar: 'project' is a network of its own per page, as Harbor's default; 'bridge' is Docker's default bridge (see README, 'Name resolution')",
    )
    parser.add_argument("--keep-containers", action="store_true", help="Do not remove containers and networks (debugging)")
    parser.add_argument("--keep-images", action="store_true", help="Do not remove the per-task images")
    parser.add_argument("--allow-config-change", action="store_true", help="Continue a run although its recorded configuration differs")
    parser.add_argument("--summary-only", action="store_true", help="Only print the state of the run")
    parser.add_argument(
        "--show-plan", action="store_true", help="Print what would be run for the first selected page (commands, variable names, network policy) and exit"
    )
    args = parser.parse_args()

    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", args.candidate) or args.candidate == "pdfs":
        die("--candidate must consist of letters, digits, '.', '_' and '-', and must not be 'pdfs'")
    work_dir = args.work_dir.resolve()
    manifest = load_manifest(work_dir)
    tasks = manifest["tasks"]
    if args.task_ids is not None:
        wanted = set(args.task_ids)
        unknown = wanted - {task["task_id"] for task in tasks}
        if unknown:
            die(f"unknown task IDs: {', '.join(sorted(unknown))}")
        tasks = [task for task in tasks if task["task_id"] in wanted]
    if args.limit is not None:
        tasks = tasks[: max(args.limit, 0)]

    try:
        profile = profiles[args.agent](model=args.model, version=args.agent_version, options=parse_options(args.agent_option), host_env=os.environ)
        warnings = profile.check_configuration()
    except ValueError as exc:
        die(str(exc))
    needs_sidecar = args.network == "task" and any(task.get("agent_network_mode", "public") != "public" for task in tasks)
    settings = Settings(args, profile, work_dir, manifest, None)
    if args.summary_only:
        print_summary(summarize(settings, tasks))
        return
    if args.show_plan:
        show_plan(settings, tasks[0])
        return
    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)

    # One configuration per run: a resumed run must not silently change agent or limits.
    configuration = {
        "candidate": args.candidate,
        "agent": profile.describe(),
        "agent_timeout_sec_override": args.agent_timeout_sec,
        "timeout_multiplier": args.timeout_multiplier,
        "network": args.network,
        "allow_host": args.allow_host or [],
        "sidecar_network": args.sidecar_network,
        "bench_data_sha256": manifest["bench_data_sha256"],
    }
    run_file = settings.run_dir / "run.json"
    if run_file.is_file():
        previous = read_json(run_file)
        if previous.get("configuration") != configuration and not args.allow_config_change:
            die(f"{run_file} was created with a different configuration; use another --candidate or --allow-config-change")
    else:
        write_json(run_file, {"created": utc_now(), "configuration": configuration})

    retry = set(args.retry)
    pending = []
    for task in tasks:
        record = latest_record(settings.run_dir, task["task_id"])
        if record is None or record["status"] in UNFINISHED or "all" in retry or record["status"] == "agent_failed" and "failed" in retry or record["status"] == "agent_timeout" and "timeout" in retry:
            pending.append(task)
    print(f"{len(tasks)} pages selected, {len(tasks) - len(pending)} already finished, {len(pending)} to run")
    if not pending:
        print_summary(summarize(settings, tasks))
        return

    if needs_sidecar:
        settings.sidecar_image = build_sidecar_image()
    atexit.register(_remove_active)
    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    def attempt_number(task: Mapping) -> int:
        page_dir = settings.run_dir / "pages" / task["task_id"]
        return 1 + len(list(page_dir.glob("attempt-*"))) if page_dir.is_dir() else 1

    started = time.monotonic()
    done = 0
    pool = ThreadPoolExecutor(max_workers=max(1, args.concurrency))
    try:
        futures = {pool.submit(run_page, task, attempt_number(task), settings): task for task in pending}
        for future in as_completed(futures):
            task = futures[future]
            done += 1
            record = future.result()
            detail = f"exit={record['agent_exit_code']} output={(record.get('output') or {}).get('status')}"
            if record.get("error"):
                detail += f", {record['error'][:120]}"
            print(f"[{done}/{len(pending)}] {task['task_id']}: {record['status']} ({detail}, {record['timings'].get('total_sec')} s)", flush=True)
        pool.shutdown(wait=True)
    except KeyboardInterrupt:
        _stop.set()
        _remove_active()
        pool.shutdown(wait=True, cancel_futures=True)
        print("\ninterrupted; containers of unfinished pages were removed. Run the same command again to continue.", file=sys.stderr)
        print_summary(summarize(settings, tasks, time.monotonic() - started))
        raise SystemExit(130) from None

    summary = summarize(settings, tasks, time.monotonic() - started)
    print_summary(summary)
    unfinished = sum(len(summary["pages"][name]) for name in ("setup_failed", "runner_error", "interrupted", "not_run"))
    if unfinished or summary["pages"]["agent_failed"]:
        raise SystemExit(3)


if __name__ == "__main__":
    main()
