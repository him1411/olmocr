"""Interface between ``run_agent.py`` and an agent profile."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol


@dataclass
class ExecResult:
    returncode: int
    output: str  # standard output and standard error, secrets already masked
    timed_out: bool = False
    duration_sec: float = 0.0


class Container(Protocol):
    """What a profile may do with the task container (implemented by run_agent.py).

    ``command`` is run as ``bash -c <command>``, as Harbor does. ``user`` is ``None``
    for the container's default user or ``"root"``. ``env`` is passed to the command;
    names listed in ``secret_env`` are taken from the runner's own environment and
    their values are never written to a log or a command line.
    """

    def exec(
        self,
        command: str,
        *,
        user: str | None = None,
        env: Mapping[str, str] | None = None,
        secret_env: tuple[str, ...] = (),
        label: str = "",
    ) -> ExecResult: ...

    def upload(self, host_path: Path, container_path: str) -> None: ...

    def download(self, container_path: str, host_path: Path) -> bool: ...


class StepFailed(RuntimeError):
    """A set-up command exited with a non-zero status."""


@dataclass
class AgentCommand:
    """One command of the agent phase. All of them share the agent's time limit."""

    command: str
    env: dict[str, str] = field(default_factory=dict)
    secret_env: tuple[str, ...] = ()
    label: str = "agent"


class AgentProfile:
    """Base class. Sub-classes describe one agent (or one stub)."""

    name = "base"
    description = ""
    # False for stubs that need neither a model nor credentials.
    uses_model = True

    def __init__(self, *, model: str | None, version: str | None, options: Mapping[str, str], host_env: Mapping[str, str]):
        self.model = model
        self.version = version
        self.options = dict(options)
        self.host_env = host_env

    # -- configuration ---------------------------------------------------------
    def check_configuration(self) -> list[str]:
        """Raise ``ValueError`` for an unusable configuration; return warnings."""
        return []

    def secret_values(self) -> list[str]:
        """Values that must never appear in a log (API keys, tokens)."""
        return []

    def model_hosts(self) -> list[str]:
        """Hosts the agent must reach for inference; allow-listed in restricted phases."""
        return []

    def describe(self) -> dict:
        """Non-secret description of the profile, stored with the run."""
        return {"profile": self.name, "model": self.model, "requested_version": self.version, "options": self.options}

    # -- phases ----------------------------------------------------------------
    def setup(self, container: Container, task: Mapping) -> dict:
        """Install the agent (network policy: the task's environment baseline). Returns facts for the record."""
        return {}

    def agent_commands(self, instruction: str, *, web_tools_disabled: bool) -> list[AgentCommand]:
        raise NotImplementedError

    def after_run(self, container: Container, attempt_dir: Path) -> dict:
        """Collect logs from the container and report usage. Returns facts for the record."""
        return {}

    def classify_failure(self, output: str) -> str | None:
        """Name the kind of failure seen in the agent's output, or ``None``."""
        return None
