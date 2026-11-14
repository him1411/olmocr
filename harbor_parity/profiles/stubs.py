"""Stub agents: no model, no credentials. They exercise the whole runner.

``stub-oracle``     uploads the Harbor task's ``solution/`` directory and runs its
                    ``solve.sh``, the way Harbor's ``oracle`` agent does
``stub-nop``        does nothing (Harbor's ``nop`` agent): no output file
``stub-empty``      writes an empty ``/workspace/output.md``
``stub-pdftotext``  writes ``pdftotext`` output of the page
``stub-hang``       never finishes (to test the time limit)
``stub-partial-hang``  writes some output, then never finishes
``stub-fail``       writes some output, then exits with status 3
``stub-shell``      runs ``--agent-option command='...'``
"""

from __future__ import annotations

from collections.abc import Mapping

from .base import AgentCommand, AgentProfile, Container


class _Stub(AgentProfile):
    uses_model = False
    command = ":"

    def agent_commands(self, instruction: str, *, web_tools_disabled: bool) -> list[AgentCommand]:
        return [AgentCommand(self.command, label=self.name)]


class Oracle(_Stub):
    name = "stub-oracle"
    description = "the Harbor task's reference solution (solution/solve.sh)"

    def setup(self, container: Container, task: Mapping) -> dict:
        if not task.get("solution_dir"):
            raise ValueError(f"{task['task_id']}: the Harbor task has no solution/oracle.md")
        container.upload(task["solution_dir"], "/solution")
        return {}

    def agent_commands(self, instruction: str, *, web_tools_disabled: bool) -> list[AgentCommand]:
        return [
            AgentCommand("chmod +x /solution/solve.sh", label="chmod solve.sh"),
            AgentCommand("(/solution/solve.sh) > /logs/agent/oracle.txt 2>&1", label="solve.sh"),
        ]


class Nop(_Stub):
    name = "stub-nop"
    description = "does nothing; no output file is written"


class Empty(_Stub):
    name = "stub-empty"
    description = "writes an empty output file"
    command = ": > /workspace/output.md"


class PdfToText(_Stub):
    name = "stub-pdftotext"
    description = "writes the pdftotext output of the page"
    command = "pdftotext /workspace/document.pdf /workspace/output.md 2>/dev/null || : > /workspace/output.md"


class Hang(_Stub):
    name = "stub-hang"
    description = "never finishes"
    command = "sleep 1000000"


class PartialHang(_Stub):
    name = "stub-partial-hang"
    description = "writes some output, then never finishes"
    command = "printf 'partial output\\n' > /workspace/output.md; sleep 1000000"


class Fail(_Stub):
    name = "stub-fail"
    description = "writes some output, then exits with status 3"
    command = "printf 'output before the crash\\n' > /workspace/output.md; echo 'simulated crash' >&2; exit 3"


class Shell(_Stub):
    name = "stub-shell"
    description = "runs the shell command given with --agent-option command=..."

    def check_configuration(self) -> list[str]:
        if not self.options.get("command"):
            raise ValueError("stub-shell needs --agent-option command='...'")
        return []

    def agent_commands(self, instruction: str, *, web_tools_disabled: bool) -> list[AgentCommand]:
        return [AgentCommand(self.options["command"], label=self.name)]


PROFILES = {profile.name: profile for profile in (Oracle, Nop, Empty, PdfToText, Hang, PartialHang, Fail, Shell)}
