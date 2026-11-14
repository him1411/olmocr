"""Agent profiles: how an agent is installed in the task container and invoked.

One module per agent. A module exposes ``PROFILES``, a dict that maps a profile name
(the value of ``run_agent.py --agent``) to a subclass of ``base.AgentProfile``. To add
an agent, add a module here; nothing else in ``harbor_parity/`` needs to change.
"""

from __future__ import annotations

import importlib
import pkgutil
from pathlib import Path

from .base import AgentProfile


def available_profiles() -> dict[str, type[AgentProfile]]:
    found: dict[str, type[AgentProfile]] = {}
    for module_info in pkgutil.iter_modules([str(Path(__file__).parent)]):
        if module_info.name == "base":
            continue
        module = importlib.import_module(f"{__name__}.{module_info.name}")
        for name, profile in getattr(module, "PROFILES", {}).items():
            if name in found:
                raise RuntimeError(f"agent profile {name!r} is defined twice")
            found[name] = profile
    return found
