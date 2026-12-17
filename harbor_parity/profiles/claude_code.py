"""Claude Code, installed and invoked the way Harbor 0.25.0's ``claude-code`` agent does it.

Every command string, environment variable and flag below was taken from Harbor 0.25.0
(``harbor/agents/installed/claude_code.py``: ``install``, ``run``, ``_resolve_auth_env``;
``harbor/agents/installed/base.py``: ``setup``, ``ensure_system_dependencies``,
``_exec``, ``ERROR_PATTERNS``) and compared with the commands a Harbor trial actually
executed (see ``harbor_parity/README.md``, "How the agent invocation was checked").

Supported authentication, as in Harbor for the direct Anthropic API or an
Anthropic-compatible endpoint:

* ``ANTHROPIC_API_KEY``   (sent as ``x-api-key``), or
* ``ANTHROPIC_AUTH_TOKEN`` (bearer token) when no API key is set;
* ``ANTHROPIC_BASE_URL``  optional custom endpoint. Harbor then also pins the model
  tier aliases to the chosen model, and so does this profile.

Amazon Bedrock, as in Harbor when ``AWS_BEARER_TOKEN_BEDROCK`` or
``CLAUDE_CODE_USE_BEDROCK=1`` is set where it is launched: the model is a Bedrock model
or inference-profile ID without a provider prefix (for example
``us.anthropic.claude-haiku-5-5``), ``AWS_REGION`` selects the region (Harbor's
default: ``us-east-1``), and the credentials are a Bedrock API key
(``AWS_BEARER_TOKEN_BEDROCK``) or temporary keys (``AWS_ACCESS_KEY_ID``,
``AWS_SECRET_ACCESS_KEY``, ``AWS_SESSION_TOKEN``). The agent-phase allow-list holds
``bedrock-runtime.<region>.amazonaws.com``.

Harbor additionally supports OAuth subscriptions and gateway providers selected
through the model prefix. This profile refuses those configurations instead of
guessing, because both sides of a parity run must use the same one.

Options (``run_agent.py --agent-option name=value``), mirroring Harbor's agent kwargs:
``max_turns``, ``reasoning_effort``, ``max_budget_usd``, ``append_system_prompt``,
``allowed_tools``, ``disallowed_tools``, ``max_thinking_tokens``,
``allow_missing_credentials=1`` (only for testing the failure path).
"""

from __future__ import annotations

import json
import re
import shlex
import uuid
from collections.abc import Mapping
from pathlib import Path
from urllib.parse import urlsplit

from .base import AgentCommand, AgentProfile, Container, StepFailed

LOGS_DIR = "/logs/agent"
PATH_EXPORT = 'export PATH="$HOME/.local/bin:$PATH"'
SYSTEM_DEPENDENCIES = (("curl", "curl"), ("bash", "bash"), ("node", "nodejs"), ("npm", "npm"), ("pgrep", "procps"))
PACKAGE_NAMES = {"dnf": {"procps": "procps-ng"}, "yum": {"procps": "procps-ng"}}
MODEL_ALIAS_VARIABLES = (
    "ANTHROPIC_DEFAULT_SONNET_MODEL",
    "ANTHROPIC_DEFAULT_OPUS_MODEL",
    "ANTHROPIC_DEFAULT_HAIKU_MODEL",
    "ANTHROPIC_DEFAULT_FABLE_MODEL",
    "CLAUDE_CODE_SUBAGENT_MODEL",
)
# Variables that make Harbor configure Claude Code for something other than the
# Anthropic API. If they are set where Harbor is launched, the two sides differ.
UNSUPPORTED_SELECTORS = ("CLAUDE_FORCE_OAUTH",)
BEDROCK_SELECTORS = ("AWS_BEARER_TOKEN_BEDROCK", "CLAUDE_CODE_USE_BEDROCK")
# The AWS variables Harbor passes into the container in Bedrock mode (secrets marked).
BEDROCK_PASSED = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_PROFILE")
BEDROCK_SECRETS = ("AWS_BEARER_TOKEN_BEDROCK", "AWS_SECRET_ACCESS_KEY", "AWS_SESSION_TOKEN", "AWS_ACCESS_KEY_ID")

# Failure classes, in the order and with the patterns Harbor 0.25.0 uses for its
# installed agents (``ERROR_PATTERNS``); the last match in the output wins.
FAILURE_PATTERNS = (
    (r"rate.?limit|too many requests", "rate_limit"),
    (
        r"specified API usage limits|You've hit your usage limit|You have an unpaid invoice|Quota exceeded.|"
        r"You have no credits remaining|Free tier users do not have access|Upgrade to paid credits",
        "usage_limit",
    ),
    (r"API Error: 500 Internal server error|API Error: Server error mid-response|RetriableError: \[internal\] Error", "internal_server_error"),
    (r"API Error: Overloaded|ServiceUnavailableError|Selected model is at capacity\.", "overloaded"),
    (
        r"API Error: (?:Connection closed|Connection lost) mid-response|API Error: Connection to the API was lost|"
        r"API Error: stream closed before completion",
        "connection_closed",
    ),
    (r"API Error: (?:Response stalled mid-stream|Stream idle timeout)", "response_stalled"),
    (r"response exceeded .+ output token maximum", "output_tokens_exceeded"),
    (r"input token count exceeds the maximum number of tokens|prompt is too long: \d+ tokens > \d+ maximum", "context_window_exceeded"),
    (r"Not logged in|\binvalid_api_key\b|Invalid API key\b|API key is invalid\b|unexpected status 401 Unauthorized\b", "authentication"),
    (r"Cannot use this model", "model_not_found"),
    (
        r"safety measures that flagged|This request was blocked by our safety systems\.|Output blocked by content filtering policy|"
        r"violate our Usage Policy|model_refusal_no_fallback",
        "safety_refusal",
    ),
    (r"API Error", "api_error"),
    (
        r"SSL_ERROR_SYSCALL|SSL_connect|Could not resolve host|Connection refused|Connection timed out|Request timed out|"
        r"No route to host|curl: \(\d+\)",
        "network",
    ),
)


def _terminal_events(output: str) -> str:
    """Keep what Harbor inspects in a stream-json log: the final ``result`` and ``error``
    events plus non-JSON lines. Assistant and tool events can quote error phrases."""
    kept = []
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        try:
            event = json.loads(stripped)
        except ValueError:
            kept.append(line)
            continue
        if not isinstance(event, dict):
            continue
        if event.get("type") == "error" or (
            event.get("type") == "result" and (event.get("is_error") is True or str(event.get("subtype", "")).startswith("error"))
        ):
            kept.append(line)
    return "\n".join(kept)


class ClaudeCode(AgentProfile):
    name = "claude-code"
    description = "Claude Code CLI, installed and run as Harbor 0.25.0 does"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._model_name = self._resolve_model()

    # -- configuration ---------------------------------------------------------
    def _resolve_model(self) -> str | None:
        if not self.model:
            return self.host_env.get("ANTHROPIC_MODEL") or None
        provider, separator, name = self.model.partition("/")
        if not separator:
            return self.model
        if provider != "anthropic":
            raise ValueError(f"model provider {provider!r} is not supported by this profile; use anthropic/<model>")
        return name

    def _base_url(self) -> str | None:
        return (self.host_env.get("ANTHROPIC_BASE_URL") or "").strip() or None

    def _bedrock(self) -> bool:
        """Bedrock mode, decided the way Harbor 0.27.0 decides it."""
        if (self.host_env.get("AWS_BEARER_TOKEN_BEDROCK") or "").strip():
            return True
        return (self.host_env.get("CLAUDE_CODE_USE_BEDROCK") or "").strip().lower() in {"1", "true", "yes", "on"}

    def _aws_region(self) -> str:
        return (self.host_env.get("AWS_REGION") or "").strip() or "us-east-1"

    def check_configuration(self) -> list[str]:
        selectors = [name for name in UNSUPPORTED_SELECTORS if (self.host_env.get(name) or "").strip()]
        if selectors:
            raise ValueError(
                f"{', '.join(selectors)} set in the environment: Harbor would configure Claude Code for Bedrock or OAuth. "
                "Unset them for both sides of the experiment."
            )
        if self._bedrock():
            if self._base_url():
                raise ValueError("ANTHROPIC_BASE_URL cannot be combined with Bedrock mode")
            has_credentials = bool(self.host_env.get("AWS_BEARER_TOKEN_BEDROCK") or self.host_env.get("AWS_ACCESS_KEY_ID"))
            if not has_credentials and self.options.get("allow_missing_credentials") != "1":
                raise ValueError("Bedrock mode needs AWS_BEARER_TOKEN_BEDROCK or temporary AWS keys in the environment")
        else:
            has_credentials = bool(self.host_env.get("ANTHROPIC_API_KEY") or self.host_env.get("ANTHROPIC_AUTH_TOKEN"))
            if not has_credentials and self.options.get("allow_missing_credentials") != "1":
                raise ValueError("neither ANTHROPIC_API_KEY nor ANTHROPIC_AUTH_TOKEN is set in the environment")
        warnings = []
        if not self._model_name:
            warnings.append("no model given: Claude Code will use its own default model")
        if self.version is None:
            warnings.append("no agent version pinned: the newest Claude Code release will be installed")
        if not has_credentials:
            warnings.append("running without credentials: every page is expected to fail")
        return warnings

    def secret_values(self) -> list[str]:
        names = ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CLAUDE_CODE_OAUTH_TOKEN", *BEDROCK_SECRETS)
        return [self.host_env[name] for name in names if self.host_env.get(name)]

    def model_hosts(self) -> list[str]:
        """Harbor allow-lists the host of the inference endpoint: the custom base URL if
        one is set, otherwise the default Anthropic API host."""
        if self._bedrock():
            return [f"bedrock-runtime.{self._aws_region()}.amazonaws.com"]
        base_url = self._base_url() or "https://api.anthropic.com"
        url = urlsplit(base_url)
        if url.scheme not in {"http", "https"} or not url.hostname or "*" in url.hostname:
            raise ValueError("ANTHROPIC_BASE_URL must be an http(s) URL with a plain host name or address")
        return [url.hostname.lower()]

    def describe(self) -> dict:
        description = super().describe()
        description.update(
            {
                "resolved_model": self._model_name,
                "custom_base_url": self._base_url() is not None,
                "bedrock": {"region": self._aws_region()} if self._bedrock() else None,
                "credential": ("AWS_BEARER_TOKEN_BEDROCK" if self.host_env.get("AWS_BEARER_TOKEN_BEDROCK") else "AWS keys")
                if self._bedrock()
                else (
                    "ANTHROPIC_API_KEY"
                    if self.host_env.get("ANTHROPIC_API_KEY")
                    else ("ANTHROPIC_AUTH_TOKEN" if self.host_env.get("ANTHROPIC_AUTH_TOKEN") else None)
                ),
                "cli_flags_restricted_network": self._cli_flags(web_tools_disabled=True),
            }
        )
        return description

    # -- installation ----------------------------------------------------------
    @staticmethod
    def _parse_version(output: str) -> str:
        match = re.search(r"(\d+\.\d+\.\d+)", output)
        return match.group(1) if match else output.strip()

    def _installed(self, container: Container) -> bool:
        if self.version is None:
            return container.exec(f"{PATH_EXPORT}; command -v claude >/dev/null 2>&1", label="check installed").returncode == 0
        result = container.exec(f"{PATH_EXPORT}; claude --version", label="check installed version")
        return result.returncode == 0 and self._parse_version(result.output) == self.version

    def _ensure_system_dependencies(self, container: Container) -> list[str]:
        missing = [
            package
            for command, package in SYSTEM_DEPENDENCIES
            if container.exec(f"command -v {command} >/dev/null 2>&1", user="root", label=f"check {command}").returncode != 0
        ]
        if not missing:
            return []
        manager = container.exec(
            'for manager in apt-get dnf yum apk; do if command -v "$manager" >/dev/null 2>&1; then printf "%s" "$manager"; break; fi; done',
            user="root",
            label="find package manager",
        ).output.strip()
        packages = shlex.join(PACKAGE_NAMES.get(manager, {}).get(package, package) for package in missing)
        if manager == "apt-get":
            command, env = f"apt-get update && apt-get install -y {packages}", {"DEBIAN_FRONTEND": "noninteractive"}
        elif manager in ("dnf", "yum"):
            command, env = f"{manager} install -y {packages}", {}
        elif manager == "apk":
            command, env = f"apk add --no-cache {packages}", {}
        else:
            raise StepFailed(f"no supported package manager in the image; cannot install {packages}")
        result = container.exec(f"set -o pipefail; {command}", user="root", env=env, label="install system packages")
        if result.returncode != 0:
            raise StepFailed(f"installing system packages failed (exit {result.returncode})")
        return missing

    def setup(self, container: Container, task: Mapping) -> dict:
        container.exec("[ -d /installed-agent ] || mkdir -p /installed-agent", user="root", label="create /installed-agent")
        facts: dict = {"already_installed": self._installed(container)}
        if not facts["already_installed"]:
            facts["system_packages_installed"] = self._ensure_system_dependencies(container)
            npm_version = f"@{self.version}" if self.version else ""
            script_version = f" {self.version}" if self.version else ""
            result = container.exec(
                "set -o pipefail; set -euo pipefail; "
                "if command -v apk &> /dev/null; then"
                f"  npm install -g @anthropic-ai/claude-code{npm_version};"
                " else"
                f"  curl -fsSL https://downloads.claude.ai/claude-code-releases/bootstrap.sh | bash -s --{script_version};"
                " fi && "
                "echo 'export PATH=\"$HOME/.local/bin:$PATH\"' >> ~/.bashrc && "
                f"{PATH_EXPORT} && "
                "claude --version",
                label="install claude-code",
            )
            if result.returncode != 0:
                raise StepFailed(f"installing Claude Code failed (exit {result.returncode})")
        version = container.exec(f"{PATH_EXPORT}; claude --version", label="claude --version")
        if version.returncode != 0:
            raise StepFailed("claude --version failed after installation")
        facts["agent_version"] = self._parse_version(version.output)
        if self.version and facts["agent_version"] != self.version:
            raise StepFailed(f"installed Claude Code {facts['agent_version']} but {self.version} was requested")
        return facts

    # -- run -------------------------------------------------------------------
    def _option(self, name: str, fallback_variable: str | None = None) -> str | None:
        value = self.options.get(name)
        if value is None and fallback_variable:
            value = self.host_env.get(fallback_variable)
        return value or None

    def _cli_flags(self, *, web_tools_disabled: bool) -> str:
        disallowed = self._option("disallowed_tools")
        if web_tools_disabled:
            disallowed = ",".join([*([disallowed] if disallowed else []), "WebSearch", "WebFetch"])
        flags = []
        # Same order as the flags Harbor builds from its option model.
        for flag, value in (
            ("--effort", self._option("reasoning_effort", "CLAUDE_CODE_EFFORT_LEVEL")),
            ("--max-turns", self._option("max_turns", "CLAUDE_CODE_MAX_TURNS")),
            ("--max-budget-usd", self._option("max_budget_usd")),
            ("--append-system-prompt", self._option("append_system_prompt")),
            ("--allowedTools", self._option("allowed_tools")),
            ("--disallowedTools", disallowed),
        ):
            if value is not None:
                flags.append(f"{flag} {shlex.quote(str(value))}")
        flags.append("--permission-mode=bypassPermissions")
        return " ".join(flags)

    def _environment(self) -> tuple[dict[str, str], tuple[str, ...]]:
        """(plain variables, names of variables passed through from the runner's environment)."""
        env: dict[str, str] = {}
        secret: list[str] = []
        if self._bedrock():
            # Harbor 0.27.0, ``_resolve_auth_env`` in Bedrock mode: no API key or base URL,
            # CLAUDE_CODE_USE_BEDROCK=1, the AWS variables that are set, AWS_REGION
            # (default us-east-1), the two optional Bedrock settings, and an empty
            # ANTHROPIC_AUTH_TOKEN.
            if (self.host_env.get("CLAUDE_CODE_OAUTH_TOKEN") or "").strip():
                secret.append("CLAUDE_CODE_OAUTH_TOKEN")
            env["CLAUDE_CODE_USE_BEDROCK"] = "1"
            if self.host_env.get("AWS_BEARER_TOKEN_BEDROCK"):
                secret.append("AWS_BEARER_TOKEN_BEDROCK")
            for name in BEDROCK_PASSED:
                if self.host_env.get(name):
                    if name in BEDROCK_SECRETS:
                        secret.append(name)
                    else:
                        env[name] = self.host_env[name]
            env["AWS_REGION"] = self._aws_region()
            if self.host_env.get("ANTHROPIC_SMALL_FAST_MODEL_AWS_REGION"):
                env["ANTHROPIC_SMALL_FAST_MODEL_AWS_REGION"] = self.host_env["ANTHROPIC_SMALL_FAST_MODEL_AWS_REGION"]
            if (self.host_env.get("DISABLE_PROMPT_CACHING") or "").strip() == "1":
                env["DISABLE_PROMPT_CACHING"] = "1"
            env["ANTHROPIC_AUTH_TOKEN"] = ""
            return self._common_environment(env), tuple(secret)
        has_key = bool(self.host_env.get("ANTHROPIC_API_KEY"))
        has_token = bool(self.host_env.get("ANTHROPIC_AUTH_TOKEN"))
        if has_key:
            secret.append("ANTHROPIC_API_KEY")
        if self._base_url():
            env["ANTHROPIC_BASE_URL"] = self._base_url()
        if has_token and not has_key:
            secret.append("ANTHROPIC_AUTH_TOKEN")
        else:
            # Harbor passes the unused credential variable as an empty string.
            env["ANTHROPIC_AUTH_TOKEN"] = ""
        if (self.host_env.get("CLAUDE_CODE_OAUTH_TOKEN") or "").strip():
            secret.append("CLAUDE_CODE_OAUTH_TOKEN")
        return self._common_environment(env), tuple(secret)

    def _common_environment(self, env: dict[str, str]) -> dict[str, str]:
        """The part of Harbor's ``run()`` environment that follows the credentials."""
        if self.host_env.get("CLAUDE_CODE_MAX_OUTPUT_TOKENS"):
            env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"] = self.host_env["CLAUDE_CODE_MAX_OUTPUT_TOKENS"]
        if self._model_name:
            env["ANTHROPIC_MODEL"] = self._model_name
            if "ANTHROPIC_BASE_URL" in env:
                for name in MODEL_ALIAS_VARIABLES:
                    env[name] = self.host_env.get(name) or self._model_name
        if (self.host_env.get("CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING") or "").strip() == "1":
            env["CLAUDE_CODE_DISABLE_ADAPTIVE_THINKING"] = "1"
        env["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
        env["IS_SANDBOX"] = "1"
        thinking = self._option("max_thinking_tokens", "MAX_THINKING_TOKENS")
        if thinking:
            env["MAX_THINKING_TOKENS"] = thinking
        env["CLAUDE_CONFIG_DIR"] = f"{LOGS_DIR}/sessions"
        return env

    def agent_commands(self, instruction: str, *, web_tools_disabled: bool) -> list[AgentCommand]:
        env, secret = self._environment()
        prepare = (
            "set -o pipefail; "
            "mkdir -p $CLAUDE_CONFIG_DIR/debug $CLAUDE_CONFIG_DIR/projects/-app "
            "$CLAUDE_CONFIG_DIR/shell-snapshots $CLAUDE_CONFIG_DIR/statsig "
            "$CLAUDE_CONFIG_DIR/todos $CLAUDE_CONFIG_DIR/skills && "
            "if [ -d ~/.claude/skills ]; then "
            "cp -r ~/.claude/skills/. $CLAUDE_CONFIG_DIR/skills/ 2>/dev/null || true; "
            "fi"
        )
        # The instruction travels in an environment variable and reaches the CLI on
        # standard input, exactly as Harbor passes it.
        shell_variable = f"claude_code_instruction_{uuid.uuid4().hex}"
        env_variable = shell_variable.upper()
        flags = self._cli_flags(web_tools_disabled=web_tools_disabled)
        launch = (
            "set -o pipefail; "
            f"{PATH_EXPORT}; "
            f'{shell_variable}="${env_variable}"; '
            f"unset {env_variable}; "
            f'printf "%s" "${shell_variable}" | '
            "claude --verbose --output-format=stream-json "
            f"{flags} "
            "--print 2>&1 | tee "
            f"{LOGS_DIR}/claude-code.txt"
        )
        return [
            AgentCommand(prepare, env=dict(env), secret_env=secret, label="prepare config dir"),
            AgentCommand(launch, env={**env, env_variable: instruction}, secret_env=secret, label="claude"),
        ]

    # -- after the run ---------------------------------------------------------
    def after_run(self, container: Container, attempt_dir: Path) -> dict:
        log_path = attempt_dir / "claude-code.txt"
        if not container.download(f"{LOGS_DIR}/claude-code.txt", log_path):
            return {"usage": None}
        return self.parse_log(log_path.read_text(encoding="utf-8", errors="replace"))

    @staticmethod
    def parse_log(text: str) -> dict:
        """Token usage and cost as Claude Code reports them in its final ``result`` event."""
        facts: dict = {"usage": None}
        retries = 0
        for line in text.splitlines():
            try:
                event = json.loads(line)
            except ValueError:
                continue
            if not isinstance(event, dict):
                continue
            if event.get("type") == "system" and event.get("subtype") == "init":
                facts["reported_model"] = event.get("model")
                facts["api_key_source"] = event.get("apiKeySource")
                facts["tools"] = event.get("tools")
            elif event.get("type") == "system" and event.get("subtype") == "api_retry":
                retries += 1
            elif event.get("type") == "result":
                usage = event.get("usage") or {}
                facts["usage"] = {
                    "input_tokens": usage.get("input_tokens"),
                    "output_tokens": usage.get("output_tokens"),
                    "cache_creation_input_tokens": usage.get("cache_creation_input_tokens"),
                    "cache_read_input_tokens": usage.get("cache_read_input_tokens"),
                    "total_cost_usd": event.get("total_cost_usd"),
                    "num_turns": event.get("num_turns"),
                    "duration_ms": event.get("duration_ms"),
                }
                facts["result_is_error"] = event.get("is_error")
                facts["result_subtype"] = event.get("subtype")
                facts["api_error_status"] = event.get("api_error_status")
                if event.get("is_error"):
                    facts["result_message"] = str(event.get("result"))[:300]
        facts["api_retries"] = retries
        return facts

    def classify_failure(self, output: str) -> str | None:
        evidence = _terminal_events(output)
        last: tuple[int, str] | None = None
        for pattern, label in FAILURE_PATTERNS:
            for match in re.finditer(pattern, evidence, re.IGNORECASE):
                if last is None or match.end() > last[0]:
                    last = (match.end(), label)
        return last[1] if last else None


PROFILES = {"claude-code": ClaudeCode}
