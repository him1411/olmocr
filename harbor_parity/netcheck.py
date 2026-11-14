"""Check the agent-phase network policy on this machine before spending model calls.

Starts one task container behind the egress-control sidecar, exactly as
``run_agent.py`` does, and probes a list of URLs from inside the task container twice:
with the network open and with the allow-list applied. Under the allow-list the
allowed URLs must still be reachable and the others must not be.

A probe never calls a model. For an ``https://`` URL it resolves the host name, opens
a TCP connection and completes a TLS handshake, and sends nothing. For an ``http://``
URL it sends ``HEAD /``.

    python3 harbor_parity/netcheck.py --work-dir <work dir> \\
        --allowed-url https://api.anthropic.com \\
        --blocked-url https://example.com --blocked-url https://pypi.org
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlsplit

sys.path.insert(0, str(Path(__file__).resolve().parent))

from common import DOCKER_PREFIX, die, docker, docker_ok, load_manifest
from run_agent import SIDECAR_READY_FILE, build_sidecar_image

PROBE = r"""
import json, socket, ssl, sys
from urllib.parse import urlsplit
for url in sys.argv[1:]:
    parts = urlsplit(url)
    host, port = parts.hostname, parts.port or (443 if parts.scheme == "https" else 80)
    result = {"url": url, "dns": None, "reachable": False, "detail": ""}
    try:
        address = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)[0][4][0]
        result["dns"] = True
    except Exception as exc:
        result.update(dns=False, detail=f"name resolution failed: {exc}")
        print(json.dumps(result)); continue
    try:
        with socket.create_connection((address, port), timeout=8) as sock:
            if parts.scheme == "https":
                with ssl.create_default_context().wrap_socket(sock, server_hostname=host) as tls:
                    result.update(reachable=True, detail=f"TLS handshake completed ({tls.version()})")
            else:
                sock.sendall(f"HEAD / HTTP/1.0\r\nHost: {host}\r\n\r\n".encode())
                reply = sock.recv(64)
                ok = reply.startswith(b"HTTP/")
                result.update(reachable=ok, detail="HTTP reply received" if ok else "connection closed without a reply")
    except Exception as exc:
        result["detail"] = f"{type(exc).__name__}: {str(exc)[:80]}"
    print(json.dumps(result))
"""


def probe(container: str, urls: list[str]) -> list[dict]:
    result = docker("exec", container, "python3", "-c", PROBE, *urls, timeout=120)
    return [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--allowed-url", action="append", required=True, help="Endpoint the agent must reach; its host is put on the allow-list. Repeatable")
    parser.add_argument("--blocked-url", action="append", default=None, help="URL that must be unreachable (default: https://example.com and https://pypi.org)")
    parser.add_argument("--sidecar-network", choices=["project", "bridge"], default="project", help="Same meaning as for run_agent.py")
    args = parser.parse_args()

    blocked = args.blocked_url or ["https://example.com", "https://pypi.org"]
    hosts = []
    for url in args.allowed_url + blocked:
        parts = urlsplit(url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            die(f"not an http(s) URL: {url}")
    for url in args.allowed_url:
        hosts.append(urlsplit(url).hostname)
    task = load_manifest(args.work_dir.resolve())["tasks"][0]

    stem = f"{DOCKER_PREFIX}-netcheck-" + hashlib.sha256(str(time.time()).encode()).hexdigest()[:8]
    main_name, sidecar, network, image = f"{stem}-main", f"{stem}-egress", f"{stem}-net", f"{DOCKER_PREFIX}-task:netcheck"
    sidecar_image = build_sidecar_image()
    try:
        docker_ok("build", "-q", "-t", image, task["environment_dir"], timeout=1800)
        docker_ok("network", "create", network)
        docker_ok(
            "run", "-d", "--name", sidecar, "--network", "bridge" if args.sidecar_network == "bridge" else network, "--init", "--cap-add", "NET_ADMIN", "--cap-add", "NET_RAW",
            "-e", "EGRESS_CONTROL_INITIAL_NETWORK_MODE=public", "--entrypoint", "/opt/egress-sidecar/entrypoint.sh", sidecar_image,
        )  # fmt: skip
        ready_by = time.monotonic() + 60
        while docker("exec", sidecar, "test", "-f", SIDECAR_READY_FILE).returncode != 0:
            if time.monotonic() > ready_by:
                die("the egress sidecar did not become ready")
            time.sleep(0.5)
        docker_ok("run", "-d", "--name", main_name, "--network", f"container:{sidecar}", image, "sh", "-c", "sleep infinity")

        urls = args.allowed_url + blocked
        open_state = probe(main_name, urls)
        docker_ok("exec", sidecar, "network-policy", "allow", *dict.fromkeys(hosts))
        restricted = probe(main_name, urls)
    finally:
        docker("rm", "-f", main_name, sidecar)
        docker("network", "rm", network)
        docker("rmi", image)

    def show(title: str, results: list[dict]) -> None:
        print(title)
        for item in results:
            role = "allowed" if item["url"] in args.allowed_url else "blocked"
            dns = "resolved" if item["dns"] else "NOT resolved"
            print(f"  [{role}] {item['url']}: name {dns}; {'REACHABLE' if item['reachable'] else 'unreachable'} ({item['detail']})")

    show("Network open (while the agent is installed):", open_state)
    show(f"Agent-phase policy: allow-list {sorted(set(hosts))}:", restricted)
    by_url = {item["url"]: item for item in restricted}
    allowed_ok = all(by_url.get(url, {}).get("reachable") for url in args.allowed_url)
    blocked_ok = not any(by_url.get(url, {}).get("reachable") for url in blocked)
    if allowed_ok and blocked_ok:
        print("RESULT: PASS - only the allowed endpoint is reachable in the agent phase")
        return
    print("RESULT: FAIL")
    if not allowed_ok and any(by_url.get(url, {}).get("dns") is False for url in args.allowed_url):
        print(
            "The allowed host name could not be resolved under the policy. Docker's built-in resolver forwards\n"
            "queries to the daemon's upstream DNS server from inside the container's network namespace, where the\n"
            "policy rejects them. Harbor's Docker environment behaves the same way on this machine. See README,\n"
            "'Name resolution', and --sidecar-network bridge."
        )
    raise SystemExit(1)


if __name__ == "__main__":
    main()
