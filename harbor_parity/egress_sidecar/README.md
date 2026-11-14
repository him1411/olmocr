# Egress-control sidecar

These files are unmodified copies from Harbor 0.25.0 (Apache-2.0, see `LICENSE-harbor`),
directory `harbor/environments/docker/harbor-docker-egress-control-sidecar/` of the
`harbor` package on PyPI. They are copied so that the original side of the parity
experiment restricts the agent's network with the same mechanism as Harbor's Docker
environment, without needing Harbor at run time.

| File | SHA-256 |
|---|---|
| `Dockerfile` | `a2385dd6b3eee6e04c49b467df84ed2a273fd402a9cdd404a64fb535e9b26ff7` |
| `entrypoint.sh` | `2e225ed745eb5976f93afd52d91c844b954b5f6f45373fb70c4c509e36d1e069` |
| `gost.yaml` | `78c18e58efbc7c8e226cb311e2a4cf3863d5a2f3e54b3bf15a0ea4b885345290` |
| `allowlist.txt` (empty) | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |
| `bin/network-policy` | `ff1cacfb95e17cda3668f389176ae54e5e4139cff12ee54b4d745722ad0ff0b2` |

How it works: the sidecar runs the GOST proxy as a transparent TCP redirector and owns
an nftables table in its network namespace. The task container joins that namespace.
`network-policy allow <hosts>` redirects every outgoing TCP connection to the proxy,
which lets a connection through only if its TLS server name, HTTP host or destination
address is on the allow-list; all other protocols are rejected, apart from ICMP and DNS
queries to the resolvers listed in `/etc/resolv.conf`. `network-policy allow-all`
removes the table again.

`../run_agent.py` starts the sidecar with the same options Harbor uses (`--init`,
capabilities `NET_ADMIN` and `NET_RAW`, initial mode `public`) and calls
`network-policy` at the same points of a run.
