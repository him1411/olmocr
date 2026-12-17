# Harbor parity runner for olmOCR-Bench

olmOCR-Bench scores Markdown files; it has no notion of an agent. The Harbor adapter
`olmocr-bench` turns every page into an agent task. To show that both measure the same
thing, the same agent has to run on both sides. This directory is the original side:
it runs a Harbor-compatible agent on the pages, writes the files the original harness
expects, and scores them with the unmodified `olmocr/bench/benchmark.py`.

Nothing outside `harbor_parity/` is changed, apart from a pointer in the top-level
README. All scripts use only the Python standard library (Python 3.11 or newer) and
Docker.

| File | Purpose |
|---|---|
| `prepare.py` | Derives the task set and `bench_data/` from a generated Harbor dataset |
| `netcheck.py` | Checks the agent-phase network policy on this machine |
| `run_agent.py` | Runs an agent on every page, the way Harbor 0.25.0 runs it |
| `score.py` | Scores a candidate with the unmodified `benchmark.py` |
| `compare_harbor.py` | Compares a scored candidate with a Harbor job, test by test |
| `parity_report.py` | Per-run scores, mean, sample SEM, range overlap |
| `profiles/` | Agent profiles: `claude-code` and stub agents |
| `egress_sidecar/` | Harbor's egress-control sidecar, copied unchanged |
| `scoring/Dockerfile` | Image in which `benchmark.py` runs |
| `testing/stub_model_api.py` | Stand-in model endpoint for tests without a key |

## What you need

- Docker on Linux with nftables support in the kernel.
- The Harbor adapter repository with the generated parity dataset
  (`uv run olmocr-bench --split parity --output-dir ../../datasets/olmocr-bench-parity`).
- A local copy of the dataset `allenai/olmOCR-bench` at revision
  `54a96a6fb6a2bd3b297e59869491db4d3625b711` (the directory that contains `bench_data/`).
- Harbor 0.25.0 for the Harbor side.
- Credentials in the environment when a real agent runs: `ANTHROPIC_API_KEY` (or
  `ANTHROPIC_AUTH_TOKEN`), optionally `ANTHROPIC_BASE_URL`; or, for Amazon Bedrock,
  `AWS_BEARER_TOKEN_BEDROCK` (a Bedrock API key) and `AWS_REGION`, with a Bedrock model
  or inference-profile ID such as `us.anthropic.claude-haiku-5-5` as the model.

Launch both sides from the same, minimal environment. Harbor reads
`CLAUDE_CODE_USE_BEDROCK`, `AWS_BEARER_TOKEN_BEDROCK` and `CLAUDE_FORCE_OAUTH` and
silently configures Claude Code for Bedrock or OAuth; set the Bedrock variables only
when both sides are meant to use Bedrock. `run_agent.py` refuses `CLAUDE_FORCE_OAUTH`.
A run may be made in parts (for example to renew short-lived credentials): give the
Harbor jobs of one run a common directory (`--jobs-dir <run dir>`) and pass that
directory to `parity_report.py` as the run.

## Step by step

`<work>` is any empty directory outside this repository.

1. Task set (once):

   ```bash
   python3 harbor_parity/prepare.py \
       --harbor-dataset <adapters repo>/datasets/olmocr-bench-parity \
       --dataset-snapshot <olmOCR-bench snapshot> --work-dir <work>
   ```

   For the small sanity check, make a second work directory with `--per-category 1`
   (7 pages).

2. Network check (once per machine):

   ```bash
   python3 harbor_parity/netcheck.py --work-dir <work> --allowed-url https://api.anthropic.com
   ```

   If it fails, read "Name resolution" below before running anything.

3. Harbor side, from the adapters repository:

   ```bash
   harbor run -p datasets/olmocr-bench-parity -a claude-code -m anthropic/<model id> \
       --ak version=<x.y.z> -n 4 --job-name parity-harbor-run1
   ```

   For the sanity check add `-i '<task name glob>'` for the same 7 pages. Every run
   must be its own Harbor job (`--job-name`): the adapter's score script merges
   several trials of one task inside a job by majority vote.

4. Original side:

   ```bash
   python3 harbor_parity/run_agent.py --work-dir <work> --candidate parity-original-run1 \
       --agent claude-code --model anthropic/<model id> --agent-version <x.y.z> --concurrency 4
   python3 harbor_parity/score.py --work-dir <work> --candidate parity-original-run1
   ```

5. Compare:

   ```bash
   python3 harbor_parity/parity_report.py \
       --original <work>/scores/parity-original-run1/score.json ... \
       --harbor <adapters repo>/jobs/parity-harbor-run1 ...
   ```

   It prints the run arrays, `mean ± sample SEM`, the range-overlap check and the
   per-page MSE between the two sides (page score = fraction of its tests passed) in the
   form `parity_experiment.json` needs.

Order required by the Harbor adapter guide: sanity check on 5 to 10 pages on both
sides, then one full run on both sides, then scale to three runs on both sides. Never
finish three runs on one side first. Use the same pinned agent version and the same
dated model ID on both sides.

## What is identical on both sides

- **Pages and tests.** `prepare.py` takes the PDFs from the Harbor tasks and checks
  each against the dataset snapshot byte for byte. It copies exactly those PDFs' test
  records from the snapshot and checks that they equal the records inside the Harbor
  tasks.
- **Instruction.** The text of the task's `instruction.md`, unchanged, reaches the
  agent on standard input, as in Harbor.
- **Image and limits.** The container is built from the task's own `environment/`
  directory, started with `sh -c "sleep infinity"`, the CPU and memory limits of
  `task.toml`, the default user (root) and the image's working directory.
- **Agent.** Same installation commands, version check, launch command, flags and
  environment variables as Harbor 0.25.0's `claude-code` agent, including
  `--disallowedTools WebSearch,WebFetch` when the agent phase is restricted.
- **Network.** Same sidecar, same commands at the same points: open while the agent
  is installed, allow-list of the model endpoint's host while it runs.
- **Time limit.** The agent time limit of `task.toml`. As in Harbor, whatever is at
  `/workspace/output.md` when the limit is reached is still scored.
- **Unusable output.** One rule on both sides: an output that is missing, is not a
  regular file (directory, link, special file) or is not valid UTF-8 is scored as an
  empty document. The record says which case it was (`ok`, `missing`, `unreadable`),
  and unreadable outputs are listed at the end of the run. Without this rule the
  original harness would print `FAILED (errors)` for a file it cannot read.
- **Test code and metric.** The Harbor tasks carry byte-identical copies of this
  repository's test classes. The metric is the mean of the eight per-group pass rates.

## Known differences

- **Scoring image.** The Harbor verifier scores each page in a fresh container of the
  task image with the adapter's single-page driver. `benchmark.py` cannot start in
  that image, because it imports `pypdf`, `numpy` and (through the report module)
  `pillow`. `score.py` therefore uses the task image plus exactly these three pinned
  packages (`scoring/Dockerfile`). Chromium, fonts and every package used by the test
  classes are the same. One `benchmark.py` process scores all pages, without network.
- **A test that raises an error.** `benchmark.py` then reports the whole candidate as
  `FAILED (errors)` and prints no score. The Harbor adapter counts the test as failed,
  marks it with `"error": true` and its score script prints a warning. `score.py`
  stops with `Average Score: FAILED (errors)` and lists the errors, so the condition
  is visible on both sides.
- **Failed agent commands.** Harbor records an exception but still scores the page and
  includes it in its mean. Here the page is marked `agent_failed`, listed, and
  `score.py` refuses to score the run unless `--include-failed` is given. Check the
  Harbor job for exceptions too; `parity_report.py` prints them.
- **Orchestration.** Harbor drives Docker Compose; this runner calls `docker` directly
  and hands environment variables over by name instead of on the command line. Inside
  the container the result is the same.
- **Agent configurations.** The `claude-code` profile supports the Anthropic API, an
  Anthropic-compatible endpoint and Amazon Bedrock (configured as Harbor 0.27.0 does:
  `CLAUDE_CODE_USE_BEDROCK=1`, the Bedrock key, `AWS_REGION`, and the allow-list
  `bedrock-runtime.<region>.amazonaws.com`). OAuth and gateway model prefixes are
  refused.
- **Confidence interval.** The `±` printed by `benchmark.py` comes from an unseeded
  bootstrap and can differ by 0.1 from the adapter's seeded script. It is not used for
  parity.

## Network policy

`egress_sidecar/` is Harbor 0.25.0's sidecar, unchanged (see its README). The task
container joins the sidecar's network namespace. While the agent runs, every TCP
connection is redirected to a proxy that only lets connections to the allow-listed
host through; other protocols are rejected. The allow-list holds the host of the
model endpoint: `api.anthropic.com`, or the host of `ANTHROPIC_BASE_URL`. Hosts given
with `--allow-host` replace it, like Harbor's `--allow-agent-host`.

### Name resolution

On a user-defined Docker network, containers ask Docker's built-in resolver. If the
Docker daemon is configured with its own upstream DNS server, the resolver forwards
queries from inside the container's network namespace, where the policy rejects them.
Then no name resolves in the agent phase, not even the allow-listed one, and the
agent cannot reach its model. `netcheck.py` detects this. Harbor's Docker environment
has the same problem on such a machine, because the mechanism is the same.

Remedy, to be applied on both sides: put the sidecar on Docker's default bridge
network, where containers use the daemon's DNS server directly and the sidecar's
rules permit it.

- Here: `--sidecar-network bridge` for `netcheck.py` and `run_agent.py`.
- Harbor: an extra Compose file that sets `network_mode: bridge` on the service
  `harbor-docker-egress-control-sidecar`, passed with `--extra-docker-compose`.

With this remedy names resolve, but only the allow-listed host can be connected to.
An endpoint given by IP address needs no name resolution at all.

## Failures, time limits and resuming

Every page gets `runs/<candidate>/pages/<task id>/record.json`; each attempt keeps its
own directory with logs, exit status, duration and time-out flag.

| Status | Meaning | Output handed to the scorer | Re-run |
|---|---|---|---|
| `completed` | agent exited with 0 | file, or empty file if none | `--retry all` |
| `agent_timeout` | time limit reached | what was there at the limit | `--retry timeout` |
| `agent_failed` | agent exited with an error | what was there, flagged | `--retry failed` |
| `setup_failed`, `runner_error`, `interrupted` | the page never ran to the end | nothing | always |

Running the same command again skips pages with one of the first three statuses and
runs the rest. Earlier attempts are kept. The end of each run lists failed and
timed-out pages explicitly and the exit status is 3 if any page failed.

Token usage and cost are recorded per page when the agent reports them (Claude Code's
final `result` event) and summed in `summary.json`.

Credentials are read from the environment when the script starts. They are passed to
`docker exec` by variable name, never appear on a command line, and their values are
masked in every log and in files copied out of the container.

## Agent profiles

`--agent` selects a profile from `profiles/`. A profile says how to install the agent,
which commands and variables start it, which host it needs, and how to read its usage
report. To add an agent, add a module with a `PROFILES` dictionary; see
`profiles/base.py` and `profiles/claude_code.py`.

Stub profiles need no model: `stub-oracle` (the Harbor task's `solution/solve.sh`),
`stub-nop`, `stub-empty`, `stub-pdftotext`, `stub-hang`, `stub-partial-hang`,
`stub-fail`, `stub-shell`.

`testing/stub_model_api.py` is a local stand-in for the model endpoint. In mode
`auth_error` it answers 401; in mode `scripted` it makes the real agent write a fixed
text. Point `ANTHROPIC_BASE_URL` at it with any dummy key.
