# SprintTicket

SprintTicket is a synchronous local controller for implementation of one
ticket at a time. It assigns implementation, review, and correction tasks to
registered agent providers and runs deterministic verification between those
tasks. The target repository remains under human Git
control: SprintTicket never stages, commits, switches branches, or cleans
up target-worktree changes.

## Configuration

Copy `config.example.toml` to `config.local.toml` and set the target repository
and exact verification commands. Verification is run in the target repository,
so commands must explicitly select that project's intended environment and
tooling. For example:

```toml
[runner]
max_correction_rounds = 3

[agents.timeouts]
implementation_seconds = 7200
review_seconds = 5400
correction_seconds = 7200

[inspection]
timeout_seconds = 120
command_timeout_seconds = 30

[agents.assignments]
implementation = "codex-cli"
review = "codex-cli"
correction = "codex-cli"

[agents.providers.codex-cli]
executable = "codex"
model = "gpt-5.5"
reasoning_effort = "xhigh"

[verification.output]
max_bytes_per_command = 67108864
max_bytes_per_round = 268435456
excerpt_bytes_per_stream = 8192
review_summary_max_bytes = 65536

[[verification.commands]]
name = "tests"
argv = ["C:/Projects/my-target/.venv/Scripts/python.exe", "-m", "pytest"]
timeout_seconds = 1800
```

Every agent task has an explicit provider assignment. Each assigned provider
must have a matching table under `agents.providers`; unknown providers,
missing assignments, missing provider settings, and providers without the
required access, structured result, isolation, or evidence capabilities are
rejected before a run is created. Provider preflight runs once per assigned
provider and reports all affected task assignments.

Agent deadlines are provider-neutral work budgets. Each key under
`agents.timeouts` is optional and defaults to 3600 seconds; the example uses
120 minutes for implementation/correction and 90 minutes for review. These are
separate from `verification.commands[*].timeout_seconds`, which bounds an
individual deterministic command. Both policies are shown by `preflight`.

Repository inspection has its own finite policy. `inspection.timeout_seconds`
is one shared monotonic allowance for a coherent snapshot, preflight, lock
identity lookup, report collection, or handoff check; it is not renewed for
each file or Git command. `inspection.command_timeout_seconds` is the ceiling
for one Git invocation and is reduced to the operation time remaining. Both
values are positive integers, default to 120 and 30 seconds, and the command
ceiling cannot exceed the operation allowance. They do not consume agent or
verification work time. See [bounded repository inspection](docs/inspection.md).

Verification output is streamed into owned per-command stdout/stderr artifacts.
The four finite output limits are expressed in bytes, shown by `preflight`, and
snapshotted for resume. Exceeding a raw-output limit stops the command tree and
the remaining gates, retains only the allowed prefix, and requires human review.
Review prompts receive validated bounded head/tail excerpts and gate metadata,
not complete logs. See [bounded verification output](docs/verification-output.md).

SprintTicket does not install or own pytest, ruff, pyright, or any other
target-project verification tool. Its own development tools are in the `dev`
dependency group and are resolved exactly in `requirements-dev.lock`.

See [architecture boundaries](docs/architecture.md), [final patch contract and replay](docs/final-patch.md), [provider contract testing](docs/provider-contract-testing.md), and [release notes](docs/release-notes.md).

## Development and validation

Python 3.11 and 3.12 are regularly validated on Ubuntu 24.04 and Windows
Server 2022. Python 3.11 remains the package minimum; versions outside that
matrix are not excluded, but are not part of the regular compatibility claim.

Create a clean environment and install the locked development/build tools
before the editable project. Build isolation and dependency installation are
disabled for the second command so it cannot replace the locked toolchain.

On Windows (PowerShell):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --disable-pip-version-check -r requirements-dev.lock
.\.venv\Scripts\python.exe -m pip install --disable-pip-version-check --no-build-isolation --no-deps --editable .
.\.venv\Scripts\python.exe -m pip check
```

On Ubuntu/Linux:

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install --disable-pip-version-check -r requirements-dev.lock
.venv/bin/python -m pip install --disable-pip-version-check --no-build-isolation --no-deps --editable .
.venv/bin/python -m pip check
```

Run the complete offline gate with the environment's Python.

On Windows (PowerShell):

```powershell
.\.venv\Scripts\python.exe -m pytest -ra
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

On Ubuntu/Linux:

```bash
.venv/bin/python -m pytest -ra
.venv/bin/python -m ruff check .
.venv/bin/python -m ruff format --check .
```

The full pytest command discovers the architecture fitness and provider
contract tests as well as the lifecycle suite. Tests for Windows thread I/O
and Job Objects skip only away from Windows. POSIX process-group and FIFO tests
skip only away from POSIX. A generic lifecycle, configuration, or provider
contract test must not acquire an operating-system skip. Pytest temporary
directories use the host temporary directory; do not direct `--basetemp` into
the repository.

To regenerate the lock, start with clean Python 3.11 environments, install the
four intentional inputs shown below, and record every resolved package with the
clean virtual environment interpreter's `pip freeze --exclude-editable`. Keep
the Windows-only `colorama` marker when reconciling the Windows and Ubuntu
results, then install the resulting lock and run `pip check` through that same
interpreter on both operating systems and on Python 3.11 and 3.12. Update the
matching direct pins in `pyproject.toml` in the same change.

On Windows (PowerShell), from the newly created clean `.venv`:

```powershell
.\.venv\Scripts\python.exe -m pip install pytest==9.1.1 ruff==0.17.0 hatchling==1.32.4 editables==0.5
.\.venv\Scripts\python.exe -m pip freeze --exclude-editable
```

On Ubuntu/Linux, from the newly created clean `.venv`:

```bash
.venv/bin/python -m pip install pytest==9.1.1 ruff==0.17.0 hatchling==1.32.4 editables==0.5
.venv/bin/python -m pip freeze --exclude-editable
```

Local results establish evidence only for the interpreter and operating system
that ran them. The required hosted evidence is the four-row GitHub Actions
matrix in `.github/workflows/validation.yml`; a local pass must not be reported
as an unobserved hosted or native-platform result.

`runner.max_correction_rounds` defaults to `1`. A versioned resolved run policy
is persisted in `run.json`. It records all three task assignments, their access,
capability, timeout, and network requirements, and an adapter-owned payload for
every assigned provider. Resume reconstructs executors only from that policy and the matching
registered adapter, so changing `config.local.toml` cannot change a run that
already exists. Sandboxes are fixed by phase: implementation and
correction use `workspace-write`; verification, review, and reporting are
read-only with respect to the target project. Workspace-write Codex calls
enable outbound network access so implementation and correction can run
dependency-resolving validation; read-only Codex calls do not enable it.
The three resolved agent deadlines are also snapshotted, so local TOML edits
affect new runs only and cannot extend or shorten a resumed invocation.
The inspection policy is stored in the same immutable resolved policy. Resume
loads it before resolving the target repository identity, so later local
configuration edits cannot change a resumed run's inspection limits.

## Commands

```text
ticket-automation preflight
ticket-automation run tickets/TA-ARCH-009.md
ticket-automation resume <run-id>
ticket-automation status
```

The controller requires a clean target worktree and an empty staging area at
run creation. Baseline verification runs before the first writable Codex call.

### Status inspection

`ticket-automation status` is a read-only inventory. It displays every run whose
`run.json` passes the same strict supported-schema and physical-ownership checks
used by authoritative loading. One damaged historical entry does not hide its
healthy siblings. Instead, status prints a separate inspection-issues section
with a root-relative entry label and one of these stable categories:
`invalid_record`, `unsupported_schema`, `unsafe_path`, `identity_mismatch`,
`missing_record`, `unavailable_entry`, or `root_unavailable`.

Active repository ownership is reported separately and only when the operating
system lock is confirmed; lock metadata alone is not proof of an active owner.
If lock inspection fails, ownership is shown as unknown or incomplete rather
than absent. Status does not load current project configuration, inspect the
target Git workspace, contact an agent provider, migrate old schemas, repair
records, clean stale locks, or create a missing lock file.

A complete listing, including a genuinely missing or empty `runs` directory,
returns exit code 0. Any run-history or active-ownership inspection issue returns
exit code 1 after all safe results have been printed. Exit code 1 can therefore
accompany useful, trusted rows; it does not mean every displayed run is invalid.
Argument and configuration errors retain their existing exit conventions.

## Run Model

Each run has an immutable resolved policy, a snapshotted ticket, and a
clean Git baseline. The controller drives this explicit state machine:

```text
PREPARING -> PREPARED -> IMPLEMENTING -> VERIFYING -> REVIEWING -> REPORTING
                                                    |              |
                                                    v              v
                                           CORRECTION_PENDING   READY_FOR_HUMAN
                                                    |
                                                    v
                                               CORRECTING
```

Verification or review can request correction. Any safety failure, failed
infrastructure call, or finding outside the configured automatic-correction
scope ends in `HUMAN_REQUIRED`.

Before the final transition, the controller captures the canonical
`WorkspaceSnapshot` and checks that branch, HEAD, staging, the latest writable
attempt fingerprint, deterministic verification, and review all agree. It
captures `final.patch`, rechecks that the workspace did not change during that
capture, then transitions to `READY_FOR_HUMAN` or `HUMAN_REQUIRED`.
`report.md` only renders those records; it does not make acceptance decisions.

## Artifacts and Attempts

Runs are append-only evidence directories:

```text
runs/<run-id>/
  run.json
  ticket.md
  baseline.json
  attempts/
    001-preparation/
      attempt.json
      result.json
    002-implementation/
      attempt.json
      prompt.md
      events.jsonl
      stderr.log
      execution.json
      result.json
    003-verification/
      attempt.json
      command-001.stdout.log
      command-001.stderr.log
      result.json
  final.patch
  report.md
```

Attempt directory numbers are monotonically increasing. `attempt.json` records
the phase, status, before/after workspace fingerprints, process-start status,
timestamps, and result/execution paths. Codex prompts, raw events, stderr, and
typed results live with the attempt that produced them. Verification stdout and
stderr live once in its typed result; there is no parallel human log.
`final.patch` is the one authoritative patch artifact. It is an exact byte
artifact and can contain Git binary payloads or non-UTF-8 text; `report.md` is
its human-readable view and records the artifact's SHA-256 and byte count.

Workspace-guard evidence is recorded in the writable execution metadata.
There are no per-round patch or `.stat` copies, duplicate Codex result files,
or automatic Git cleanup.

Codex stdout and stderr are drained concurrently into exclusively created,
hidden staging captures inside the owned attempt directory. The runner is the
only writer, marks a capture incomplete if reading or bounded shutdown fails,
and revokes worker access before return. A complete, revalidated regular file is
atomically promoted; after a late capture failure, the adapter instead publishes
a stable copy of the complete captured prefix plus the uniquely observed
diagnostic suffix. A blocked staging writer can therefore never mutate the
published artifact. The canonical result file is different: Codex writes
it in external provider scratch storage. The adapter accepts at most one MiB
from a stable, singly linked regular file; links, reparse points, special files,
entry replacement, and growth during the read are rejected. Validation, reading,
and scratch-entry removal run in a contained helper for at most two seconds and
never exceed the invocation's remaining publication allowance. Rejected content
is not copied into typed or diagnostic evidence. A successful
`turn.completed` and its final structured agent message must both be observed
strictly before the monotonic work deadline. Timely completion permits at most
five seconds from that terminal observation for normal process exit and result
file publication. A marker or result first observed at/after the deadline is
diagnostic only and cannot turn a timeout into success. Raw result files from a
timeout or failed finalisation use the separate
`codex-diagnostic-result.json` artifact and never the typed-result role. Raw
results that are not UTF-8 are preserved byte-for-byte as
`codex-diagnostic-result.bin` with an octet-stream media type.

Timeout, interruption, stream failure, and failed finalisation terminate the
entire invocation tree. Windows uses a kill-on-close Job Object assigned while
the launched wrapper is suspended; POSIX uses a dedicated session/process
group. Termination, drain, reap, and worker shutdown share one ten-second cleanup
budget. `codex-execution.json` is the provider-native schema (version 2);
`execution.json` remains the provider-neutral lifecycle envelope.
If invocation-tree termination cannot be confirmed, the neutral execution is
classified as cleanup-uncertain and writable lifecycle handling stops in
`HUMAN_REQUIRED`, even when the immediate workspace snapshot is unchanged.
Invocation-start ledger updates are fenced against stale writes after an attempt
has been finalized.

## Resume Behaviour

Resume never adopts a completed artifact whose controller state transition may
have been interrupted. It allocates a new attempt for safe work.

`PREPARING`, `VERIFYING`, `REVIEWING`, and `REPORTING` can run again when the
current workspace fingerprint matches the persisted expected fingerprint.
Incomplete attempts remain diagnostic history. `IMPLEMENTING` and `CORRECTING`
are conservative: an interruption always moves the run to `HUMAN_REQUIRED` so
a person can inspect the target workspace before deciding what to do.

Attempt records are trusted only when their sequence, phase, status, paths, and
directory agree. Invalid attempt evidence stops resume for human inspection;
the controller never follows an artifact path outside its own attempt. A resume
identifier must name one direct, non-linked child of the configured `runs`
directory, and the persisted run ID and ticket-copy path must agree with that
directory before provider policy is restored or a repository lock is acquired.

Attempt creation and update revalidate physical path ownership before writing.
The run token is acquired as part of directory reservation, and an active attempt
binds both its attempts root and attempt-directory identity across external calls.
Resume, handoff, correction planning, review inputs, verification evidence, and
reporting also carry that same token through authoritative reads, so replacing a
direct run directory cannot substitute evidence during an active lifecycle.
Lifecycle operations fail closed if any of those owned directories is replaced.
Mutable artifacts use atomic replacement and immutable artifacts use exclusive
creation, so an existing file link is replaced or rejected rather than followed.

## Persistence contract

Runs use resolved-policy schema 4 and run-record schema 5. Verification results
use schema 2. Records with other
schema versions are unsupported and remain untouched on disk.
