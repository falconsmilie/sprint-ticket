# Bounded verification output

SprintTicket drains each verifier command's stdout and stderr concurrently into
attempt-owned raw artifacts. Files use command ordinals rather than configured gate
names:

```text
attempts/004-verification/
  command-001.stdout.log
  command-001.stderr.log
  result.json
```

The logs contain the exact retained bytes. `result.json` contains relative artifact
paths, retained and observed byte counts, SHA-256 digests, capture and cleanup state,
and bounded display excerpts. It does not duplicate complete stdout or stderr.
Readers stream log validation and reject missing, replaced, linked, escaping,
length-mismatched, digest-mismatched, or excerpt-mismatched artifacts.

The optional `[verification.output]` table accepts four positive integer byte limits:

| Setting | Default | Scope |
| --- | ---: | --- |
| `max_bytes_per_command` | 67108864 | Retained stdout and stderr combined for one command |
| `max_bytes_per_round` | 268435456 | Retained output for all commands in one verification round |
| `excerpt_bytes_per_stream` | 8192 | UTF-8 display excerpt for one stream, including its marker |
| `review_summary_max_bytes` | 65536 | Complete verification section inserted into the review prompt |

`max_bytes_per_round` must be at least `max_bytes_per_command`. Booleans, zero,
negative values, non-integers, unknown names, and unlimited sentinels are rejected.
All four effective values are stored in resolved-policy schema 4. Baseline and later
rounds reconstruct their configuration from that immutable policy, so editing local
TOML does not change an existing run.

Exactly filling a raw-output allowance is valid when the process then reaches EOF.
The first observed byte beyond either allowance stops the owned process tree and
records `COMMAND_OUTPUT_LIMIT_EXCEEDED` or `ROUND_OUTPUT_LIMIT_EXCEEDED`. The allowed
prefix remains inspectable, later gates do not start, and the run finishes at
`HUMAN_REQUIRED`. Capture, storage, timeout, or uncertain-cleanup failures use the
same fail-closed lifecycle and cannot become a passing result or an automatic code
correction request.

Each excerpt reserves one quarter of its available payload for the head and uses the
remainder for the tail after its omission marker. Invalid UTF-8 is replaced only for
display; raw bytes and their digest are unchanged. `raw_truncated` describes the raw
artifact, while `excerpt_truncated` independently describes its display derivative.
For a limit stop, the displayed tail is the end of the retained prefix.

Before review, SprintTicket validates every passing gate and its artifacts, then
renders essential gate identity, status, exit and timing data, cleanup and capture
state, integrity metadata, paths, and optional excerpts. Excerpts shrink
deterministically until the final UTF-8 section fits `review_summary_max_bytes`.
If essential metadata alone cannot fit, review stops before provider invocation with
an actionable presentation-budget error. This setting bounds only the verification
section; ticket text and other prompt sections have separate sizes.

Artifact paths are human-inspection locations. Review remains read-only and does not
gain broader filesystem access merely because a log reference exists.

## Resource regression harness

`tests/verification_output_memory_harness.py` runs each case in a fresh controller
process, warms process containment and evidence paths, then traces capture,
serialization, streaming artifact validation, review-section rendering, and complete
review-prompt assembly. The verifier child generates output in 64 KiB chunks; its
allocations are outside controller `tracemalloc` and RSS measurements. Run it with:

```powershell
.\.venv\Scripts\python.exe tests\verification_output_memory_harness.py `
  --workspace build\f08-memory-harness
```

On Windows with CPython 3.14.0 on 2026-10-16, the 1 MiB and 32 MiB below-cap cases
had peak incremental traced allocations of 529,224 and 537,161 bytes. Growth was
7,937 bytes against the 8 MiB budget. Their result JSON sizes were 9,913 and 9,916
bytes, and their review sections were 10,429 and 10,432 bytes. Windows
`GetProcessMemoryInfo` reported controller peak-working-set increments of 614,400
and 176,128 bytes in the fresh warmed workers; verifier children were excluded. The
64 KiB-cap overflow case retained exactly 65,536 bytes, reported
`COMMAND_OUTPUT_LIMIT_EXCEEDED`, used 529,136 peak traced bytes, produced a 9,979-byte
result, and produced a 10,495-byte review section.

The harness asserts the traced-growth budget, exact overflow retention, and bounded
result and review-section size. The transport uses fixed 64 KiB reads, no queue, and
per-stream excerpt windows bounded by the configured excerpt limit.
