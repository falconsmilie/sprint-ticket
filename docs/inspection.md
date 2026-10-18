# Bounded repository inspection

Every supported target-repository inspection uses finite work limits. The
default operation allowance is 120 seconds and the default Git-command ceiling
is 30 seconds. An operation owns one absolute monotonic deadline. Each Git
invocation receives `min(command_timeout_seconds, remaining operation time)`,
and path resolution, untracked hashing, traversal, and nested helpers consume
the same remaining time. Completion first observed at or after the deadline is
not accepted.

Operation scopes are contiguous safety decisions: common repository preflight,
canonical lock identity, one workspace snapshot, report collection, and final
handoff. Final handoff shares one allowance across its initial snapshot, raw
patch capture, and final consistency snapshot. Checks separated by a legitimate
agent or verification invocation receive new allowances; inspection time is
independent of agent and verification command deadlines.

Git commands run under the existing process-tree containment. A timeout,
stream failure, surviving descendant, or uncertain drain produces a typed
inspection failure with bounded diagnostics and cleanup evidence. Cleanup has
one additional allowance of at most ten seconds for the timed-out operation;
cleanup time is reported separately from work time. Blocking target filesystem
units used by snapshots and physical patch capture run in supervised read-only
worker processes. Results are adopted only after timely worker exit, so a late
worker cannot publish run evidence.

Before repository ownership is known, an inspection failure is an actionable
preflight or CLI error and no fallback lock identity is trusted. During an
owned run it records repository uncertainty and moves the run to
`HUMAN_REQUIRED`; later writable stages and successful handoff cannot proceed.
Failure reporting uses persisted evidence and marks current repository state
unknown rather than restarting the failed inspection. A later explicit report
command may start a separate operation, but cannot make the earlier result
authoritative.

The policy is stored in the resolved run policy and restored before resume
probes. Changing `config.local.toml` affects only new runs. Software can bound
its waits, cleanup, and result adoption, but cannot guarantee prompt operating
system recovery from an uninterruptible kernel or device operation. When a
worker or process tree cannot be confirmed stopped inside cleanup time, the
result remains uncertain and the workflow stops.
