# Release notes

## Bounded verification output and review evidence

Verification stdout and stderr now stream concurrently into ordinal-named,
attempt-owned raw artifacts under finite per-command and per-round byte limits.
Verification-result schema 2 stores validated artifact references, byte counts,
digests, capture state, and bounded head/tail excerpts instead of complete inline
logs. Resolved-policy schema 4 snapshots the four `[verification.output]` values,
including the byte budget for the complete verification section supplied to review.
Output-limit, capture, and cleanup failures stop later gates and agent invocations and
finish at `HUMAN_REQUIRED`.

## Lossless final patch evidence

`final.patch` is now captured and atomically published as raw Git patch bytes.
Tracked physical bytes are represented through a temporary external Git index,
untracked additions use binary-capable no-index patches, and both paths disable
external diff and textconv helpers. Binary payloads, non-UTF-8 text, exact line
endings, empty files, Git executable modes, and supported symbolic links can be
replayed from the recorded baseline without changing the target index, HEAD,
branch, or source files. SHA-256 and size references cover the exact persisted
bytes. Reporting reads the artifact as bytes, counts only textual hunk lines,
and never treats a decoding error as a failed handoff.

See [the final patch contract](final-patch.md) for controlled replay settings
and explicit unsupported cases.

## Provider-neutral architecture

This release completes the provider-boundary migration. Configuration assigns
each agent task to a registered provider under `agents`, while application and
domain code depend only on provider-neutral contracts. Codex CLI settings,
transport, diagnostics, and native artifacts are owned by
`ticket_automation.providers.codex_cli`.

The prior application-facing Codex facade, settings aliases, execution bridges,
presentation compatibility exports, and architecture debt allowlist have been
removed. Runs use resolved-policy schema 3 and run-record schema 5; records with
other schema versions are unsupported and are not modified or deleted.

Prompts and result schemas ship inside the `ticket_automation` package. The
scripted provider and provider contract fixtures remain test-only support and
are not registered by the production composition root.
Runner-owned prompt placeholders are expanded once in the original template.
Inserted ticket text, summaries, verification evidence, correction tickets, and
repository context remain opaque and are never scanned for more placeholders.

Run resume and status now reject traversal IDs, linked run directories, and run
records whose identity does not match their directory. Attempt-ledger writes are
physically confined to the owning run, and final patch/report publication uses
atomic replacement rather than following a pre-existing file link.
Authoritative lifecycle reads retain the controller's bound run identity as well;
a direct-directory replacement during resume, handoff, review/correction evidence
loading, verification evidence loading, or reporting is rejected before its data
can influence workflow or presentation decisions.

## Configurable agent deadlines and bounded cleanup

Implementation, review, and correction now have independent provider-neutral
deadlines under `[agents.timeouts]`. Omitted values retain the previous
3600-second default; the release example uses 7200, 5400, and 7200 seconds.
Resolved values remain in the existing task execution-policy fields, so policy
schema 3 is unchanged and resumed runs retain their original deadlines.
Deterministic verification command timeouts remain independent.

The Codex runner now drains stdout and stderr concurrently and observes complete
JSONL records against one monotonic launch deadline. A timely terminal success
gets at most five seconds for normal exit and publication of an identical
canonical result. Late completion stays diagnostic. Timeout and post-launch
failure terminate the complete Windows Job Object or POSIX process group, with
one ten-second budget shared by termination, drain, reap, and thread shutdown.
Invocation-start recording is included in the launch deadline; a blocked
recorder cannot keep the contained tree alive. Stdout/stderr use exclusive
attempt-owned staging captures. Complete captures are promoted only after their
workers stop cleanly; incomplete captures publish an immutable copy of the
durable prefix plus any unique observed suffix. Capture revocation and closure
are deadline-bounded. Capture-helper readiness is bounded before launch; after
launch, both helpers share the invocation's one cleanup deadline for closure,
termination, and reaping. Delayed invocation-start recorders are cancelled and
stale attempt updates are revalidated and rejected inside the atomic commit
fence after finalization, for writable and review attempts. Unconfirmed tree
cleanup is represented by a provider-neutral cleanup-uncertain failure and forces
writable runs to `HUMAN_REQUIRED`, even if the immediate workspace snapshot is
unchanged. The canonical result remains in external provider scratch until
validation. A contained two-second reader now accepts only stable, singly linked
regular result files up to one MiB, within the invocation's remaining allowance;
unsafe or oversized content is discarded rather than published as diagnostics.
Non-UTF-8 result bytes are retained as octet-stream diagnostics.
Provider-native execution evidence is now schema 2 and records deadline,
terminal, finalisation, termination, cleanup, and structured-result decisions.
