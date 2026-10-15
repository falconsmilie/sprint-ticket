# Final patch contract and replay

`final.patch` is the single authoritative implementation-delta artifact. Its
contents are raw Git patch bytes, not a UTF-8 document. The file may therefore
contain `GIT binary patch` payloads and non-UTF-8 text bytes. Its reported
SHA-256 and byte count describe the exact persisted bytes.

## Coverage

The patch is generated relative to the run's recorded baseline and covers:

- tracked regular-file additions, modifications, deletions, and mode changes;
- non-ignored untracked regular-file additions;
- empty files, exact LF/CRLF/mixed line endings, and missing final newlines;
- Git executable mode where the host can represent it; and
- symbolic-link additions, changes, and deletions where the platform supports
  symbolic links.

Rename detection is disabled, so a rename may appear as a deletion and an
addition. Ignored files, Git history and refs, timestamps, ownership, arbitrary
filesystem metadata, and environment state are outside the artifact contract.

Tracked worktree files are read as physical bytes and hashed with Git filters
disabled into a temporary object directory and index outside the target
repository. Git then produces the tracked patch with `--binary`, `--full-index`,
`--no-renames`, `--no-ext-diff`, `--no-textconv`, and `--no-color`. Explicit
`--src-prefix=a/` and `--dst-prefix=b/` options keep paths apply-compatible even
when repository configuration requests no prefix or custom prefixes.
Non-ignored untracked files are appended as byte-preserving
`git diff --no-index` sections with the same options. Each untracked entry's
bytes, Git mode, path ancestry, and filesystem identity are inspected before
Git reads it and revalidated after that subprocess completes. A content, link
target, mode, replacement, or ABA-style mutation during the read fails capture
instead of publishing transient bytes. Patch sections are concatenated without
decoding, newline conversion, or trimming. The temporary index and objects are
removed after capture; the target index, object database, HEAD, branch, and
source files are not changed.

Tracked entries marked `skip-worktree` and absent from a sparse checkout are
retained from the inspected index, so an unchanged excluded path is not emitted
as a deletion. An absent tracked entry without that marker remains a real
deletion. Repository-relative path components are inspected without following
symbolic links or reparse points. A supported directory-to-file or
directory-to-symbolic-link transition is emitted as descendant deletions plus
the replacement entry; unsupported reparse points fail capture. Capture fails
if the index or physical path state cannot be enumerated unambiguously.

`core.autocrlf` does not alter captured content because tracked files are hashed
from raw bytes and untracked no-index commands override newline conversion for
that read without modifying target configuration. A content-transforming
attribute (`text`, `eol`, `filter`, `working-tree-encoding`, `ident`, or legacy
`crlf`) on a changed regular path is rejected using both baseline and current
effective attributes. This is intentional: replaying through such an attribute
could transform the patch preimage or result. External diff and textconv
drivers are display mechanisms and are always disabled; they cannot replace
authoritative content.

When `core.symlinks=false`, Git checks a tracked mode-`120000` entry out as a
regular placeholder containing the link target. Capture recognizes that Git
representation: an unchanged placeholder remains mode `120000`, and changed
placeholder bytes are captured as the new link target without a silent
symlink-to-regular mode change.

Capture also fails explicitly for changed gitlinks/submodules, unmerged index
entries, filesystem special entries, incomplete Git output, access errors, or
publication/ownership failures. A capture failure prevents `READY_FOR_HUMAN`.

## Controlled replay

Replay only in a disposable repository. Start from the recorded baseline and
configure conversion before checking it out. First set `GIT_ATTR_NOSYSTEM=1` in
the environment inherited by every Git command below (using the syntax for the
host shell). This disables the system-wide attributes file. The configured
empty `core.attributesFile` separately disables user-level attributes; baseline
repository attributes remain in force. Replace the placeholders with absolute
paths appropriate to the host.

```text
git init <replay-directory>
cd <replay-directory>
git config core.autocrlf false
git config core.eol lf
git config core.attributesFile <absolute-empty-attributes-file>
git config core.symlinks true
git fetch --no-tags <source-repository> <recorded-baseline-sha>
git checkout --detach <recorded-baseline-sha>
git apply --check --whitespace=nowarn <absolute-path-to-final.patch>
git apply --whitespace=nowarn <absolute-path-to-final.patch>
```

The explicit `--whitespace=nowarn` options preserve patch bytes and override an
inherited `apply.whitespace=fix` policy; do not substitute a whitespace-fixing
option or use force flags. The guarantee assumes this controlled
checkout/application setup; it does not claim exact reproduction under
arbitrary attribute files, clean/smudge filters, checkout filters, or newline
settings. `core.symlinks=true` requires a host and user identity that can create
symbolic links; link replay is unsupported when that native feature is
unavailable.

Workspace consistency uses the same physical tracked-file bytes and
Git-representable modes as patch capture. Consequently, even two worktree forms
that Git would normalize to the same clean-filtered content (for example LF and
CRLF with `core.autocrlf=true`) have distinct handoff identities.
Git's own unstaged-change result is recorded separately and is the signal used
by preflight and baseline cleanliness checks. Thus a Git-clean converted
checkout is accepted initially, while a later physical-byte representation
change still changes workspace identity and stops handoff. If an active clean
filter itself prevents Git from reporting that status, baseline inspection
accepts only an empty stage and raw physical equality to `HEAD`; any raw or
staged difference remains dirty, and final-patch capture still rejects the
unsupported active transformation.

## Human reporting

`report.md` links to the same `final.patch` and renders its exact SHA-256 and
size. Addition/deletion counts are derived from textual `@@` hunks only, so Git
binary payload lines are not reported as source lines. No display conversion is
used for acceptance, hashing, or replay, and no second competing patch is
persisted.
