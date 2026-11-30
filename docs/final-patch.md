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
addition. Ignored files, untracked special entries that Git does not list, Git
history and refs, timestamps, ownership, arbitrary filesystem metadata, and
environment state are outside the artifact contract.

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
authoritative content. Baseline attributes are evaluated with an isolated
temporary Git directory and index: committed baseline `.gitattributes` files
remain active, while source-only `.git/info/attributes` and system/user
attribute files cannot mask them. Git renders both a genuinely inactive
attribute and a literal value such as `working-tree-encoding=unset` with the
same reserved word; capture inspects the applicable attribute sources and
replaces reserved-looking literal assignments with unique markers only in an
isolated probe copy, then asks Git to evaluate the result. Git therefore owns
pattern matching, per-attribute line and source precedence, macro expansion,
and index fallback. If `GIT_ATTR_SOURCE` selects an alternate current tree,
capture inspects that same tree rather than mixing it with worktree sources. A
marker that becomes effective proves the original value was a literal
assignment; genuine unset/unspecified states remain supported.
The probe reads attributes only and never invokes a content filter or other
configured helper.

When `core.symlinks=false`, Git checks a tracked mode-`120000` entry out as a
regular placeholder containing the link target. Capture recognizes that Git
representation: an unchanged placeholder remains mode `120000`, and changed
placeholder bytes are captured as the new link target without a silent
symlink-to-regular mode change.

Capture also fails explicitly for changed gitlinks/submodules, unmerged index
entries, incomplete Git output, access errors, or publication/ownership
failures. It fails in the same way when a tracked path, a path Git lists as
untracked, or a parent of either is a filesystem special entry (a FIFO, socket,
or device). A capture failure prevents `READY_FOR_HUMAN`.

Git does not list untracked special entries at all. One that exists only in the
worktree is therefore outside the artifact contract in the same way as an
ignored file: it is never opened, and it appears in neither the patch nor the
workspace identity.

## Controlled replay

Replay only in a disposable repository. Start from the recorded baseline and
configure conversion before checking it out. First set `GIT_ATTR_NOSYSTEM=1` in
the environment inherited by every Git command below (using the syntax for the
host shell). This disables the system-wide attributes file. The configured
empty `core.attributesFile` separately disables user-level attributes; baseline
repository attributes remain in force. Replace the placeholders with absolute
paths appropriate to the host. First obtain and record the source repository's
object format. Passing that value explicitly to `git init` prevents ambient
`GIT_DEFAULT_HASH` or `init.defaultObjectFormat` settings from creating an
incompatible replay repository.

```text
git -C <source-repository> rev-parse --show-object-format
git init --object-format=<recorded-source-object-format> <replay-directory>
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
All Git diff commands used for preflight and handoff cleanliness or workspace
identity explicitly disable external diff and textconv helpers, including
trusted drivers, so inspection itself cannot execute those helpers.

## Human reporting

The console and Markdown report count the distinct paths Git lists as changed
from the run's baseline, including non-ignored untracked files. A clean CRLF
checkout can therefore contribute lines to the byte-exact patch while adding
zero changed files to the summary.

`report.md` links to the same `final.patch` and renders its exact SHA-256 and
size. Addition/deletion counts are derived from textual `@@` hunks only, so Git
binary payload lines are not reported as source lines. No display conversion is
used for acceptance, hashing, or replay, and no second competing patch is
persisted.
