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
`--no-renames`, `--no-ext-diff`, and `--no-textconv`. Non-ignored untracked files
are appended as byte-preserving `git diff --no-index` sections with the same
options. Patch sections are concatenated without decoding, newline conversion,
or trimming. The temporary index and objects are removed after capture; the
target index, object database, HEAD, branch, and source files are not changed.

`core.autocrlf` does not alter captured content because tracked files are hashed
from raw bytes and untracked no-index commands override newline conversion for
that read without modifying target configuration. A content-transforming
attribute (`text`, `eol`, `filter`, `working-tree-encoding`, `ident`, or legacy
`crlf`) on a changed regular path is rejected using both baseline and current
effective attributes. This is intentional: replaying through such an attribute
could transform the patch preimage or result. External diff and textconv
drivers are display mechanisms and are always disabled; they cannot replace
authoritative content.

Capture also fails explicitly for changed gitlinks/submodules, unmerged index
entries, filesystem special entries, incomplete Git output, access errors, or
publication/ownership failures. A capture failure prevents `READY_FOR_HUMAN`.

## Controlled replay

Replay only in a disposable repository. Start from the recorded baseline and
configure conversion before checking it out. The following sequence uses an
empty global-attributes file so a different machine's attributes cannot alter
the result; replace the placeholders with absolute paths appropriate to the
host.

```text
git init <replay-directory>
cd <replay-directory>
git config core.autocrlf false
git config core.eol lf
git config core.attributesFile <absolute-empty-attributes-file>
git fetch --no-tags <source-repository> <recorded-baseline-sha>
git checkout --detach <recorded-baseline-sha>
git apply --check <absolute-path-to-final.patch>
git apply <absolute-path-to-final.patch>
```

Do not use whitespace-fixing options or force flags. The guarantee assumes this
controlled checkout/application setup; it does not claim exact reproduction
under arbitrary global attributes, clean/smudge filters, checkout filters, or
newline settings.

## Human reporting

`report.md` links to the same `final.patch` and renders its exact SHA-256 and
size. Addition/deletion counts are derived from textual `@@` hunks only, so Git
binary payload lines are not reported as source lines. No display conversion is
used for acceptance, hashing, or replay, and no second competing patch is
persisted.
