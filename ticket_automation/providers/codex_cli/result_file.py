"""Bounded ownership validation for one Codex CLI result file."""

from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

MAX_RESULT_BYTES = 1024 * 1024


class ResultFileRejected(OSError):
    """The provider result is not an owned, stable regular file."""


def _is_reparse_point(details: os.stat_result) -> bool:
    attributes = getattr(details, "st_file_attributes", 0)
    reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x400)
    return bool(attributes & reparse_flag)


def _validate_entry(details: os.stat_result, *, maximum_bytes: int) -> None:
    if (
        not stat.S_ISREG(details.st_mode)
        or details.st_nlink != 1
        or _is_reparse_point(details)
    ):
        raise ResultFileRejected(
            "Codex result is linked, a reparse point, or not a regular file."
        )
    if details.st_size > maximum_bytes:
        raise ResultFileRejected(
            f"Codex result exceeds the {maximum_bytes}-byte size limit."
        )


def _identity(details: os.stat_result) -> tuple[int, int]:
    return details.st_dev, details.st_ino


def _content_identity(details: os.stat_result) -> tuple[int, int]:
    return details.st_size, details.st_mtime_ns


def _entry_content_identity(details: os.stat_result) -> tuple[int, int, int]:
    return details.st_size, details.st_mtime_ns, details.st_ctime_ns


def read_owned_result(path: Path, *, maximum_bytes: int) -> bytes:
    """Read a stable, singly linked regular file without following its entry."""

    if maximum_bytes < 0:
        raise ValueError("maximum_bytes must not be negative.")
    initial = path.lstat()
    _validate_entry(initial, maximum_bytes=maximum_bytes)

    flags = os.O_RDONLY
    for name in ("O_BINARY", "O_NOFOLLOW", "O_NONBLOCK"):
        flags |= getattr(os, name, 0)
    descriptor = os.open(path, flags)
    try:
        opened = os.fstat(descriptor)
        current = path.lstat()
        _validate_entry(opened, maximum_bytes=maximum_bytes)
        _validate_entry(current, maximum_bytes=maximum_bytes)
        if not (
            _identity(initial) == _identity(opened) == _identity(current)
            and _content_identity(initial)
            == _content_identity(opened)
            == _content_identity(current)
            and _entry_content_identity(initial) == _entry_content_identity(current)
        ):
            raise ResultFileRejected("Codex result changed before it could be read.")

        chunks: list[bytes] = []
        observed = 0
        while True:
            chunk = os.read(descriptor, min(64 * 1024, maximum_bytes - observed + 1))
            if not chunk:
                break
            chunks.append(chunk)
            observed += len(chunk)
            if observed > maximum_bytes:
                raise ResultFileRejected(
                    f"Codex result exceeds the {maximum_bytes}-byte size limit."
                )

        final = os.fstat(descriptor)
        final_entry = path.lstat()
        _validate_entry(final, maximum_bytes=maximum_bytes)
        _validate_entry(final_entry, maximum_bytes=maximum_bytes)
        if not (
            _identity(opened) == _identity(final) == _identity(final_entry)
            and _content_identity(opened)
            == _content_identity(final)
            == _content_identity(final_entry)
            and _entry_content_identity(initial) == _entry_content_identity(final_entry)
            and (opened.st_nlink, opened.st_ctime_ns)
            == (final.st_nlink, final.st_ctime_ns)
            and final.st_size == observed
        ):
            raise ResultFileRejected("Codex result changed while it was being read.")
        return b"".join(chunks)
    finally:
        os.close(descriptor)


def main(argv: list[str] | None = None) -> int:
    arguments = sys.argv[1:] if argv is None else argv
    if len(arguments) != 2:
        return 64
    path = Path(arguments[0])
    value: bytes | None = None
    error: OSError | ValueError | None = None
    returncode = 0
    try:
        maximum_bytes = int(arguments[1])
        value = read_owned_result(path, maximum_bytes=maximum_bytes)
    except FileNotFoundError as caught:
        error = caught
        returncode = 2
    except (OSError, ValueError) as caught:
        error = caught
        returncode = 3
    try:
        path.unlink(missing_ok=True)
    except OSError as caught:
        error = caught
        returncode = 3
        value = None
    if error is not None:
        print(str(error), file=sys.stderr)
        return returncode
    assert value is not None
    sys.stdout.buffer.write(value)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = ["MAX_RESULT_BYTES", "ResultFileRejected", "read_owned_result"]
