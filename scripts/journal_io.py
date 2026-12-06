#!/usr/bin/env python3
"""Append-only, tamper-evident JSONL journal.

Each line is a JSON object:

    {"prev": <previous line's hash>, ..., "hash": <sha256(prev + payload)>}

so any edit, deletion, or reordering of a historical line breaks the chain and
is reported by ``read_entries``. Writes take an exclusive ``flock`` and issue a
single ``os.write`` to an ``O_APPEND`` fd, so concurrent framework runs cannot
interleave or tear a line.

``read_entries`` is tolerant by design: malformed lines are counted and skipped
rather than raised, so a corrupted journal never takes down the scorecard.
This module is stdlib-only.
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
from contextlib import contextmanager

try:  # POSIX
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None

GENESIS = "0" * 64


def _canonical(payload: dict) -> bytes:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      default=str).encode("utf-8")


def entry_hash(prev: str, payload: dict) -> str:
    h = hashlib.sha256()
    h.update(prev.encode("utf-8"))
    h.update(_canonical(payload))
    return h.hexdigest()


@contextmanager
def _locked(path: pathlib.Path):
    lock_path = str(path) + ".lock"
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        if fcntl is not None:
            fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        try:
            if fcntl is not None:
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


def _last_hash(path: pathlib.Path) -> str:
    """Hash of the last valid line, or GENESIS if the journal is empty/corrupt."""
    try:
        with open(path, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            size = fh.tell()
            if size == 0:
                return GENESIS
            back = min(size, 256 * 1024)
            fh.seek(size - back)
            data = fh.read()
    except FileNotFoundError:
        return GENESIS
    for raw in reversed(data.split(b"\n")):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
        if isinstance(rec, dict) and isinstance(rec.get("hash"), str):
            return rec["hash"]
    return GENESIS


def append_entry(path, payload: dict) -> dict:
    """Atomically append ``payload`` as the next chained line. Returns the record."""
    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _locked(path):
        prev = _last_hash(path)
        record = {"prev": prev}
        record.update(payload)
        record["hash"] = entry_hash(prev, payload)
        line = (json.dumps(record, sort_keys=True, default=str) + "\n").encode("utf-8")
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line)
            os.fsync(fd)
        finally:
            os.close(fd)
    return record


def read_entries(path) -> tuple[list[dict], list[str]]:
    """Return (entries, issues). Malformed lines are skipped and labelled."""
    path = pathlib.Path(path)
    entries: list[dict] = []
    issues: list[str] = []
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except FileNotFoundError:
        return entries, [f"{path.name}: journal missing"]
    expected_prev = GENESIS
    for lineno, raw in enumerate(text.splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw)
        except json.JSONDecodeError:
            issues.append(f"line {lineno}: malformed JSON (skipped)")
            continue
        if not isinstance(rec, dict) or not isinstance(rec.get("hash"), str):
            issues.append(f"line {lineno}: missing hash (skipped)")
            continue
        stored = rec.pop("hash")
        claimed_prev = rec.pop("prev", None)
        if claimed_prev != expected_prev:
            issues.append(f"line {lineno}: chain break (prev "
                          f"{str(claimed_prev)[:8]} != {expected_prev[:8]})")
        if entry_hash(claimed_prev or "", rec) != stored:
            issues.append(f"line {lineno}: hash mismatch (tampered or corrupt)")
        expected_prev = stored
        entries.append(rec)
    return entries, issues


def repo_journal_path(repo_root, name: str) -> pathlib.Path:
    """Repo-relative journal path: <root>/reports/journal/<name>."""
    return pathlib.Path(repo_root) / "reports" / "journal" / name
