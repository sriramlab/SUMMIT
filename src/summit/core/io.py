"""Writing and reading SUMMIT files safely.

Every file is written to a temporary name in its own directory and renamed into place, so a crash never leaves a partial
file under the final name. Output directories are filled under a staging name and renamed when complete. Every SUMMIT
output carries a header (a JSON object) that says what it is, which command and version made it, and whether it holds
aggregate statistics only (shareable) or values for individual people.
"""
from __future__ import annotations

from contextlib import contextmanager
import datetime as _dt
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import tempfile
from typing import Any, Iterator

import numpy as np

SHAREABLE = "aggregate"
PARTICIPANT_LEVEL = "participant-level"


def _version() -> str:
    try:
        from .. import __version__
        return str(__version__)
    except Exception:  # pragma: no cover - only when the package metadata is missing
        return "unknown"


def make_header(kind: str, schema: int, *, command: str, content: str, **fields: Any) -> dict:
    """The header of a SUMMIT file. ``content`` is ``aggregate`` (shareable) or ``participant-level``."""
    if content not in (SHAREABLE, PARTICIPANT_LEVEL):
        raise ValueError(f"content must be {SHAREABLE!r} or {PARTICIPANT_LEVEL!r}")
    header = {
        "summit_file": kind,
        "schema": int(schema),
        "content": content,
        "summit_version": _version(),
        "command": command,
        "created": _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat(),
    }
    header.update(fields)
    return header


def _sync_directory(path: Path) -> None:
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def atomic_write_bytes(path: str | os.PathLike, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _sync_directory(path.parent)


@contextmanager
def atomic_path(path: str | os.PathLike, *, exclusive: bool = False) -> Iterator[str]:
    """Yield a temporary path next to `path` (same suffix, so writers that add one do not) and move it into place
    when the block ends without error; on error the temporary file is removed and `path` is untouched. With
    exclusive=True an existing `path` is never replaced (FileExistsError)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=path.suffix or ".tmp", dir=path.parent)
    os.close(fd)
    try:
        yield tmp
        if exclusive:
            os.link(tmp, path)
            os.unlink(tmp)
        else:
            os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    _sync_directory(path.parent)


def atomic_write_text(path: str | os.PathLike, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def write_json(path: str | os.PathLike, obj: Any) -> None:
    atomic_write_text(path, json.dumps(obj, indent=1, allow_nan=False, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    raise TypeError(f"cannot write {type(value).__name__} to JSON")


def _reject_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ValueError(f"repeated key {key!r} in JSON")
        out[key] = value
    return out


def _reject_constant(name):
    raise ValueError(f"{name} is not allowed in a SUMMIT JSON file")


def read_json(path: str | os.PathLike) -> Any:
    """Strict JSON: no NaN or Infinity, no repeated keys."""
    with open(path, "rt", encoding="utf-8") as handle:
        return json.load(handle, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)


def loads_json(text: str) -> Any:
    """Strict JSON from a string, with the rules of read_json."""
    return json.loads(text, object_pairs_hook=_reject_duplicates, parse_constant=_reject_constant)


def dumps_json(obj: Any) -> str:
    """Compact strict JSON (no NaN or Infinity), with NumPy scalars and arrays as numbers and lists."""
    return json.dumps(obj, allow_nan=False, default=_json_default, separators=(",", ":"))


def save_array(path: str | os.PathLike, array: np.ndarray) -> None:
    """Atomic .npy write."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as handle:
            np.save(handle, np.asarray(array), allow_pickle=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def sha256_file(path: str | os.PathLike, chunk: int = 1 << 23) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_identity(path: str | os.PathLike) -> dict:
    """Name, size and modification time of an input file (cheap; digests are for small files only)."""
    stat = os.stat(path)
    return {"path": os.path.abspath(path), "bytes": int(stat.st_size),
            "modified": _dt.datetime.fromtimestamp(stat.st_mtime, _dt.timezone.utc).replace(microsecond=0).isoformat()}


@contextmanager
def staged_directory(final: str | os.PathLike, *, overwrite: bool = False) -> Iterator[Path]:
    """Yield a staging directory that becomes ``final`` when the block finishes without error.

    An existing ``final`` is refused unless ``overwrite`` is set; it is then replaced only after the new directory is
    complete.
    """
    final = Path(final)
    if final.exists() and not overwrite:
        raise FileExistsError(f"{final} already exists; pass --overwrite to replace it")
    final.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{final.name}.partial-", dir=final.parent))
    try:
        yield staging
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    old = None
    if final.exists():
        old = final.parent / f".{final.name}.old-{os.getpid()}"
        os.replace(final, old)
    os.replace(staging, final)
    _sync_directory(final.parent)
    if old is not None:
        shutil.rmtree(old, ignore_errors=True)


def host_summary() -> dict:
    try:
        cpus = sorted(os.sched_getaffinity(0))
    except AttributeError:  # pragma: no cover - not Linux
        cpus = list(range(os.cpu_count() or 1))
    return {"host": socket.gethostname(), "cpus_allowed": len(cpus)}
