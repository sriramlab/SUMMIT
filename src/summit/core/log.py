"""One log per command run: lines on standard error and in ``PREFIX.log``, and a ``PREFIX.run.json`` record.

Log lines must hold counts, model quantities and file names only, never identifiers or values of individual people.
"""
from __future__ import annotations

import datetime as _dt
import os
from pathlib import Path
import sys
import time
from typing import Any, Sequence

from . import io as _io


class RunLog:
    def __init__(self, prefix: str | os.PathLike | None, *, command: str, argv: Sequence[str] = (),
                 quiet: bool = False) -> None:
        self.prefix = None if prefix is None else Path(prefix)
        self.command = command
        self.argv = list(argv)
        self.quiet = quiet
        self.start = time.perf_counter()
        self.started = _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat()
        self.record: dict[str, Any] = {}
        self.timings: dict[str, float] = {}
        self.warnings: list[str] = []
        self._handle = None
        if self.prefix is not None:
            self.prefix.parent.mkdir(parents=True, exist_ok=True)
            self._handle = open(f"{self.prefix}.log", "wt", encoding="utf-8")
        words = list(self.argv or [])
        if words[:1] == [command]:      # argv as recorded in headers starts with the command
            words = words[1:]
        self.info(f"summit {command}" + (" " + " ".join(words) if words else ""))

    def _emit(self, text: str) -> None:
        elapsed = time.perf_counter() - self.start
        line = f"[{elapsed:8.1f}s] {text}"
        if not self.quiet:
            print(line, file=sys.stderr, flush=True)
        if self._handle is not None:
            self._handle.write(line + "\n")
            self._handle.flush()

    def info(self, text: str) -> None:
        self._emit(text)

    def warn(self, text: str) -> None:
        self.warnings.append(text)
        self._emit(f"warning: {text}")

    def time(self, name: str, seconds: float) -> None:
        self.timings[name] = self.timings.get(name, 0.0) + float(seconds)

    def close(self, status: str = "done", **fields: Any) -> None:
        total = time.perf_counter() - self.start
        self.info(f"{status} in {total:.1f} s")
        if self._handle is not None:
            self._handle.close()
            self._handle = None
        if self.prefix is not None:
            record = {
                "command": self.command,
                "argv": self.argv,
                "status": status,
                "started": self.started,
                "seconds": round(total, 3),
                "summit_version": _io._version(),
                **_io.host_summary(),
                "timings": {k: round(v, 3) for k, v in self.timings.items()},
                "warnings": self.warnings,
                **self.record,
                **fields,
            }
            _io.write_json(f"{self.prefix}.run.json", record)

    def __enter__(self) -> "RunLog":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self._handle is None and self.prefix is None:
            return
        if exc_type is None:
            self.close("done")
        else:
            self.close("failed", error=f"{exc_type.__name__}: {exc}")
