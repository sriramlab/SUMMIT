"""The declarations behind ``summit COMMAND [KEYWORD ...]``: commands, keywords, routes and refusals.

A route is what one command runs for one set of keywords: its steps, and the status of the combination (validated or
experimental). Each feature declares its commands, keywords and routes in its own module of ``summit.commands.routes``;
this module only collects them, so adding a feature adds one module and edits none. Route modules import no numerical
code (their builders import what they need when they run), so loading them costs little at start-up.

The registry does not compose engines: ``dominance gxe`` needs an engine that fits both, and until one exists the
combination is refused, with the reason when a refusal is declared and with the nearest routes otherwise.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib
import os
import pkgutil
from typing import Iterable, Sequence

from ..core import cli as core_cli
from ..core.cli import EXPERIMENTAL, REFUSED, VALIDATED, CommandError

__all__ = ["Command", "Keyword", "Route", "Refusal", "command", "keyword", "route", "refuse", "commands", "keywords",
           "routes", "find", "steps", "status", "canonical", "split_keywords", "parse", "read_spec", "unavailable",
           "VALIDATED", "EXPERIMENTAL", "REFUSED"]

NOT_AVAILABLE = "not available"


@dataclass(frozen=True)
class Command:
    """A top-level command. ``handler`` is "module:function" taking the arguments after the command; None runs the
    shared front end (summit.commands.translate). ``legacy_words`` are first words of an older form that keeps its own
    parser (summit pgs fit ...)."""
    name: str
    summary: str
    rank: int
    handler: str | None = None
    legacy_words: frozenset = frozenset()

    def is_legacy(self, tokens: Sequence[str]) -> bool:
        return bool(tokens) and tokens[0] in self.legacy_words

    def run(self, argv: Sequence[str]) -> int:
        if self.handler is None:
            from .translate import main
            return main(self.name, list(argv))
        module, _, function = self.handler.partition(":")
        return getattr(importlib.import_module(module), function)(list(argv))


@dataclass(frozen=True)
class Keyword:
    """A model component named on the command line. A keyword that ``requires`` another is refused without it
    (with ``requires_message``, where {command} is the command), and is dropped from the key when ``absorbed``
    (nxe is always part of gxe)."""
    name: str
    summary: str
    rank: int
    requires: str | None = None
    requires_message: str = ""
    absorbed: bool = False


@dataclass(frozen=True)
class Route:
    """What ``summit COMMAND KEYWORDS`` runs. ``steps`` maps step names ("" for the default) to steps; it is empty
    when the command parses this combination itself (summit sumstats, summit report FILE). ``default`` is the step run
    when no --step is given and there is no "" step (``default_note`` says what it does in the help)."""
    command: str
    keywords: tuple[str, ...]
    steps: dict = field(default_factory=dict)
    status: str = VALIDATED
    note: str = ""
    default: object = None
    default_note: str = ""


@dataclass(frozen=True)
class Refusal:
    """Keywords that cannot be combined, with the reason; ``commands`` empty means every command."""
    keywords: frozenset
    reason: str
    commands: tuple[str, ...] = ()

    def applies(self, command: str, keywords: Iterable[str]) -> bool:
        return self.keywords <= set(keywords) and (not self.commands or command in self.commands)


_COMMANDS: dict[str, Command] = {}
_KEYWORDS: dict[str, Keyword] = {}
_ROUTES: dict[tuple[str, tuple[str, ...]], Route] = {}
_REFUSALS: list[Refusal] = []
_LOADED = False


def _key(words: str | Iterable[str]) -> tuple[str, ...]:
    if isinstance(words, str):
        words = words.split()
    return tuple(sorted(words))


# ------------------------------------------------------------------------------------------------- declaring
def command(name: str, summary: str, *, rank: int, handler: str | None = None,
            legacy_words: Iterable[str] = ()) -> Command:
    if name in _COMMANDS:
        raise ValueError(f"command {name!r} is declared twice")
    _COMMANDS[name] = Command(name, summary, rank, handler, frozenset(legacy_words))
    return _COMMANDS[name]


def keyword(name: str, summary: str, *, rank: int, requires: str | None = None, requires_message: str = "",
            absorbed: bool = False) -> Keyword:
    if name in _KEYWORDS:
        raise ValueError(f"keyword {name!r} is declared twice")
    _KEYWORDS[name] = Keyword(name, summary, rank, requires, requires_message, absorbed)
    return _KEYWORDS[name]


def route(command_name: str, words: str | Iterable[str], steps: dict | None = None, *, status: str, note: str,
          default=None, default_note: str = "") -> Route:
    """Declare what ``summit COMMAND WORDS`` runs (``words``: "gxe", "binary gxe", or "" for none)."""
    if status not in (VALIDATED, EXPERIMENTAL):
        raise ValueError(f"route status must be {VALIDATED!r} or {EXPERIMENTAL!r}; declare refusals with refuse()")
    key = (command_name, _key(words))
    if key in _ROUTES:
        raise ValueError(f"route summit {command_name} {' '.join(key[1])} is declared twice")
    for name, step in (steps or {}).items():
        if getattr(step, "split", "") and getattr(step, "merge", None) is None:
            raise ValueError(f"step {name or '(default)'} of summit {command_name} {' '.join(key[1])} splits its work "
                             "but declares no merge")
    _ROUTES[key] = Route(command_name, key[1], dict(steps or {}), status, note, default, default_note)
    return _ROUTES[key]


def refuse(words: str | Iterable[str], reason: str, *, commands: Iterable[str] = ()) -> Refusal:
    refusal = Refusal(frozenset(_key(words)), reason, tuple(commands))
    _REFUSALS.append(refusal)
    return refusal


def _load() -> None:
    """Import every module of summit.commands.routes once (they declare as they are imported)."""
    global _LOADED
    if _LOADED:
        return
    _LOADED = True
    from . import routes as package
    for info in sorted(pkgutil.iter_modules(package.__path__), key=lambda m: m.name):
        if not info.name.startswith("_"):
            importlib.import_module(f"{package.__name__}.{info.name}")
    for name, kw in _KEYWORDS.items():
        if kw.requires is not None and kw.requires not in _KEYWORDS:
            raise ValueError(f"keyword {name!r} requires {kw.requires!r}, which is not declared")
    for (cmd, words), _ in _ROUTES.items():
        unknown = [w for w in words if w not in _KEYWORDS]
        if cmd not in _COMMANDS or unknown:
            raise ValueError(f"route summit {cmd} {' '.join(words)} names an undeclared command or keyword")


# --------------------------------------------------------------------------------------------------- reading
def commands() -> dict[str, Command]:
    """Declared commands in the order of their rank."""
    _load()
    return {c.name: c for c in sorted(_COMMANDS.values(), key=lambda c: c.rank)}


def keywords() -> tuple[str, ...]:
    """Declared keyword names in the order of their rank."""
    _load()
    return tuple(k.name for k in sorted(_KEYWORDS.values(), key=lambda k: k.rank))


def routes(command_name: str | None = None) -> dict[tuple[str, tuple[str, ...]], Route]:
    """Routes in a stable order: by command, then fewer keywords first, then by keyword rank."""
    _load()
    rank = {name: kw.rank for name, kw in _KEYWORDS.items()}
    order = {name: c.rank for name, c in _COMMANDS.items()}
    keys = sorted((k for k in _ROUTES if command_name is None or k[0] == command_name),
                  key=lambda k: (order[k[0]], len(k[1]), sorted(rank[w] for w in k[1])))
    return {k: _ROUTES[k] for k in keys}


def find(command_name: str, words: Iterable[str]) -> Route | None:
    _load()
    return _ROUTES.get((command_name, _key(words)))


def steps(command_name: str, words: Iterable[str]) -> dict:
    """The steps of a route; empty when there is none, or when the command parses the combination itself."""
    _load()
    found = _ROUTES.get((command_name, _key(words)))
    return dict(found.steps) if found else {}


def status(command_name: str, words: Iterable[str]) -> tuple[str, str]:
    """(status, note) of a combination: the route's, the reason of a declared refusal, or not available."""
    _load()
    key = _key(words)
    found = _ROUTES.get((command_name, key))
    if found is not None:
        return found.status, found.note
    for refusal in _REFUSALS:
        if refusal.applies(command_name, key):
            return REFUSED, refusal.reason
    return REFUSED, NOT_AVAILABLE


def route_status(command_name: str, keywords: Sequence[str] = ()) -> str | None:
    """Status (validated or experimental) of the route that makes an output, for the header of a file an engine
    writes; None when the route is refused or unknown."""
    try:
        state = status(command_name, canonical(command_name, list(keywords)))[0]
    except CommandError:
        return None
    return state if state in (VALIDATED, EXPERIMENTAL) else None


def canonical(command_name: str, words: Sequence[str]) -> tuple[str, ...]:
    """The route key of the keywords as typed: keywords that need another are refused without it, absorbed ones
    are dropped (gxe always includes nxe), and the rest are sorted."""
    _load()
    words = list(words)
    for word in list(words):
        kw = _KEYWORDS[word]
        if kw.requires is not None and kw.requires not in words:
            raise CommandError(kw.requires_message.format(command=command_name) or
                               f"summit {command_name} {word} needs the keyword {kw.requires}")
    return _key(w for w in words if not (_KEYWORDS[w].absorbed and _KEYWORDS[w].requires in words))


def unavailable(command_name: str, words: Sequence[str]) -> str:
    """Why ``summit COMMAND WORDS`` cannot run, and the nearest combinations that can."""
    state, note = status(command_name, words)
    label = f"summit {command_name} {' '.join(words)}".rstrip()
    if state == REFUSED and note != NOT_AVAILABLE:
        return f"{label}: {note}"
    offered = [k for (c, k), r in routes(command_name).items()]
    have = set(words)
    near = sorted((k for k in offered if k and set(k) < have), key=len, reverse=True)
    listing = lambda ks: "; ".join(" ".join(k) or "(no keyword)" for k in ks)
    text = f"{label} is not available; keywords of summit {command_name}: {listing(offered)}"
    if near and len(have) > 1:
        text += f" (with fewer keywords: {listing(near)})"
    return text


# ------------------------------------------------------------------------------- the command line and specs
def split_keywords(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Leading tokens that are keywords, and the rest of the command line."""
    vocabulary = keywords()
    tokens = list(argv)
    found: list[str] = []
    while tokens and not tokens[0].startswith("-"):
        word = tokens[0]
        if word not in vocabulary:
            if os.path.exists(word) or "/" in word or "." in word:
                break  # a file argument (summit report gxe FILE)
            raise CommandError(f"unknown keyword {word!r}; keywords are {', '.join(vocabulary)}")
        if word in found:
            raise CommandError(f"keyword {word!r} is given twice")
        found.append(tokens.pop(0))
    return found, tokens


def read_spec(path: str | os.PathLike, command_name: str) -> tuple[list[str], dict]:
    return core_cli.read_spec(path, command_name, keywords())


def parse(parser, command_name: str, argv: Sequence[str]):
    """Keywords and options of a command line; values from --spec fill what the command line leaves out."""
    return core_cli.parse(parser, command_name, argv, split_keywords, keywords())


def __getattr__(name: str):
    """Views kept for code written against the tables of earlier versions."""
    if name == "KEYWORDS":
        return keywords()
    if name == "STATUS":
        table = {k: (r.status, r.note) for k, r in routes().items()}
        for refusal in _REFUSALS:
            for cmd in refusal.commands or tuple(commands()):
                table.setdefault((cmd, tuple(sorted(refusal.keywords))), (REFUSED, refusal.reason))
        return table
    if name == "ROUTES":
        return {k: dict(r.steps) for k, r in routes().items() if r.steps}
    if name == "LEGACY_FIRST_WORDS":
        return {c.name: set(c.legacy_words) for c in commands().values() if c.legacy_words}
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
