"""Fine-mapping of a region (summit finemap)."""
from __future__ import annotations

from ..registry import EXPERIMENTAL, command, route

command("finemap", "the variants behind the associations of a region", rank=5, handler="summit.commands.finemap:main")
route("finemap", "", status=EXPERIMENTAL,
      note="sum of single effects on a polygenic background; evaluated in simulations only")
