"""Entry-point plugin discovery and extension installation."""

from __future__ import annotations

import importlib.metadata
import re
import subprocess
import sys
from dataclasses import dataclass
from typing import Any

from cyra.exceptions import PluginError

PLUGIN_GROUPS = (
    "cyra.providers",
    "cyra.memory",
    "cyra.caches",
    "cyra.guards",
)
_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{1,62}$")


@dataclass(frozen=True)
class PluginInfo:
    """Discovered entry-point plugin."""

    name: str
    group: str
    value: str
    distribution: str | None


class PluginManager:
    """Discover and load plugins through standard Python entry points."""

    def discover(self) -> list[PluginInfo]:
        """Return installed Cyra extensions without importing them."""
        discovered: list[PluginInfo] = []
        entry_points = importlib.metadata.entry_points()
        for group in PLUGIN_GROUPS:
            for item in entry_points.select(group=group):
                distribution = item.dist.name if item.dist is not None else None
                discovered.append(
                    PluginInfo(
                        name=item.name,
                        group=group,
                        value=item.value,
                        distribution=distribution,
                    )
                )
        return sorted(discovered, key=lambda item: (item.group, item.name))

    def load(self, group: str, name: str) -> Any:
        """Load one plugin object."""
        if group not in PLUGIN_GROUPS:
            raise PluginError(f"Unknown plugin group {group!r}")
        matches = [
            item
            for item in importlib.metadata.entry_points().select(group=group)
            if item.name == name
        ]
        if not matches:
            raise PluginError(f"Plugin {group}:{name} is not installed")
        try:
            return matches[0].load()
        except (ImportError, AttributeError, TypeError) as exc:
            raise PluginError(f"Could not load plugin {group}:{name}: {exc}") from exc

    def install(self, name: str, *, dry_run: bool = False) -> list[str]:
        """Install a community extension named ``cyra-<name>`` using pip."""
        normalized = name.removeprefix("cyra-")
        if not _NAME.fullmatch(normalized):
            raise PluginError(
                "Plugin names may contain lowercase letters, numbers, and hyphens only"
            )
        command = [sys.executable, "-m", "pip", "install", f"cyra-{normalized}"]
        if not dry_run:
            try:
                subprocess.run(command, check=True)
            except subprocess.CalledProcessError as exc:
                raise PluginError(f"pip failed with exit code {exc.returncode}") from exc
        return command
