"""Optional scoped MCP tools supplied by other NoneBot plugins.

Providers inspect `(bot, event)` synchronously and return tool specifications
only for authorized scopes (e.g. specific groups or users). The chat plugin
exposes those tools on the turn's `qq_context` MCP server and dispatches calls
to their async handlers.
"""
from __future__ import annotations

from dataclasses import dataclass
import logging
from typing import Any, Awaitable, Callable

GroupToolHandler = Callable[[dict[str, Any]], Awaitable[Any]]


@dataclass(frozen=True)
class GroupToolSpec:
    definition: dict[str, Any]
    handler: GroupToolHandler
    prompt_hint: str = ""

    @property
    def name(self) -> str:
        return str(self.definition.get("name") or "").strip()


GroupToolProvider = Callable[[Any, Any], list[GroupToolSpec] | None]

_providers: dict[str, GroupToolProvider] = {}
_tool_definitions: dict[str, list[dict[str, Any]]] = {}
_logger = logging.getLogger(__name__)


def register_group_tool_provider(
    name: str,
    provider: GroupToolProvider,
    *,
    tool_definitions: list[dict[str, Any]] | None = None,
) -> None:
    """Register or replace a named tool provider (safe on plugin reload)."""
    _providers[name] = provider
    if tool_definitions is not None:
        _tool_definitions[name] = [
            dict(d) for d in tool_definitions if isinstance(d, dict) and d.get("name")
        ]
    else:
        _tool_definitions.pop(name, None)


def unregister_group_tool_provider(name: str) -> None:
    """Remove a named tool provider if present."""
    _providers.pop(name, None)
    _tool_definitions.pop(name, None)


def collect_all_group_tool_definitions() -> list[dict[str, Any]]:
    """Return all statically declared group tool definitions for MCP discovery."""
    defs: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for provider_defs in tuple(_tool_definitions.values()):
        for item in provider_defs:
            tool_name = str(item.get("name") or "").strip()
            if not tool_name or tool_name in seen_names:
                continue
            seen_names.add(tool_name)
            defs.append(item)
    return defs


def collect_group_tools(bot: Any, event: Any) -> list[GroupToolSpec]:
    """Collect scoped tools without allowing a broken provider to break chat."""
    specs: list[GroupToolSpec] = []
    seen_names: set[str] = set()
    for provider_name, provider in tuple(_providers.items()):
        try:
            provided = provider(bot, event)
        except Exception:
            _logger.exception("Group tool provider %s failed", provider_name)
            continue
        if not provided:
            continue
        for spec in provided:
            if not isinstance(spec, GroupToolSpec) or not spec.name:
                continue
            if spec.name in seen_names:
                _logger.warning("Duplicate group tool name ignored: %s", spec.name)
                continue
            seen_names.add(spec.name)
            specs.append(spec)
    return specs
