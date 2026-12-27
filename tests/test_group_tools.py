import sys
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace


def _load_module(name: str, rel_path: str):
    path = Path(__file__).resolve().parents[1] / "nonebot_plugin_moellmchats" / rel_path
    spec = spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


group_tools = _load_module("moellm_group_tools_test", "group_tools.py")
agy_acp = _load_module("moellm_agy_acp_test", "agy_acp.py")


def test_collect_group_tools_scopes_and_dedupes():
    async def dummy_handler(args):
        return {"ok": True, "args": args}

    spec_a = group_tools.GroupToolSpec(
        definition={
            "name": "dev_task_run",
            "description": "Run dev task",
            "inputSchema": {"type": "object", "properties": {}},
        },
        handler=dummy_handler,
        prompt_hint="Use dev_task_run for dev requests.",
    )
    spec_dup = group_tools.GroupToolSpec(
        definition={
            "name": "dev_task_run",
            "description": "Duplicate",
            "inputSchema": {"type": "object", "properties": {}},
        },
        handler=dummy_handler,
    )

    group_tools.register_group_tool_provider(
        "test_provider_a",
        lambda bot, event: [spec_a] if getattr(event, "group_id", None) == 885215108 else [],
        tool_definitions=[spec_a.definition],
    )
    group_tools.register_group_tool_provider(
        "test_provider_dup",
        lambda bot, event: [spec_dup],
        tool_definitions=[spec_dup.definition],
    )
    group_tools.register_group_tool_provider(
        "test_provider_broken",
        lambda bot, event: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    try:
        all_defs = group_tools.collect_all_group_tool_definitions()
        assert [d["name"] for d in all_defs] == ["dev_task_run"]

        allowed_event = SimpleNamespace(group_id=885215108, user_id=2591482572)
        tools = group_tools.collect_group_tools(None, allowed_event)
        assert [t.name for t in tools] == ["dev_task_run"]
        assert tools[0].definition["description"] == "Run dev task"

        other_event = SimpleNamespace(group_id=12345, user_id=2591482572)
        other_tools = group_tools.collect_group_tools(None, other_event)
        assert [t.name for t in other_tools] == ["dev_task_run"]
        assert other_tools[0].definition["description"] == "Duplicate"
    finally:
        group_tools.unregister_group_tool_provider("test_provider_a")
        group_tools.unregister_group_tool_provider("test_provider_dup")
        group_tools.unregister_group_tool_provider("test_provider_broken")


def test_evaluate_permission_request_allows_extra_mcp_tool_only():
    params = {
        "toolCall": {
            "toolName": "call_mcp_tool",
            "rawInput": {
                "ServerName": "qq_context",
                "ToolName": "dev_task_run",
            },
        },
        "options": [
            {"optionId": "allow_once", "kind": "allow_once"},
            {"optionId": "reject_once", "kind": "reject_once"},
        ],
    }
    allowed_default, option_default = agy_acp.evaluate_permission_request(params)
    assert allowed_default is False
    assert option_default == "reject_once"

    allowed_extra, option_extra = agy_acp.evaluate_permission_request(
        params, extra_allowed_tools={"dev_task_run", "mcp_qq_context_dev_task_run"}
    )
    assert allowed_extra is True
    assert option_extra == "allow_once"

    # Denied built-in tools remain denied even if accidentally listed.
    denied_params = {
        "toolCall": {"toolName": "run_command"},
        "options": [
            {"optionId": "allow_once", "kind": "allow_once"},
            {"optionId": "reject_once", "kind": "reject_once"},
        ],
    }
    allowed_denied, _ = agy_acp.evaluate_permission_request(
        denied_params, extra_allowed_tools={"run_command"}
    )
    assert allowed_denied is False
