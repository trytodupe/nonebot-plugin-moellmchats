from __future__ import annotations

import asyncio
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace


def _ensure_onebot_stub():
    if "nonebot.adapters.onebot.v11" in sys.modules:
        v11 = sys.modules["nonebot.adapters.onebot.v11"]
        if hasattr(v11, "Message") and hasattr(v11, "MessageSegment"):
            return v11.Message, v11.MessageSegment

    class FakeSegment:
        def __init__(self, seg_type: str, data: dict | None = None):
            self.type = seg_type
            self.data = dict(data or {})

        @classmethod
        def text(cls, content: str):
            return cls("text", {"text": content})

    class FakeMessage(list):
        def __init__(self, items=None):
            if isinstance(items, str):
                super().__init__([FakeSegment.text(items)] if items else [])
            elif items is None:
                super().__init__([])
            else:
                super().__init__(items)

    nonebot_mod = sys.modules.setdefault("nonebot", ModuleType("nonebot"))
    if not hasattr(nonebot_mod, "log"):
        log_mod = ModuleType("nonebot.log")
        log_mod.logger = SimpleNamespace(warning=lambda *a, **k: None)
        sys.modules["nonebot.log"] = log_mod
        nonebot_mod.log = log_mod

    adapters = sys.modules.setdefault("nonebot.adapters", ModuleType("nonebot.adapters"))
    onebot = sys.modules.setdefault("nonebot.adapters.onebot", ModuleType("nonebot.adapters.onebot"))
    v11 = ModuleType("nonebot.adapters.onebot.v11")
    v11.Message = FakeMessage
    v11.MessageSegment = FakeSegment
    sys.modules["nonebot.adapters.onebot.v11"] = v11
    adapters.onebot = onebot
    onebot.v11 = v11
    nonebot_mod.adapters = adapters
    return FakeMessage, FakeSegment


Message, MessageSegment = _ensure_onebot_stub()


def _load_utils():
    path = Path(__file__).resolve().parents[1] / "nonebot_plugin_moellmchats" / "utils.py"
    spec = spec_from_file_location("moellm_utils_forward_test", path)
    assert spec is not None and spec.loader is not None
    mod = module_from_spec(spec)
    sys.modules["moellm_utils_forward_test"] = mod
    spec.loader.exec_module(mod)
    return mod


utils = _load_utils()


class FakeBot:
    self_id = "10000"

    def __init__(self, forwards: dict[str, dict], messages: dict[int, dict] | None = None):
        self.forwards = forwards
        self.messages = messages or {}
        self.calls: list[tuple[str, dict]] = []

    async def call_api(self, api: str, **kwargs):
        self.calls.append((api, kwargs))
        if api == "get_forward_msg":
            fid = str(kwargs["id"])
            if fid not in self.forwards:
                raise RuntimeError(f"missing forward {fid}")
            return self.forwards[fid]
        raise RuntimeError(f"unexpected api {api}")

    async def get_msg(self, message_id: int):
        return self.messages[message_id]


def test_format_message_expands_nested_forward_and_images():
    bot = FakeBot(
        forwards={
            "outer-1": {
                "messages": [
                    {
                        "sender": {"card": "Alice"},
                        "message": [
                            {"type": "text", "data": {"text": "看这个记录"}},
                            {"type": "image", "data": {"url": "https://img.example/1.png"}},
                        ],
                    },
                    {
                        "sender": {"nickname": "Bob"},
                        "message": [
                            {"type": "forward", "data": {"id": "inner-2"}},
                        ],
                    },
                ]
            },
            "inner-2": {
                "messages": [
                    {
                        "type": "node",
                        "data": {
                            "nickname": "Carol",
                            "content": [
                                {"type": "text", "data": {"text": "内层消息"}},
                                {"type": "image", "data": {"url": "https://img.example/2.png"}},
                            ],
                        },
                    }
                ]
            },
        }
    )
    event = SimpleNamespace(
        group_id=885215108,
        user_id=2591482572,
        sender=SimpleNamespace(card="Tester", nickname="Tester"),
        reply=SimpleNamespace(
            message_id=555,
            sender=SimpleNamespace(card="Alice", nickname="Alice"),
            message=Message([MessageSegment("forward", {"id": "outer-1"})]),
        ),
        original_message=Message([MessageSegment.text("总结一下")]),
    )

    result = asyncio.run(utils.format_message(event, bot))
    joined = "".join(result["text"])
    assert "[合并转发聊天记录]" in joined
    assert "- Alice: 看这个记录[图片]" in joined
    assert "- Carol: 内层消息[图片]" in joined
    assert "总结一下" in joined
    assert [img["source_url"] for img in result["images"]] == [
        "https://img.example/1.png",
        "https://img.example/2.png",
    ]


def test_format_message_handles_depth_limit_and_cycle():
    bot = FakeBot(
        forwards={
            "cycle-1": {
                "messages": [
                    {
                        "sender": {"nickname": "Looper"},
                        "message": [{"type": "forward", "data": {"id": "cycle-1"}}],
                    }
                ]
            },
            "d0": {
                "messages": [
                    {"sender": {"nickname": "L0"}, "message": [{"type": "forward", "data": {"id": "d1"}}]}
                ]
            },
            "d1": {
                "messages": [
                    {"sender": {"nickname": "L1"}, "message": [{"type": "forward", "data": {"id": "d2"}}]}
                ]
            },
            "d2": {
                "messages": [
                    {"sender": {"nickname": "L2"}, "message": [{"type": "forward", "data": {"id": "d3"}}]}
                ]
            },
            "d3": {
                "messages": [
                    {"sender": {"nickname": "L3"}, "message": [{"type": "text", "data": {"text": "too deep"}}]}
                ]
            },
        }
    )

    cycle_event = SimpleNamespace(
        group_id=1,
        user_id=2,
        sender=SimpleNamespace(card="", nickname="U"),
        reply=None,
        original_message=Message([MessageSegment("forward", {"id": "cycle-1"})]),
    )
    cycle_res = asyncio.run(utils.format_message(cycle_event, bot))
    assert "重复嵌套聊天记录已省略" in "".join(cycle_res["text"])

    deep_event = SimpleNamespace(
        group_id=1,
        user_id=2,
        sender=SimpleNamespace(card="", nickname="U"),
        reply=None,
        original_message=Message([MessageSegment("forward", {"id": "d0"})]),
    )
    deep_res = asyncio.run(utils.format_message(deep_event, bot))
    deep_text = "".join(deep_res["text"])
    assert "嵌套聊天记录超过深度限制" in deep_text
    assert "too deep" not in deep_text


def test_format_message_reply_fallback_fetches_forward_id_via_get_msg():
    bot = FakeBot(
        forwards={
            "fetched-1": {
                "messages": [
                    {
                        "sender": {"nickname": "Dave"},
                        "message": [{"type": "text", "data": {"text": "通过get_msg拿到的转发"}}],
                    }
                ]
            }
        },
        messages={
            777: {
                "message": [{"type": "forward", "data": {"id": "fetched-1"}}],
            }
        },
    )
    event = SimpleNamespace(
        group_id=885215108,
        user_id=2591482572,
        sender=SimpleNamespace(card="Tester", nickname="Tester"),
        reply=SimpleNamespace(
            message_id=777,
            sender=SimpleNamespace(card="Dave", nickname="Dave"),
            message=Message([MessageSegment("forward", {})]),
        ),
        original_message=Message([MessageSegment.text("看看")]),
    )
    res = asyncio.run(utils.format_message(event, bot))
    assert "通过get_msg拿到的转发" in "".join(res["text"])
