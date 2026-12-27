from __future__ import annotations

from typing import Any

from nonebot.adapters.onebot.v11 import Message, MessageSegment
from nonebot.log import logger

MAX_FORWARD_DEPTH = 3
MAX_FORWARD_NODES = 60


def _normalize_segments(raw_message: Any) -> list[MessageSegment]:
    if raw_message is None:
        return []
    if isinstance(raw_message, Message):
        return list(raw_message)
    if isinstance(raw_message, str):
        return list(Message(raw_message)) if raw_message else []
    if isinstance(raw_message, list):
        result: list[MessageSegment] = []
        for item in raw_message:
            if isinstance(item, MessageSegment):
                result.append(item)
            elif isinstance(item, dict) and item.get("type"):
                data = item.get("data")
                result.append(
                    MessageSegment(
                        str(item["type"]),
                        dict(data) if isinstance(data, dict) else {},
                    )
                )
        return result
    return []


def _unpack_forward_nodes(result: Any) -> list[dict[str, Any]]:
    if isinstance(result, dict):
        nodes = result.get("messages")
        if nodes is None:
            nodes = result.get("message")
    else:
        nodes = result
    if not isinstance(nodes, list):
        return []
    return [item for item in nodes if isinstance(item, dict)]


def _extract_node_sender_and_segments(node: dict[str, Any]) -> tuple[str, list[MessageSegment]]:
    if node.get("type") == "node" and isinstance(node.get("data"), dict):
        data = node["data"]
        sender_name = str(
            data.get("nickname")
            or data.get("name")
            or data.get("user_id")
            or data.get("uin")
            or "未知用户"
        )
        raw_content = data.get("content") if "content" in data else data.get("message")
        return sender_name, _normalize_segments(raw_content)

    sender = node.get("sender") if isinstance(node.get("sender"), dict) else {}
    sender_name = str(
        sender.get("card")
        or sender.get("nickname")
        or node.get("nickname")
        or node.get("user_id")
        or "未知用户"
    )
    raw_content = node.get("message") if "message" in node else node.get("content")
    return sender_name, _normalize_segments(raw_content)


async def _format_forward_nodes(
    nodes: list[dict[str, Any]],
    bot,
    group_id,
    user_refs: list[dict[str, Any]],
    image_urls: list[dict[str, Any]],
    *,
    depth: int,
    seen_ids: set[str],
    node_budget: list[int],
) -> str:
    indent = "  " * depth
    lines: list[str] = [f"{indent}[合并转发聊天记录]"]
    truncated = False
    for node in nodes:
        if node_budget[0] <= 0:
            truncated = True
            break
        node_budget[0] -= 1
        sender_name, node_segments = _extract_node_sender_and_segments(node)
        parts = await _format_segments(
            node_segments,
            bot,
            group_id,
            user_refs,
            image_urls,
            forward_depth=depth + 1,
            seen_forward_ids=seen_ids,
            forward_node_budget=node_budget,
        )
        content = "".join(parts).strip() or "[空消息]"
        if "\n" in content:
            indented_content = "\n".join(
                f"{indent}  {line}" if line else "" for line in content.splitlines()
            )
            lines.append(f"{indent}- {sender_name}:\n{indented_content}")
        else:
            lines.append(f"{indent}- {sender_name}: {content}")
    if truncated:
        lines.append(f"{indent}- [其余合并转发消息已省略]")
    lines.append(f"{indent}[/合并转发聊天记录]")
    return "\n".join(lines)


async def _format_forward_segment(
    data: dict[str, Any],
    bot,
    group_id,
    user_refs: list[dict[str, Any]],
    image_urls: list[dict[str, Any]],
    *,
    depth: int,
    seen_ids: set[str],
    node_budget: list[int],
) -> str:
    if depth >= MAX_FORWARD_DEPTH:
        return "[嵌套聊天记录超过深度限制]"

    inline_content = data.get("content")
    nodes: list[dict[str, Any]] = []
    if isinstance(inline_content, list) and inline_content:
        nodes = [item for item in inline_content if isinstance(item, dict)]

    forward_id = str(data.get("id") or data.get("resid") or "").strip()
    if not nodes:
        if not forward_id:
            return "[合并转发聊天记录]"
        if forward_id in seen_ids:
            return "[重复嵌套聊天记录已省略]"
        seen_ids.add(forward_id)
        try:
            result = await bot.call_api("get_forward_msg", id=forward_id)
            nodes = _unpack_forward_nodes(result)
        except Exception:
            logger.warning(f"获取合并转发聊天记录失败: id={forward_id}")
            return "[合并转发聊天记录获取失败]"

    if not nodes:
        return "[空合并转发聊天记录]"

    return await _format_forward_nodes(
        nodes,
        bot,
        group_id,
        user_refs,
        image_urls,
        depth=depth,
        seen_ids=seen_ids,
        node_budget=node_budget,
    )


async def _format_segments(
    segments,
    bot,
    group_id,
    user_refs,
    image_urls,
    *,
    forward_depth: int = 0,
    seen_forward_ids: set[str] | None = None,
    forward_node_budget: list[int] | None = None,
):
    seen_ids = seen_forward_ids if seen_forward_ids is not None else set()
    budget = (
        forward_node_budget
        if forward_node_budget is not None
        else [MAX_FORWARD_NODES]
    )
    known_urls = {img["source_url"] for img in image_urls if img.get("source_url")}
    text = []
    for segment in segments:
        data = segment.data
        if segment.type == "text":
            if plain := data.get("text"):
                text.append(plain)
        elif segment.type == "at":
            qq = str(data.get("qq", ""))
            if qq == str(bot.self_id):
                text.append("@你（机器人）")
            elif qq == "all":
                text.append("@全体成员")
            elif qq:
                name = await get_member_name(group_id, qq, bot) if group_id else qq
                ref = f"mentioned_user_{len(user_refs)}"
                user_refs.append({"ref": ref, "display_name": name, "relation": "mentioned_user", "user_id": qq})
                text.append(f"{name}({ref})")
        elif segment.type == "image":
            text.append("[图片]")
            if (url := data.get("url")) and url not in known_urls:
                image_urls.append({"source_url": url})
                known_urls.add(url)
        elif segment.type == "face":
            text.append(f"[QQ表情:{data.get('id', '?')}]")
        elif segment.type == "markdown":
            if content := data.get("content"):
                text.append(f"[Markdown: {content}]")
        elif segment.type == "reply":
            text.append(f"[引用消息 ID: {data.get('id', '?')}]")
        elif segment.type == "forward":
            formatted_forward = await _format_forward_segment(
                data,
                bot,
                group_id,
                user_refs,
                image_urls,
                depth=forward_depth,
                seen_ids=seen_ids,
                node_budget=budget,
            )
            if formatted_forward:
                text.append(formatted_forward)
                known_urls = {
                    img["source_url"] for img in image_urls if img.get("source_url")
                }
    return text


async def format_message(event, bot) -> dict:
    image_urls = []
    group_id = getattr(event, "group_id", None)
    sender_name = event.sender.card or event.sender.nickname or str(event.user_id)
    user_refs = [{
        "ref": "current_user",
        "display_name": str(sender_name),
        "relation": "current_speaker",
        "user_id": str(event.user_id),
    }]
    text_message = []
    reply_text = ""
    if reply := event.reply:
        quoted = list(reply.message)
        needs_get_msg = (
            not quoted
            or any(segment.type == "image" and not segment.data.get("url") for segment in quoted)
            or any(
                segment.type == "forward"
                and not segment.data.get("id")
                and not segment.data.get("resid")
                and not segment.data.get("content")
                for segment in quoted
            )
        )
        if needs_get_msg:
            try:
                result = await bot.get_msg(message_id=reply.message_id)
                fetched_segments = _normalize_segments(result.get("message") if isinstance(result, dict) else None)
                if fetched_segments:
                    quoted = fetched_segments
            except Exception:
                logger.warning("获取回复消息详情失败")

        reply_text = "".join(await _format_segments(quoted, bot, group_id, user_refs, image_urls)).strip()
        text_message.append(f"[回复 {reply.sender.card or reply.sender.nickname} 的消息 [{reply_text}]]")

    # Original segments retain mentions that OneBot consumes while determining routing.
    segments = [segment for segment in event.original_message if not event.reply or segment.type != "reply"]
    text_message.extend(await _format_segments(segments, bot, group_id, user_refs, image_urls))
    return {"text": text_message, "reply": reply_text, "images": image_urls, "user_refs": user_refs}


async def get_member_name(group: int, sender_id: str, bot) -> str:
    try:
        member_info = await bot.get_group_member_info(group_id=group, user_id=sender_id, no_cache=False)
        return str(member_info.get("card") or member_info.get("nickname") or sender_id)
    except Exception:
        logger.warning("获取成员info失败")
        return sender_id
