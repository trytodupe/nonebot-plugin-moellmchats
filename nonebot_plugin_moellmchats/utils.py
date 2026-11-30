from nonebot.adapters.onebot.v11 import Message, MessageSegment
from nonebot.log import logger


async def _format_segments(segments, bot, group_id, user_refs, image_urls):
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
            if url := data.get("url"):
                image_urls.append({"source_url": url})
        elif segment.type == "face":
            text.append(f"[QQ表情:{data.get('id', '?')}]")
        elif segment.type == "markdown":
            if content := data.get("content"):
                text.append(f"[Markdown: {content}]")
        elif segment.type == "reply":
            text.append(f"[引用消息 ID: {data.get('id', '?')}]")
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
        quoted = reply.message
        reply_text = "".join(await _format_segments(quoted, bot, group_id, user_refs, image_urls)).strip()
        text_message.append(f"[回复 {reply.sender.card or reply.sender.nickname} 的消息 [{reply_text}]]")
        if any(segment.type == "image" and not segment.data.get("url") for segment in quoted):
            try:
                result = await bot.get_msg(message_id=reply.message_id)
                known_urls = {image["source_url"] for image in image_urls}
                payload = result["message"]
                segments = (Message(payload) if isinstance(payload, str) else
                            [MessageSegment(item["type"], item["data"]) for item in payload])
                for segment in segments:
                    if segment.type == "image" and (url := segment.data.get("url")) and url not in known_urls:
                        image_urls.append({"source_url": url})
                        known_urls.add(url)
            except Exception:
                logger.warning("获取回复消息图片失败")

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
