"""Anthropic Messages API <-> Ollama chat conversions (reverse proxy).

This is the mirror of `converters.py`: it accepts requests in the Anthropic
Messages format and converts them to/from a local Ollama-compatible server.

Scope (MVP):
- Text, tool-calling content blocks, and base64 image blocks. Image blocks
    are forwarded to Ollama's per-message ``images`` array when possible; URL
    image sources are surfaced as a visible placeholder because Ollama's chat
    API expects base64 image data.
- Streaming and non-streaming requests.
"""

from __future__ import annotations

import json

from .protocol_tools import tool_arguments, UpstreamProtocolError
import re
import time
import uuid
from typing import Any, AsyncIterator, Dict, Iterable, List, Optional, Tuple


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


from .protocol_controls import anthropic_tool_controls
from .protocol_usage import known_counts, token_count

def _strip_data_uri(value: str) -> str:
    if value.startswith("data:") and "," in value:
        return value.split(",", 1)[1]
    return value


def _image_data_from_block(block: Dict[str, Any]) -> Optional[str]:
    """Return base64 image data from an Anthropic/OpenAI-style image block."""
    source = block.get("source") if isinstance(block.get("source"), dict) else {}
    data = source.get("data")
    if isinstance(data, str) and data:
        return _strip_data_uri(data)
    url = source.get("url")
    if isinstance(url, str) and url.startswith("data:"):
        return _strip_data_uri(url)

    image_url = block.get("image_url") if isinstance(block.get("image_url"), dict) else {}
    url = image_url.get("url")
    if isinstance(url, str) and url.startswith("data:"):
        return _strip_data_uri(url)
    return None


def _flatten_text_content(content: Any) -> Tuple[str, List[Dict[str, Any]], List[str]]:
    """Return (joined_text, tool_call_blocks, images) from Anthropic content."""
    if isinstance(content, str):
        return content, [], []
    text_parts: List[str] = []
    tool_calls: List[Dict[str, Any]] = []
    images: List[str] = []
    if not isinstance(content, list):
        return "", [], []
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text_parts.append(block.get("text", ""))
        elif btype == "thinking":
            # Drop on the way to Ollama; the local model has its own thinking.
            continue
        elif btype == "tool_use":
            tool_calls.append(block)
        elif btype in ("image", "image_url"):
            image = _image_data_from_block(block)
            if image:
                images.append(image)
            else:
                text_parts.append("[image omitted: Ollama requires base64 image data]")
    return "".join(text_parts), tool_calls, images


def _flatten_tool_result(content: Any) -> str:
    """Anthropic tool_result content -> plain string (Ollama wants a string)."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out: List[str] = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                out.append(block.get("text", ""))
            elif isinstance(block, str):
                out.append(block)
        return "".join(out)
    if content is None:
        return ""
    return json.dumps(content)


def _system_to_string(system: Any) -> str:
    if isinstance(system, str):
        return system
    if isinstance(system, list):
        parts: List[str] = []
        for block in system:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n\n".join(p for p in parts if p)
    return ""


# ---------------------------------------------------------------------------
# Anthropic request -> Ollama chat payload
# ---------------------------------------------------------------------------


def anthropic_to_ollama_chat(
    payload: Dict[str, Any],
    *,
    target_model: str,
    default_max_tokens: int = 1024,
) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = []

    sys = _system_to_string(payload.get("system"))
    if sys:
        messages.append({"role": "system", "content": sys})

    for msg in payload.get("messages") or []:
        role = msg.get("role", "user")
        content = msg.get("content")

        # Anthropic encodes tool_result inside a *user* message with content
        # blocks. Ollama wants a separate {"role":"tool"} message per result.
        if role == "user" and isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content
        ):
            text_buffer: List[str] = []
            image_buffer: List[str] = []

            def flush_user_message() -> None:
                nonlocal text_buffer, image_buffer
                if not text_buffer and not image_buffer:
                    return
                user_msg: Dict[str, Any] = {
                    "role": "user",
                    "content": "".join(text_buffer),
                }
                if image_buffer:
                    user_msg["images"] = list(image_buffer)
                messages.append(user_msg)
                text_buffer = []
                image_buffer = []

            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    flush_user_message()
                    messages.append(
                        {
                            "role": "tool",
                            "content": _flatten_tool_result(block.get("content")),
                            "tool_call_id": block.get("tool_use_id", ""),
                        }
                    )
                else:
                    text, _, images = _flatten_text_content([block])
                    if text:
                        text_buffer.append(text)
                    if images:
                        image_buffer.extend(images)
            flush_user_message()
            continue

        text, tool_calls, images = _flatten_text_content(content)
        if role == "assistant" and tool_calls:
            ollama_msg: Dict[str, Any] = {"role": "assistant", "content": text}
            if images:
                ollama_msg["images"] = images
            ollama_msg["tool_calls"] = [
                {
                    "function": {
                        "name": tc.get("name", ""),
                        "arguments": tc.get("input") or {},
                    },
                    "id": tc.get("id", ""),
                }
                for tc in tool_calls
            ]
            messages.append(ollama_msg)
        else:
            ollama_msg = {"role": role, "content": text}
            if images:
                ollama_msg["images"] = images
            messages.append(ollama_msg)

    # Tools
    tools_out: List[Dict[str, Any]] = []
    for t in payload.get("tools") or []:
        if not isinstance(t, dict):
            continue
        tools_out.append(
            {
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or {"type": "object"},
                },
            }
        )

    options: Dict[str, Any] = {}
    max_tokens = payload.get("max_tokens") or default_max_tokens
    if max_tokens:
        options["num_predict"] = int(max_tokens)
    for src, dst in (("temperature", "temperature"), ("top_p", "top_p"), ("top_k", "top_k")):
        if payload.get(src) is not None:
            options[dst] = payload[src]
    stops = payload.get("stop_sequences")
    if stops:
        options["stop"] = stops

    body: Dict[str, Any] = {"model": target_model, "messages": messages}
    if options:
        body["options"] = options
    if tools_out:
        body["tools"] = tools_out
    anthropic_tool_controls(payload, body, ollama=True)
    return body


# ---------------------------------------------------------------------------
# Anthropic request -> OpenAI-compatible chat payload (llama.cpp)
# ---------------------------------------------------------------------------


def _image_block_to_openai_part(block: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    source = block.get("source") if isinstance(block.get("source"), dict) else {}
    data = source.get("data")
    if isinstance(data, str) and data:
        media_type = source.get("media_type") or "image/png"
        return {
            "type": "image_url",
            "image_url": {"url": f"data:{media_type};base64,{_strip_data_uri(data)}"},
        }
    url = source.get("url")
    if isinstance(url, str) and url:
        return {"type": "image_url", "image_url": {"url": url}}

    image_url = block.get("image_url") if isinstance(block.get("image_url"), dict) else {}
    url = image_url.get("url")
    if isinstance(url, str) and url:
        return {"type": "image_url", "image_url": {"url": url}}
    return None


def _anthropic_content_to_openai(content: Any) -> Tuple[Any, List[Dict[str, Any]]]:
    """Return (OpenAI content, Anthropic tool_use blocks)."""
    if isinstance(content, str):
        return content, []
    if not isinstance(content, list):
        return "", []

    text_parts: List[str] = []
    multipart: List[Dict[str, Any]] = []
    tool_uses: List[Dict[str, Any]] = []
    saw_image = False

    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype == "text":
            text = block.get("text", "")
            text_parts.append(text)
            multipart.append({"type": "text", "text": text})
        elif btype == "thinking":
            continue
        elif btype == "tool_use":
            tool_uses.append(block)
        elif btype in ("image", "image_url"):
            part = _image_block_to_openai_part(block)
            if part:
                multipart.append(part)
                saw_image = True
            else:
                text = "[image omitted: OpenAI-compatible target needs image data or URL]"
                text_parts.append(text)
                multipart.append({"type": "text", "text": text})

    if saw_image:
        return multipart, tool_uses
    return "".join(text_parts), tool_uses


def _tool_use_to_openai_call(block: Dict[str, Any], index: int) -> Dict[str, Any]:
    return {
        "id": block.get("id") or f"call_{index}",
        "type": "function",
        "function": {
            "name": block.get("name", ""),
            "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
        },
    }


def anthropic_to_openai_chat(
    payload: Dict[str, Any],
    *,
    target_model: str,
    default_max_tokens: int = 1024,
    single_system_message: bool = False,
) -> Dict[str, Any]:
    messages: List[Dict[str, Any]] = []

    sys = _system_to_string(payload.get("system"))
    if sys:
        messages.append({"role": "system", "content": sys})

    for msg in payload.get("messages") or []:
        role = msg.get("role", "user")
        content = msg.get("content")

        if role == "user" and isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content
        ):
            pending_blocks: List[Dict[str, Any]] = []

            def flush_user_message() -> None:
                nonlocal pending_blocks
                if not pending_blocks:
                    return
                converted, _ = _anthropic_content_to_openai(pending_blocks)
                if converted:
                    messages.append({"role": "user", "content": converted})
                pending_blocks = []

            for block in content:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "tool_result":
                    flush_user_message()
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": block.get("tool_use_id", ""),
                            "content": _flatten_tool_result(block.get("content")),
                        }
                    )
                else:
                    pending_blocks.append(block)
            flush_user_message()
            continue

        converted, tool_uses = _anthropic_content_to_openai(content)
        if role == "assistant" and tool_uses:
            messages.append(
                {
                    "role": "assistant",
                    "content": converted if isinstance(converted, str) else "",
                    "tool_calls": [
                        _tool_use_to_openai_call(block, i)
                        for i, block in enumerate(tool_uses)
                    ],
                }
            )
            continue
        if role not in ("system", "user", "assistant", "tool"):
            role = "user"
        messages.append({"role": role, "content": converted})

    # Some Messages clients include inline system turns as well as the
    # top-level system prompt. Strict llama.cpp templates accept only one.
    if single_system_message and any(m["role"] == "system" for m in messages[1:]):
        instructions = [m["content"] for m in messages if m["role"] == "system"]
        if all(isinstance(content, str) for content in instructions):
            combined = "\n\n".join(instructions)
        else:
            combined = []
            for content in instructions:
                if combined:
                    combined.append({"type": "text", "text": "\n\n"})
                if isinstance(content, str):
                    combined.append({"type": "text", "text": content})
                else:
                    combined.extend(content)
        messages = [{"role": "system", "content": combined}] + [
            m for m in messages if m["role"] != "system"
        ]

    body: Dict[str, Any] = {
        "model": target_model,
        "messages": messages,
        "stream": bool(payload.get("stream", False)),
        "max_tokens": int(payload.get("max_tokens") or default_max_tokens),
    }
    for src, dst in (
        ("temperature", "temperature"),
        ("top_p", "top_p"),
        ("top_k", "top_k"),
    ):
        if payload.get(src) is not None:
            body[dst] = payload[src]
    if payload.get("stop_sequences"):
        body["stop"] = payload["stop_sequences"]

    tools_out: List[Dict[str, Any]] = []
    for t in payload.get("tools") or []:
        if not isinstance(t, dict):
            continue
        tools_out.append(
            {
                "type": "function",
                "function": {
                    "name": t.get("name", ""),
                    "description": t.get("description", ""),
                    "parameters": t.get("input_schema") or {"type": "object"},
                },
            }
        )
    if tools_out:
        body["tools"] = tools_out
    anthropic_tool_controls(payload, body)
    if body["stream"]:
        body["stream_options"] = {"include_usage": True}
    return body


# ---------------------------------------------------------------------------
# Ollama response -> Anthropic Messages response
# ---------------------------------------------------------------------------


_DONE_REASON_TO_STOP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "load": "end_turn",
    "tool_calls": "tool_use",
    "tool_use": "tool_use",
    None: "end_turn",
    "": "end_turn",
}


def _new_msg_id() -> str:
    return f"msg_{uuid.uuid4().hex[:24]}"


_TAGGED_TOOL_CALL_RE = re.compile(
    r"<tool_call>\s*(.*?)\s*</tool_call>", re.IGNORECASE | re.DOTALL
)
_TAGGED_FUNCTION_RE = re.compile(
    r"<function=([^\s>]+)>\s*(.*?)\s*</function>", re.IGNORECASE | re.DOTALL
)
_TAGGED_PARAMETER_RE = re.compile(
    r"<parameter=([^\s>]+)>\s*(.*?)\s*</parameter>", re.IGNORECASE | re.DOTALL
)


def _tagged_tool_calls_from_text(text: str) -> List[Dict[str, Any]]:
    """Recover Qwen-style XML-ish tool calls that appear in reasoning text."""
    if "<tool_call" not in text.lower():
        return []

    out: List[Dict[str, Any]] = []
    for match in _TAGGED_TOOL_CALL_RE.finditer(text):
        body = match.group(1).strip()
        call = _tagged_tool_call_from_json(body, len(out))
        if call is None:
            call = _tagged_tool_call_from_xmlish(body, len(out))
        if call is not None:
            out.append(call)
    return out


def _tagged_tool_call_from_json(body: str, index: int) -> Optional[Dict[str, Any]]:
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError:
        return None
    if not isinstance(parsed, dict):
        return None

    fn = parsed.get("function") if isinstance(parsed.get("function"), dict) else {}
    name = parsed.get("name") or fn.get("name")
    if not isinstance(name, str) or not name:
        return None

    args = parsed.get("arguments", fn.get("arguments", parsed.get("input", {})))
    return {
        "id": parsed.get("id") or f"call_{index}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(_parse_openai_arguments(args), ensure_ascii=False),
        },
    }


def _tagged_tool_call_from_xmlish(body: str, index: int) -> Optional[Dict[str, Any]]:
    match = _TAGGED_FUNCTION_RE.search(body)
    if not match:
        return None
    name = match.group(1).strip()
    args = {
        p.group(1).strip(): p.group(2).strip()
        for p in _TAGGED_PARAMETER_RE.finditer(match.group(2))
        if p.group(1).strip()
    }
    if not name:
        return None
    return {
        "id": f"call_{index}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(args, ensure_ascii=False),
        },
    }


def ollama_chat_to_anthropic(
    response: Dict[str, Any],
    *,
    anthropic_model: str,
) -> Dict[str, Any]:
    msg = response.get("message") or {}
    text = msg.get("content") or ""
    tool_calls = msg.get("tool_calls") or []

    blocks: List[Dict[str, Any]] = []
    if msg.get("thinking"):
        blocks.append({"type": "thinking", "thinking": msg["thinking"]})
    if text:
        blocks.append({"type": "text", "text": text})
    for i, tc in enumerate(tool_calls):
        fn = (tc.get("function") if isinstance(tc, dict) else None) or {}
        args = tool_arguments(fn.get("arguments"))
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or "call_" + uuid.uuid4().hex,
                "name": fn.get("name", ""),
                "input": args,
            }
        )

    done_reason = response.get("done_reason")
    if tool_calls:
        done_reason = "tool_use"
    stop_reason = _DONE_REASON_TO_STOP.get(done_reason, "end_turn")

    return {
        "id": _new_msg_id(),
        "type": "message",
        "role": "assistant",
        "model": anthropic_model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": known_counts(response, (("prompt_eval_count", "input_tokens"), ("eval_count", "output_tokens"))),
    }


_OPENAI_FINISH_TO_STOP = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    None: "end_turn",
    "": "end_turn",
}


def _parse_openai_arguments(value: Any) -> Dict[str, Any]:
    return tool_arguments(value)


def openai_chat_to_anthropic(
    response: Dict[str, Any],
    *,
    anthropic_model: str,
    show_thinking: bool = True,
) -> Dict[str, Any]:
    choices = response.get("choices") or []
    choice = choices[0] if choices else {}
    msg = choice.get("message") or {}
    text = msg.get("content") or ""
    thinking = msg.get("reasoning_content") or msg.get("reasoning") or ""
    tool_calls = msg.get("tool_calls") or _tagged_tool_calls_from_text(thinking)
    blocks: List[Dict[str, Any]] = []
    if thinking and show_thinking and not tool_calls:
        blocks.append({"type": "thinking", "thinking": thinking})
    if text:
        blocks.append({"type": "text", "text": text})
    for i, tc in enumerate(tool_calls):
        fn = (tc.get("function") if isinstance(tc, dict) else None) or {}
        blocks.append(
            {
                "type": "tool_use",
                "id": tc.get("id") or f"call_{i}",
                "name": fn.get("name", ""),
                "input": _parse_openai_arguments(fn.get("arguments")),
            }
        )

    usage = response.get("usage") or {}
    stop_reason = _OPENAI_FINISH_TO_STOP.get(choice.get("finish_reason"), "end_turn")
    if tool_calls:
        stop_reason = "tool_use"
    return {
        "id": response.get("id") or _new_msg_id(),
        "type": "message",
        "role": "assistant",
        "model": anthropic_model,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": known_counts(usage, (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens"))),
    }


# ---------------------------------------------------------------------------
# Streaming: Ollama NDJSON -> Anthropic SSE
# ---------------------------------------------------------------------------


def _sse(event: str, data: Dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode(
        "utf-8"
    )


async def ollama_stream_to_anthropic_sse(
    lines: AsyncIterator[bytes],
    *,
    anthropic_model: str,
) -> AsyncIterator[bytes]:
    """Translate a stream of Ollama NDJSON lines into Anthropic SSE events."""
    async for event, data in ollama_stream_to_anthropic_events(
        lines, anthropic_model=anthropic_model
    ):
        yield _sse(event, data)


async def openai_stream_to_anthropic_sse(
    lines: AsyncIterator[str | bytes],
    *,
    anthropic_model: str,
    show_thinking: bool = True,
) -> AsyncIterator[bytes]:
    async for event, data in openai_stream_to_anthropic_events(
        lines, anthropic_model=anthropic_model, show_thinking=show_thinking
    ):
        yield _sse(event, data)


async def openai_stream_to_anthropic_events(
    lines: AsyncIterator[str | bytes],
    *,
    anthropic_model: str,
    show_thinking: bool = True,
) -> AsyncIterator[Tuple[str, Dict[str, Any]]]:
    msg_id = _new_msg_id()
    yield (
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": msg_id,
                "type": "message",
                "role": "assistant",
                "content": [],
                "model": anthropic_model,
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {},
            },
        },
    )

    saw_done = False
    saw_finish = False
    next_index = 0
    text_index: Optional[int] = None
    thinking_index: Optional[int] = None
    text_open = False
    thinking_open = False
    pending_tools: Dict[int, Dict[str, Any]] = {}
    stop_reason = "end_turn"
    input_tokens = None
    output_tokens = None
    hidden_reasoning_parts: List[str] = []

    async for raw in lines:
        line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
        line = line.strip()
        if not line or line.startswith(":"):
            continue
        if line.startswith("data:"):
            line = line[5:].strip()
        else:
            continue
        if line == "[DONE]":
            saw_done = True
            break
        try:
            chunk = json.loads(line)
        except json.JSONDecodeError:
            yield stream_error("Invalid upstream stream JSON")
            return
        if chunk.get("error"):
            yield stream_error("Upstream returned an error")
            return

        usage = chunk.get("usage") or {}
        if "prompt_tokens" in usage:
            input_tokens = token_count(usage["prompt_tokens"])
        if "completion_tokens" in usage:
            output_tokens = token_count(usage["completion_tokens"])

        choices = chunk.get("choices") or []
        if not choices:
            continue
        choice = choices[0]
        delta = choice.get("delta") or {}
        finish = choice.get("finish_reason")
        if finish:
            saw_finish = True
            stop_reason = _OPENAI_FINISH_TO_STOP.get(finish, "end_turn")

        reasoning = delta.get("reasoning_content") or delta.get("reasoning") or ""
        if reasoning and not show_thinking:
            hidden_reasoning_parts.append(reasoning)
        if reasoning and show_thinking:
            if text_open:
                yield (
                    "content_block_stop",
                    {"type": "content_block_stop", "index": text_index},
                )
                text_open = False
            if not thinking_open:
                thinking_index = next_index
                next_index += 1
                yield (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": thinking_index,
                        "content_block": {"type": "thinking", "thinking": ""},
                    },
                )
                thinking_open = True
            yield (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": thinking_index,
                    "delta": {"type": "thinking_delta", "thinking": reasoning},
                },
            )

        content = delta.get("content") or ""
        if content:
            if thinking_open:
                yield (
                    "content_block_stop",
                    {"type": "content_block_stop", "index": thinking_index},
                )
                thinking_open = False
            if not text_open:
                text_index = next_index
                next_index += 1
                yield (
                    "content_block_start",
                    {
                        "type": "content_block_start",
                        "index": text_index,
                        "content_block": {"type": "text", "text": ""},
                    },
                )
                text_open = True
            yield (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": text_index,
                    "delta": {"type": "text_delta", "text": content},
                },
            )

        for tc in delta.get("tool_calls") or []:
            idx = int(tc.get("index") or 0)
            acc = pending_tools.setdefault(
                idx,
                {"id": tc.get("id") or f"call_{idx}", "name": "", "arguments": ""},
            )
            if tc.get("id"):
                acc["id"] = tc["id"]
            fn = (tc.get("function") if isinstance(tc, dict) else None) or {}
            if fn.get("name"):
                acc["name"] = fn["name"]
            if fn.get("arguments"):
                acc["arguments"] += fn["arguments"]

    if not saw_done or not saw_finish:
        yield stream_error("Upstream stream ended before completion")
        return
    if thinking_open:
        yield (
            "content_block_stop",
            {"type": "content_block_stop", "index": thinking_index},
        )
    if text_open:
        yield ("content_block_stop", {"type": "content_block_stop", "index": text_index})

    if not pending_tools and hidden_reasoning_parts:
        for i, tc in enumerate(
            _tagged_tool_calls_from_text("".join(hidden_reasoning_parts))
        ):
            fn = (tc.get("function") if isinstance(tc, dict) else None) or {}
            pending_tools[i] = {
                "id": tc.get("id") or f"call_{i}",
                "name": fn.get("name", ""),
                "arguments": fn.get("arguments", ""),
            }

    for idx in sorted(pending_tools):
        tool = pending_tools[idx]
        block_index = next_index
        next_index += 1
        try:
            args = _parse_openai_arguments(tool.get("arguments"))
        except UpstreamProtocolError:
            yield stream_error("Invalid or incomplete upstream tool arguments")
            return
        yield (
            "content_block_start",
            {
                "type": "content_block_start",
                "index": block_index,
                "content_block": {
                    "type": "tool_use",
                    "id": tool.get("id") or f"call_{idx}",
                    "name": tool.get("name", ""),
                    "input": {},
                },
            },
        )
        yield (
            "content_block_delta",
            {
                "type": "content_block_delta",
                "index": block_index,
                "delta": {
                    "type": "input_json_delta",
                    "partial_json": json.dumps(args, ensure_ascii=False),
                },
            },
        )
        yield ("content_block_stop", {"type": "content_block_stop", "index": block_index})

    if pending_tools:
        stop_reason = "tool_use"

    yield (
        "message_delta",
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": known_counts({"in": input_tokens, "out": output_tokens}, (("in", "input_tokens"), ("out", "output_tokens"))),
        },
    )
    yield ("message_stop", {"type": "message_stop"})


def stream_error(message):
    return "error", {"type": "error", "error": {"type": "upstream_protocol_error", "message": message}}


async def ollama_stream_to_anthropic_events(
    lines: AsyncIterator[bytes], *, anthropic_model: str,
) -> AsyncIterator[Tuple[str, Dict[str, Any]]]:
    """Keep monotonic block indices across text, thinking and tool segments."""
    yield "message_start", {"type": "message_start", "message": {
        "id": _new_msg_id(), "type": "message", "role": "assistant", "content": [],
        "model": anthropic_model, "stop_reason": None, "stop_sequence": None, "usage": {},
    }}
    next_index = 0
    active = None
    active_index = None
    tools_seen = {}

    def close():
        nonlocal active
        if active is None:
            return []
        active = None
        return [("content_block_stop", {"type": "content_block_stop", "index": active_index})]

    def segment(kind, value):
        nonlocal active, active_index, next_index
        out = []
        if active != kind:
            out.extend(close())
            active, active_index = kind, next_index
            next_index += 1
            out.append(("content_block_start", {"type": "content_block_start", "index": active_index,
                       "content_block": {"type": kind, kind: ""}}))
        out.append(("content_block_delta", {"type": "content_block_delta", "index": active_index,
                   "delta": {"type": kind + "_delta", kind: value}}))
        return out

    async for raw in lines:
        try:
            chunk = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        except (ValueError, UnicodeError):
            yield stream_error("Invalid upstream stream JSON")
            return
        if chunk.get("error"):
            yield stream_error("Upstream returned an error")
            return
        msg = chunk.get("message") or {}
        for kind, field in (("thinking", "thinking"), ("text", "content")):
            if msg.get(field):
                for event in segment(kind, msg[field]):
                    yield event
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            key = tc.get("id") or fn.get("index")
            if key is None:
                key = "unindexed-" + str(len(tools_seen))
            if key in tools_seen:
                if tools_seen[key] != tc:
                    yield stream_error("Conflicting duplicate upstream tool call")
                    return
                continue
            try:
                args = tool_arguments(fn.get("arguments"))
            except UpstreamProtocolError:
                yield stream_error("Invalid or incomplete upstream tool arguments")
                return
            if not fn.get("name"):
                yield stream_error("Missing upstream tool name")
                return
            for event in close():
                yield event
            index = next_index
            next_index += 1
            tools_seen[key] = tc
            yield "content_block_start", {"type": "content_block_start", "index": index, "content_block": {
                "type": "tool_use", "id": tc.get("id") or "call_" + uuid.uuid4().hex,
                "name": fn["name"], "input": {},
            }}
            yield "content_block_delta", {"type": "content_block_delta", "index": index, "delta": {
                "type": "input_json_delta", "partial_json": json.dumps(args, ensure_ascii=False),
            }}
            yield "content_block_stop", {"type": "content_block_stop", "index": index}
        if chunk.get("done"):
            for event in close():
                yield event
            reason = "tool_use" if tools_seen else _DONE_REASON_TO_STOP.get(chunk.get("done_reason"), "end_turn")
            usage = {dst: chunk[src] for src, dst in (("eval_count", "output_tokens"), ("prompt_eval_count", "input_tokens")) if chunk.get(src) is not None}
            yield "message_delta", {"type": "message_delta", "delta": {"stop_reason": reason, "stop_sequence": None}, "usage": usage}
            yield "message_stop", {"type": "message_stop"}
            return
    yield stream_error("Upstream stream ended before completion")


__all__ = [
    "anthropic_to_ollama_chat",
    "anthropic_to_openai_chat",
    "ollama_chat_to_anthropic",
    "openai_chat_to_anthropic",
    "ollama_stream_to_anthropic_events",
    "ollama_stream_to_anthropic_sse",
    "openai_stream_to_anthropic_events",
    "openai_stream_to_anthropic_sse",
]
