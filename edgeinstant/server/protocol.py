"""Validation and tool markup for the release chat template."""

import json
import re
from uuid import uuid4

from edgeinstant.runtime.conversation import TOOL_CALL_TAG
from edgeinstant.server.inputs import RequestError, boolean, integer, object_value, string

from .media import MAX_MEDIA_ITEMS, media_part

MAX_TEXT = 24_000
NAME = re.compile(r"[a-zA-Z0-9_-]{1,64}\Z")
CALL = re.compile(rf"<{TOOL_CALL_TAG}>\s*<function=([^>]+)>\s*(.*?)\s*</function>\s*</{TOOL_CALL_TAG}>", re.S)
PARAM = re.compile(r"<parameter=([^>]+)>\s*(.*?)\s*</parameter>", re.S)


def name(value):
    if not isinstance(value, str) or not NAME.fullmatch(value):
        raise RequestError("Function names must match [a-zA-Z0-9_-]{1,64}")
    return value


def tool_schemas(tools):
    if not isinstance(tools, list) or len(tools) > 32:
        raise RequestError("tools must be a list of at most 32 functions")
    schemas = {}
    for tool in tools:
        if object_value(tool, "tool").get("type") != "function":
            raise RequestError("Only function tools are supported")
        fn = object_value(tool.get("function"), "function")
        fn_name = name(fn.get("name"))
        if fn_name in schemas:
            raise RequestError("Duplicate function name")
        schema = object_value(fn.get("parameters", {}), "parameters")
        object_value(schema.get("properties", {}), "properties")
        schemas[fn_name] = schema
    return schemas


def chat_options(body, model):
    if body.get("model", model) != model:
        raise RequestError("Unknown model", 404, "model_not_found")
    stream = boolean(body.get("stream", False), "stream")
    modalities = body.get("modalities", ["text"])
    if modalities not in (["text"], ["text", "audio"], ["audio", "text"]):
        raise RequestError("modalities must be ['text'] or ['text', 'audio']")
    speech = "audio" in modalities
    audio_format = "pcm16"
    if speech:
        settings = object_value(body.get("audio", {}), "audio")
        audio_format = settings.get("format", "pcm16")
        if audio_format not in ("pcm16", "wav") or stream and audio_format != "pcm16":
            raise RequestError("Use audio.format=pcm16 for streaming or wav/pcm16 for non-streaming")
        validate_voice(settings)
    limit = integer(body.get("max_completion_tokens", body.get("max_tokens", 128)), "max_tokens", 1, 512)
    temperature = body.get("temperature", 0)
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise RequestError("temperature must be between 0 and 2")
    if body.get("n", 1) != 1:
        raise RequestError("Only n=1 is supported")
    tools = body.get("tools", [])
    schemas = tool_schemas(tools)
    choice = body.get("tool_choice", "auto")
    if choice not in ("auto", "none"):
        raise RequestError("tool_choice must be auto or none")
    messages = body.get("messages")
    if not isinstance(messages, list) or not 1 <= len(messages) <= 64:
        raise RequestError("messages must contain 1–64 messages")
    result, pending, media_count = [], set(), 0
    for i, original in enumerate(messages):
        message = object_value(original, "message")
        role = message.get("role")
        if role not in ("user", "assistant", "tool", "system", "developer"):
            raise RequestError("Unsupported message role")
        if role in ("system", "developer"):
            if i != 0:
                raise RequestError("A system or developer message must be first")
            role = "system"
        text = message.get("content")
        calls = message.get("tool_calls")
        row = {"role": role}
        if isinstance(text, list):
            if not 1 <= len(text) <= 32:
                raise RequestError("content arrays must contain 1–32 parts")
            parts = []
            for value in text:
                part = object_value(value, "content part")
                kind = part.get("type")
                if kind == "text":
                    parts.append({"type": kind, "text": string(part.get("text"), "text", MAX_TEXT)})
                    continue
                if role != "user":
                    raise RequestError("Media content parts are allowed in user messages")
                media_count += 1
                if media_count > MAX_MEDIA_ITEMS:
                    raise RequestError(f"History may contain at most {MAX_MEDIA_ITEMS} media items")
                parts.append(media_part(part, kind))
            text = parts
        elif text is not None or role != "assistant" or not calls:
            string(text, "content", MAX_TEXT)
        row["content"] = text
        if role == "assistant" and calls is not None:
            if not isinstance(calls, list) or not 1 <= len(calls) <= 32:
                raise RequestError("assistant.tool_calls must contain 1–32 calls")
            row["tool_calls"] = []
            for call in calls:
                if object_value(call, "tool call").get("type") != "function":
                    raise RequestError("Only function tool calls are supported")
                call_id = string(call.get("id"), "tool call ID", 80)
                if not call_id or call_id in pending:
                    raise RequestError("Tool call IDs must be nonempty and unique within a turn")
                pending.add(call_id)
                fn = object_value(call.get("function"), "function")
                try:
                    arguments = json.loads(string(fn.get("arguments"), "arguments", MAX_TEXT))
                except (json.JSONDecodeError, RecursionError) as error:
                    raise RequestError("Function arguments must be a JSON object string") from error
                object_value(arguments, "arguments")
                row["tool_calls"].append(dict(call, function={"name": name(fn.get("name")), "arguments": json.dumps(arguments, ensure_ascii=False)}))
        elif role == "tool":
            call_id = string(message.get("tool_call_id"), "tool_call_id", 80)
            if call_id not in pending:
                raise RequestError("Tool result must reference a pending tool_call_id")
            pending.remove(call_id)
            row["tool_call_id"] = call_id
        elif pending:
            raise RequestError("Return all tool results before continuing")
        result.append(row)
    if pending or result[-1]["role"] not in ("user", "tool"):
        raise RequestError("Complete pending tool calls and end history with a user or tool message")
    if choice == "none":
        tools, schemas = [], {}
    return result, tools, schemas, limit, temperature, stream, speech, audio_format


def validate_voice(body):
    if body.get("voice", "edgeinstant") not in ("edgeinstant", "alloy"):
        raise RequestError("voice must be edgeinstant or its alloy alias")
    if "language" in body:
        raise RequestError("Remove the language field. Speech uses one voice.")


def tool_calls(text, schemas):
    calls = []
    matches = list(CALL.finditer(text))
    for match in matches:
        function, block = match.groups()
        if function not in schemas:
            continue
        properties = schemas[function].get("properties", {})
        arguments = {}
        for key, value in PARAM.findall(block):
            schema = properties.get(key, {})
            if not isinstance(schema, dict) or schema.get("type") != "string":
                try:
                    value = json.loads(value)
                except ValueError:
                    pass
            arguments[key] = value
        calls.append(dict(id=f"call_{uuid4().hex}", type="function",
                          function=dict(name=function, arguments=json.dumps(arguments, ensure_ascii=False))))
    if f"<{TOOL_CALL_TAG}>" in text and not matches:
        raise RuntimeError("Thinker emitted incomplete or malformed tool markup")
    return calls
