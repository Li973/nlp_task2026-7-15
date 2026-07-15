from __future__ import annotations

import base64
import binascii
import re
from typing import Any


VALID_ROLES = {"system", "user", "assistant", "tool"}
IMAGE_DATA_URL_PATTERN = re.compile(
    r"^data:(image/(?:png|jpeg|webp));base64,([A-Za-z0-9+/]*={0,2})$"
)

# ── 错误码定义 ──────────────────────────────────────────────────

# validation 类
ERR_TOOL_NOT_FOUND = "ERR_TOOL_NOT_FOUND"
ERR_PARAM_MISSING = "ERR_PARAM_MISSING"
ERR_PARAM_UNKNOWN = "ERR_PARAM_UNKNOWN"
ERR_PARAM_TYPE = "ERR_PARAM_TYPE"
ERR_INVALID_INPUT = "ERR_INVALID_INPUT"
ERR_UNSUPPORTED_FORMAT = "ERR_UNSUPPORTED_FORMAT"
# runtime 类
ERR_EXECUTION_FAILED = "ERR_EXECUTION_FAILED"
ERR_FILE_NOT_FOUND = "ERR_FILE_NOT_FOUND"
ERR_FILE_READ = "ERR_FILE_READ"
ERR_FILE_WRITE = "ERR_FILE_WRITE"
ERR_SKILL_IMPORT = "ERR_SKILL_IMPORT"
ERR_SKILL_NOT_FOUND = "ERR_SKILL_NOT_FOUND"
# security 类
ERR_PATH_ESCAPE = "ERR_PATH_ESCAPE"
ERR_CONTENT_INVALID = "ERR_CONTENT_INVALID"
# timeout 类
ERR_TIMEOUT = "ERR_TIMEOUT"

ERROR_CODE_CATEGORY: dict[str, str] = {
    ERR_TOOL_NOT_FOUND: "validation",
    ERR_PARAM_MISSING: "validation",
    ERR_PARAM_UNKNOWN: "validation",
    ERR_PARAM_TYPE: "validation",
    ERR_INVALID_INPUT: "validation",
    ERR_UNSUPPORTED_FORMAT: "validation",
    ERR_EXECUTION_FAILED: "runtime",
    ERR_FILE_NOT_FOUND: "runtime",
    ERR_FILE_READ: "runtime",
    ERR_FILE_WRITE: "runtime",
    ERR_SKILL_IMPORT: "runtime",
    ERR_SKILL_NOT_FOUND: "runtime",
    ERR_PATH_ESCAPE: "security",
    ERR_CONTENT_INVALID: "validation",
    ERR_TIMEOUT: "timeout",
}

# security 类错误以及系统级运行时错误 → fatal（需中断 Agent 循环）
FATAL_CODES: set[str] = {
    ERR_PATH_ESCAPE,
    ERR_SKILL_IMPORT,
    ERR_SKILL_NOT_FOUND,
}


class SkillError(Exception):
    """结构化技能异常，携带错误码、分类、详情。"""

    def __init__(
        self,
        code: str,
        message: str,
        details: dict | None = None,
    ):
        self.code = code
        self.category = ERROR_CODE_CATEGORY.get(code, "runtime")
        self.details = details or {}
        self._original_message = message
        self.is_fatal = code in FATAL_CODES
        super().__init__(f"[{code}] {message}")

    def to_dict(self) -> dict:
        return {
            "code": self.code,
            "category": self.category,
            "message": self._original_message,
            "details": self.details,
        }


def make_ai_message(content: str = "", tool_calls: list[dict] | None = None) -> dict:
    message = {
        "role": "assistant",
        "content": content,
        "tool_calls": tool_calls or [],
    }
    validate_ai_message(message)
    return message


def make_tool_message(
    tool_call_id: str,
    name: str,
    content: str,
    status: str = "success",
) -> dict:
    if status not in {"success", "error", "fatal"}:
        raise ValueError(f"invalid tool status: {status}")
    return {
        "role": "tool",
        "tool_call_id": tool_call_id,
        "name": name,
        "content": content,
        "status": status,
    }


def make_skill_result(
    skill_name: str,
    status: str,
    input_data: dict,
    output: dict | None = None,
    error: dict | None = None,
    latency_ms: float | None = None,
) -> dict:
    if status not in {"success", "error", "fatal"}:
        raise ValueError(f"invalid skill status: {status}")
    return {
        "skill_name": skill_name,
        "status": status,
        "input": input_data,
        "output": output,
        "error": error,
        "latency_ms": latency_ms,
    }


def make_skill_error(
    skill_name: str,
    input_data: dict,
    error: SkillError,
    latency_ms: float = 0.0,
) -> dict:
    """快速生成带结构化错误信息的 skill result。错误类别自动决定 status。"""
    status = "fatal" if error.is_fatal else "error"
    return make_skill_result(skill_name, status, input_data, None, error.to_dict(), latency_ms)


def normalize_tool_call(tool_call: dict[str, Any], index: int = 0) -> dict:
    if not isinstance(tool_call, dict):
        raise ValueError("tool call must be an object")
    if "function" in tool_call:
        function = tool_call.get("function") or {}
        name = function.get("name")
        args = function.get("arguments", {})
    else:
        name = tool_call.get("name")
        args = tool_call.get("args", {})
    if isinstance(args, str):
        import json

        args = json.loads(args)
    if not isinstance(name, str) or not name:
        raise ValueError("tool call name must be a non-empty string")
    if not isinstance(args, dict):
        raise ValueError("tool call args must be an object")
    call_id = tool_call.get("id") or f"call_{index + 1:03d}"
    if not isinstance(call_id, str) or not call_id:
        raise ValueError("tool call id must be a non-empty string")
    return {"id": call_id, "name": name, "args": args}


def validate_ai_message(message: dict) -> None:
    if not isinstance(message, dict) or message.get("role") != "assistant":
        raise ValueError("AIMessage role must be assistant")
    if not isinstance(message.get("content"), str):
        raise ValueError("AIMessage content must be a string")
    tool_calls = message.get("tool_calls")
    if not isinstance(tool_calls, list):
        raise ValueError("AIMessage tool_calls must be a list")
    normalized = [normalize_tool_call(call, index) for index, call in enumerate(tool_calls)]
    message["tool_calls"] = normalized
    if not message["content"] and not normalized:
        raise ValueError("AIMessage must contain content or tool_calls")


def validate_messages(messages: Any) -> list[dict]:
    if not isinstance(messages, list):
        raise ValueError("messages must be a top-level array")
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError(f"message {index} must be an object")
        role = message.get("role")
        if role not in VALID_ROLES:
            raise ValueError(f"message {index} has invalid role: {role}")
        if not isinstance(message.get("content", ""), str):
            raise ValueError(f"message {index} content must be a string")
        images = message.get("images")
        if images is not None:
            if role != "user":
                raise ValueError(f"message {index} images are only supported for user messages")
            validate_image_attachments(images, f"message {index} images")
        if role == "assistant":
            message.setdefault("tool_calls", [])
            validate_ai_message(message)
        if role == "tool":
            for field in ("tool_call_id", "name", "status"):
                if field not in message:
                    raise ValueError(f"tool message {index} missing {field}")
    return messages


def validate_image_attachments(images: Any, field_name: str = "images") -> list[dict[str, str]]:
    if not isinstance(images, list):
        raise ValueError(f"{field_name} must be a list")
    seen_ids = set()
    for index, image in enumerate(images):
        if not isinstance(image, dict):
            raise ValueError(f"{field_name}[{index}] must be an object")
        for key in ("id", "name", "media_type", "data_url"):
            if not isinstance(image.get(key), str) or not image[key].strip():
                raise ValueError(f"{field_name}[{index}].{key} must be a non-empty string")
        image_id = image["id"].strip()
        if image_id in seen_ids:
            raise ValueError(f"{field_name} contains duplicate image id: {image_id}")
        seen_ids.add(image_id)
        match = IMAGE_DATA_URL_PATTERN.fullmatch(image["data_url"].strip())
        if not match:
            raise ValueError(f"{field_name}[{index}].data_url must be a PNG, JPEG, or WebP data URL")
        if image["media_type"] != match.group(1):
            raise ValueError(f"{field_name}[{index}].media_type does not match data_url")
        try:
            base64.b64decode(match.group(2), validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError(f"{field_name}[{index}].data_url contains invalid base64") from exc
    return images
