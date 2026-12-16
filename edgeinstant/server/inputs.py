"""Validate WebSocket messages and inline still images."""

import base64
import binascii
from io import BytesIO

from PIL import Image, ImageOps

MAX_WS = 3 * 1024 * 1024
DEMO_LIMITS = {"image_bytes": 2 * 1024 * 1024, "speech_rms": .012, "upload_buffer_ms": 5000}
IMAGE_TYPES = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}


class RequestError(ValueError):
    def __init__(self, message, status=400, code="invalid_request"):
        super().__init__(message)
        self.status, self.code = status, code


def string(value, field, maximum):
    if not isinstance(value, str) or len(value) > maximum or "\0" in value:
        raise RequestError(f"{field} must be a string of at most {maximum} characters")
    return value


def integer(value, field, low, high):
    if type(value) is not int or not low <= value <= high:
        raise RequestError(f"{field} must be an integer between {low} and {high}")
    return value


def boolean(value, field):
    if type(value) is not bool:
        raise RequestError(f"{field} must be Boolean")
    return value


def object_value(value, field):
    if not isinstance(value, dict):
        raise RequestError(f"{field} must be an object")
    return value


def inline(mime, data):
    if not isinstance(data, str):
        raise RequestError("Media data must be a base64 string")
    try:
        raw = base64.b64decode(data, validate=True)
    except (ValueError, binascii.Error) as error:
        raise RequestError("Invalid base64 media") from error
    if not raw:
        raise RequestError("Empty media")
    return mime, raw


def data_url(value, allowed):
    if isinstance(value, dict):
        value = value.get("url")
    if not isinstance(value, str):
        raise RequestError("Expected an inline base64 data URL")
    prefix, comma, data = value.partition(",")
    if not comma or prefix not in {f"data:{mime};base64" for mime in allowed}:
        raise RequestError("Only inline base64 data URLs of the documented media types are accepted")
    return inline(prefix[5:-7], data)


def image(mime, raw):
    with Image.open(BytesIO(raw), formats=tuple(IMAGE_TYPES.values())) as source:
        if source.format != IMAGE_TYPES[mime] or getattr(source, "is_animated", False):
            raise RequestError("Image bytes must match the declared still-image format")
        if source.width * source.height > 8_000_000:
            raise RequestError("Image exceeds 8 megapixels")
        return ImageOps.exif_transpose(source).convert("RGB")
