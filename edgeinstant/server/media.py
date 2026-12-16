"""Fetch and validate media before it reaches either inference backend."""

import asyncio
import base64
from contextlib import contextmanager
from io import BytesIO
import ipaddress
from pathlib import Path
import socket
from tempfile import TemporaryDirectory
from urllib.parse import urlsplit

from aiohttp import ClientError, ClientTimeout
from PIL import Image
import av
import soundfile as sf
from yarl import URL

from edgeinstant.server.inputs import IMAGE_TYPES, RequestError, data_url, image, inline

MAX_ITEM = 8 * 1024 * 1024
MAX_BODY = 36 * 1024 * 1024
MAX_MEDIA_ITEMS = 12
MAX_MEDIA_BYTES = 24 * 1024 * 1024
AUDIO_TYPES = {"audio/wav": "WAV", "audio/flac": "FLAC", "audio/mpeg": "MP3"}
VIDEO_TYPES = {"video/mp4": "mov", "video/webm": "webm"}
MEDIA_TYPES = {"image_url": IMAGE_TYPES, "audio_url": AUDIO_TYPES, "video_url": VIDEO_TYPES}
FORMATS = {"wav": "audio/wav", "flac": "audio/flac", "mp3": "audio/mpeg"}
IPV6_TRANSITION = tuple(map(ipaddress.IPv6Network, (
    "::/96", "::ffff:0:0/96", "::ffff:0:0:0/96", "64:ff9b::/96", "64:ff9b:1::/48",
    "2002::/16", "2001::/32",
)))
IPV6_UNICAST = ipaddress.IPv6Network("2000::/3")
IPV4_PROTOCOL_ASSIGNMENTS = ipaddress.IPv4Network("192.0.0.0/24")
PUBLIC_PROTOCOL_ADDRESSES = frozenset(map(ipaddress.IPv4Address, ("192.0.0.9", "192.0.0.10")))


def media_part(part, kind):
    if not isinstance(kind, str) or kind not in (*MEDIA_TYPES, "input_audio"):
        raise RequestError("Unsupported content part type")
    value = part.get(kind)
    if kind == "input_audio":
        format = value.get("format") if isinstance(value, dict) else None
        if not isinstance(format, str) or format not in FORMATS:
            raise RequestError("input_audio.format must be wav, flac or mp3")
        value = {"data": value.get("data"), "format": format}
    else:
        url = value.get("url") if isinstance(value, dict) else value
        if not isinstance(url, str):
            raise RequestError(f"{kind}.url must be a string")
        value = {"url": url}
    return {"type": kind, kind: value}


def remote_url(value):
    try:
        if any(ord(char) <= 32 or ord(char) == 127 or char == "\\" for char in value):
            raise ValueError("Invalid URL character")
        parts = urlsplit(value)
        port = parts.port
        if (parts.scheme not in ("http", "https") or not parts.hostname or parts.username is not None
                or "%" in parts.netloc or parts.netloc.endswith(":") or port == 0):
            raise ValueError("Invalid media URL authority")
        return URL(value).with_fragment(None)
    except ValueError as error:
        raise RequestError("Media URL must use HTTP or HTTPS with a valid host and port and no credentials") from error


def public_ip(value):
    ip = ipaddress.ip_address(value)
    if (not ip.is_global or ip.is_reserved or ip.is_multicast or ip.is_unspecified or ip.is_loopback
            or ip.is_link_local or ip.is_private
            or (ip.version == 4 and ip in IPV4_PROTOCOL_ASSIGNMENTS and ip not in PUBLIC_PROTOCOL_ADDRESSES)
            or (ip.version == 6 and (ip.scope_id is not None or ip not in IPV6_UNICAST
                                    or any(ip in network for network in IPV6_TRANSITION)))):
        raise RequestError("Media URL must resolve only to public IP addresses")
    return ip


async def resolve_ips(host, port):
    records = await asyncio.get_running_loop().getaddrinfo(host, port, type=socket.SOCK_STREAM)
    return [address[0] for _, _, _, _, address in records]


async def fetch_remote(session, value, allowed, *, resolver=resolve_ips, byte_limit=MAX_ITEM):
    url = remote_url(value)
    host, port = url.raw_host, url.port
    authority = f"[{host}]" if ":" in host else host
    if port != (443 if url.scheme == "https" else 80):
        authority += f":{port}"
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None

    async def request():
        resolved = [literal] if literal else await resolver(host, port)
        addresses = list(dict.fromkeys(public_ip(address) for address in resolved))
        if not addresses:
            raise RequestError("Media URL has no public IP address")
        for address in addresses:
            # Pin the TCP destination while keeping the original HTTP and TLS authority.
            target = url.with_host(str(address))
            try:
                async with session.get(target, allow_redirects=False, server_hostname=host,
                                       headers={"Host": authority, "Accept-Encoding": "identity"},
                                       timeout=ClientTimeout(total=10, connect=5, sock_connect=5)) as response:
                    if response.status != 200:
                        raise RequestError("Media server must return HTTP 200 without redirects")
                    mime = response.content_type
                    if mime not in allowed or response.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise RequestError("Media server returned an unsupported Content-Type or encoding")
                    raw = bytearray()
                    if response.content_length is not None and response.content_length > byte_limit:
                        raise RequestError("Remote media exceeds the decoded media byte limit", 413)
                    async for chunk in response.content.iter_chunked(65536):
                        if len(raw) + len(chunk) > byte_limit:
                            raise RequestError("Remote media exceeds the decoded media byte limit", 413)
                        raw.extend(chunk)
                    return mime, raw
            except (OSError, ClientError, asyncio.TimeoutError):
                continue
        raise RequestError("Media URL could not be fetched")

    try:
        return await asyncio.wait_for(request(), timeout=10)
    except (OSError, ValueError, asyncio.TimeoutError) as error:
        if isinstance(error, RequestError):
            raise
        raise RequestError("Media URL could not be resolved or fetched") from error


async def inline_remote_media(messages, session):
    remaining = MAX_MEDIA_BYTES
    for message in messages:
        content = message["content"]
        if not isinstance(content, list):
            continue
        for part in content:
            kind = part["type"]
            if kind not in MEDIA_TYPES or part[kind]["url"].startswith("data:"):
                continue
            mime, raw = await fetch_remote(session, part[kind]["url"], MEDIA_TYPES[kind],
                                           byte_limit=min(remaining, MAX_ITEM))
            remaining -= len(raw)
            part[kind]["url"] = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def audio(mime, raw):
    with sf.SoundFile(BytesIO(raw)) as source:
        if source.format != AUDIO_TYPES[mime] or not (
            1 <= source.channels <= 8 and 8000 <= source.samplerate <= 96000
            and 0 < source.frames <= 30 * source.samplerate
        ):
            raise RequestError("Audio must match its format and contain up to 30 seconds")
        return source.read(dtype="float32", always_2d=True).mean(axis=1), source.samplerate


def check_video(mime, raw):
    # Reject container indirection before writing a path that FFmpeg can open.
    if mime == "video/mp4" and raw[4:8] != b"ftyp":
        raise RequestError("Expected an MP4 container")
    if mime == "video/webm" and raw[:4] != bytes.fromhex("1a45dfa3"):
        raise RequestError("Expected a WebM container")
    options = {"enable_drefs": "0", "use_absolute_path": "0"} if mime == "video/mp4" else {}
    with av.open(BytesIO(raw), mode="r", format=VIDEO_TYPES[mime], options=options) as source:
        if not source.streams.video or source.duration is None:
            raise RequestError("Video needs a declared duration and a video track")
        stream = source.streams.video[0]
        rate = float(stream.average_rate or 0)
        time = source.duration / av.time_base
        if not (0 < time <= 30 and 0 < rate <= 120 and
                0 < stream.width * stream.height <= 2_500_000):
            raise RequestError("Video must be at most 30 seconds, 2.5 megapixels per frame and 120 fps")


@contextmanager
def decode_messages(messages, *, upstream=False, temp_root=None):
    """Preserve message/part order. The reference processor owns rendering."""
    with TemporaryDirectory(prefix="upload-", dir=temp_root) as directory:
        result, count, total = [], 0, 0
        for message in messages:
            item = dict(message)
            result.append(item)
            if not isinstance(item.get("content"), list):
                continue
            parts = []
            item["content"] = parts
            for part in message["content"]:
                kind = part["type"]
                if kind == "text":
                    parts.append({"type": kind, "text": part["text"]})
                    continue
                part = media_part(part, kind)
                if kind == "input_audio":
                    value = part[kind]
                    mime, raw = inline(FORMATS[value["format"]], value["data"])
                else:
                    mime, raw = data_url(part[kind], MEDIA_TYPES[kind])
                count += 1
                if len(raw) > MAX_ITEM:
                    raise RequestError("A single decoded media item may use up to 8 MiB", 413)
                total += len(raw)
                if count > MAX_MEDIA_ITEMS:
                    raise RequestError(f"History may contain at most {MAX_MEDIA_ITEMS} media items")
                if total > MAX_MEDIA_BYTES:
                    raise RequestError("History exceeds 24 MiB decoded media", 413)
                try:
                    if mime in IMAGE_TYPES:
                        decoded = {"type": "image", "image": image(mime, raw)}
                    elif mime in AUDIO_TYPES:
                        wave, rate = audio(mime, raw)
                        decoded = {"type": "audio", "audio": wave, "sampling_rate": rate}
                    else:
                        check_video(mime, raw)
                        path = Path(directory) / f"{count}.{mime.split('/')[1]}"
                        if not upstream:
                            path.write_bytes(raw)
                        decoded = {"type": "video", "video": str(path)}
                except (OSError, RuntimeError, ValueError, Image.DecompressionBombError) as error:
                    if isinstance(error, RequestError):
                        raise
                    raise RequestError("Unreadable or unsupported media") from error
                parts.append(part if upstream else decoded)
        yield result
