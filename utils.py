import base64
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncGenerator

import httpx

from config import (
    FORGE_API_PASSWORD,
    FORGE_API_USER,
    FORGE_URL,
    TIMEOUT_GENERATION,
)


@asynccontextmanager
async def forge_client(
    timeout: float = TIMEOUT_GENERATION,
) -> AsyncGenerator[httpx.AsyncClient, None]:
    """
    Async context manager that yields a pre-configured httpx client.

    Automatically applies HTTP Basic Auth when FORGE_API_USER is set in
    the environment, so individual tools never handle credentials directly.
    """
    auth = (FORGE_API_USER, FORGE_API_PASSWORD) if FORGE_API_USER else None
    async with httpx.AsyncClient(
        base_url=FORGE_URL,
        auth=auth,
        timeout=timeout,
    ) as client:
        yield client


def encode_image(path: str) -> str:
    """Read an image file and return it as a base64 string."""
    return base64.b64encode(Path(path).read_bytes()).decode("utf-8")


def decode_and_save(b64: str, path: str) -> None:
    """Decode a base64 string and write it to *path*."""
    Path(path).write_bytes(base64.b64decode(b64))


def image_size_from_bytes(data: bytes) -> tuple[int, int] | None:
    """Read (width, height) from a PNG or JPEG file header. No PIL needed."""
    # PNG: 8-byte signature, then the IHDR chunk carries width/height at offset 16.
    if data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) >= 24:
        w = int.from_bytes(data[16:20], "big")
        h = int.from_bytes(data[20:24], "big")
        return (w, h) if w and h else None

    # JPEG: walk marker segments until a SOF (start of frame) is found.
    if data[:2] == b"\xff\xd8":
        pos, n = 2, len(data)
        while pos + 9 <= n:
            if data[pos] != 0xFF:
                pos += 1
                continue
            marker = data[pos + 1]
            if marker in (0x01, 0xD8) or 0xD0 <= marker <= 0xD7:
                pos += 2  # standalone markers carry no length field
                continue
            seg_len = int.from_bytes(data[pos + 2 : pos + 4], "big")
            if 0xC0 <= marker <= 0xCF and marker not in (0xC4, 0xC8, 0xCC):
                h = int.from_bytes(data[pos + 5 : pos + 7], "big")
                w = int.from_bytes(data[pos + 7 : pos + 9], "big")
                if w and h:
                    return w, h
            pos += 2 + seg_len

    return None


def image_size(path: str) -> tuple[int, int] | None:
    """Read (width, height) from a PNG/JPEG file. Returns None if unreadable."""
    try:
        return image_size_from_bytes(Path(path).read_bytes())
    except OSError:
        return None


def fit_within(
    width: int, height: int, max_pixels: float, multiple: int = 16
) -> tuple[int, int]:
    """
    Scale (width, height) down so that width*height <= max_pixels.

    Preserves the aspect ratio and never upscales. Both sides are always
    snapped to a multiple of `multiple`: Flux.2's VAE patchifies latents in
    2x2 chunks on top of its 8x downsample, so image dimensions must be
    divisible by 16 (e.g. an odd height like 821 crashes the encode).

    When scaling down under a cap, sides are floored to the multiple so the
    result stays within `max_pixels`; otherwise each side is rounded to the
    nearest multiple. Returns at least one `multiple` on each side.
    """
    if max_pixels > 0 and width * height > max_pixels:
        scale = (max_pixels / (width * height)) ** 0.5
        # Floor when scaling down so we never exceed the cap again.
        width = int(width * scale) // multiple * multiple
        height = int(height * scale) // multiple * multiple
    else:
        # No downscaling needed: snap to the nearest multiple anyway, since
        # Flux.2 requires dimensions divisible by 16 even at native size.
        width = round(width / multiple) * multiple
        height = round(height / multiple) * multiple
    return max(width, multiple), max(height, multiple)


def format_error(response: httpx.Response) -> str:
    try:
        detail = response.json().get("detail", response.text)
    except Exception:
        detail = response.text
    return f"Forge error {response.status_code}: {detail}"
