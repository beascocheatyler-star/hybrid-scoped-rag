"""Read an uploaded file without holding more than the size limit in memory.

Starlette spools multipart files to a temporary file, but ``await
upload.read()`` would then load all of it, so a 2 GB upload against a 200 MB
limit cost 2 GB of RAM before being refused. ``read_capped`` reads in 1 MiB
blocks and stops one block past the limit.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

BLOCK = 1024 * 1024


async def read_capped(upload: Any, limit: int) -> Tuple[Optional[bytes], int]:
    """Return ``(data, size)``. ``data`` is None when the file exceeds
    ``limit`` bytes; ``size`` is then the real size if the server knows it,
    else a lower bound."""
    known = getattr(upload, "size", None)
    if isinstance(known, int) and known > limit:
        return None, known
    parts = []
    total = 0
    while True:
        block = await upload.read(BLOCK)
        if not block:
            break
        total += len(block)
        if total > limit:
            return None, known if isinstance(known, int) and known > total else total
        parts.append(block)
    return b"".join(parts), total


def too_big_reason(size: int, limit_mb: int, exact: bool = True) -> str:
    mb = size / 1024 / 1024
    if exact:
        return "File is {:.1f} MB; the limit is {} MB.".format(mb, limit_mb)
    return "File is over {} MB (the limit).".format(limit_mb)
