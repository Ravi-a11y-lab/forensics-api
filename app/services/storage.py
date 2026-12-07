import hashlib
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import aiofiles

from app.services.file_validation import sniff_media_type

CHUNK_SIZE = 1024 * 1024  # 1 MB


class UnsupportedMediaError(Exception):
    pass


class FileTooLargeError(Exception):
    pass


class AsyncReadable(Protocol):
    async def read(self, size: int = -1) -> bytes: ...


@dataclass(frozen=True)
class SavedFile:
    job_id: str
    path: Path
    sha256: str
    media_type: str
    size: int


async def save_upload(file: AsyncReadable, dest_dir: Path, max_bytes: int) -> SavedFile:
    head = await file.read(CHUNK_SIZE)
    media_type = sniff_media_type(head)
    if media_type is None:
        raise UnsupportedMediaError("unsupported or unrecognized file type")

    dest_dir.mkdir(parents=True, exist_ok=True)
    job_id = uuid.uuid4().hex
    path = dest_dir / job_id
    digest = hashlib.sha256()
    size = 0
    chunk = head

    try:
        async with aiofiles.open(path, "wb") as out:
            while chunk:
                size += len(chunk)
                if size > max_bytes:
                    raise FileTooLargeError("file exceeds size limit")
                digest.update(chunk)
                await out.write(chunk)
                chunk = await file.read(CHUNK_SIZE)
    except BaseException:
        path.unlink(missing_ok=True)  # never leave a partial file behind
        raise

    return SavedFile(job_id, path, digest.hexdigest(), media_type, size)