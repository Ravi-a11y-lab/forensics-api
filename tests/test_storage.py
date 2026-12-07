import asyncio
import hashlib

import pytest

from app.services.storage import (
    CHUNK_SIZE,
    FileTooLargeError,
    UnsupportedMediaError,
    save_upload,
)

JPEG = b"\xff\xd8\xff\xe0"


class FakeUpload:
    def __init__(self, data: bytes):
        self._data = data
        self._pos = 0

    async def read(self, size: int = -1) -> bytes:
        end = len(self._data) if size < 0 else self._pos + size
        chunk = self._data[self._pos:end]
        self._pos = end
        return chunk


def run(coro):
    return asyncio.run(coro)


def test_saves_file_and_hash_matches(tmp_path):
    data = JPEG + b"x" * 100
    saved = run(save_upload(FakeUpload(data), tmp_path, max_bytes=10_000))
    assert saved.sha256 == hashlib.sha256(data).hexdigest()
    assert saved.path.read_bytes() == data
    assert saved.media_type == "image/jpeg"
    assert saved.size == len(data)


def test_multi_chunk_file_hash_matches(tmp_path):
    data = JPEG + b"y" * (2 * CHUNK_SIZE + 123)
    saved = run(save_upload(FakeUpload(data), tmp_path, max_bytes=10 * CHUNK_SIZE))
    assert saved.sha256 == hashlib.sha256(data).hexdigest()
    assert saved.size == len(data)


def test_too_large_rejected_and_cleaned_up(tmp_path):
    data = JPEG + b"x" * 100
    with pytest.raises(FileTooLargeError):
        run(save_upload(FakeUpload(data), tmp_path, max_bytes=50))
    assert list(tmp_path.iterdir()) == []


def test_unsupported_type_rejected_and_nothing_written(tmp_path):
    with pytest.raises(UnsupportedMediaError):
        run(save_upload(FakeUpload(b"MZ\x90\x00 not media"), tmp_path, max_bytes=10_000))
    assert list(tmp_path.iterdir()) == []