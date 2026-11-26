"""Uploaded files are stored under random names; the client's file name never becomes a path."""

from __future__ import annotations

import re
import uuid
from pathlib import Path

_SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


def _check_id(value: str, what: str) -> str:
    if not _SAFE_ID.fullmatch(value):
        raise ValueError(f"invalid {what}")
    return value


class FileStore:
    def __init__(self, root: Path) -> None:
        self.root = root

    def _dir(self, owner_id: str, collection_id: str) -> Path:
        return (
            self.root / _check_id(owner_id, "owner id") / _check_id(collection_id, "collection id")
        )

    def save(self, owner_id: str, collection_id: str, data: bytes) -> str:
        directory = self._dir(owner_id, collection_id)
        directory.mkdir(parents=True, exist_ok=True)
        stored_name = uuid.uuid4().hex
        (directory / stored_name).write_bytes(data)
        return stored_name

    def path(self, owner_id: str, collection_id: str, stored_name: str) -> Path:
        return self._dir(owner_id, collection_id) / _check_id(stored_name, "stored name")

    def delete(self, owner_id: str, collection_id: str, stored_name: str) -> None:
        self.path(owner_id, collection_id, stored_name).unlink(missing_ok=True)
