"""A small on-disk record of which documents have already been accepted."""

import json
from pathlib import Path


class DocumentRegistry:
    """Maps a file hash to the document we stored for it."""

    def __init__(self, registry_path: str | Path = "data/registry.json"):
        self.path = Path(registry_path)
        self._records: dict[str, dict] = {}
        if self.path.exists():
            self._records = json.loads(self.path.read_text())

    def get(self, file_hash: str) -> dict | None:
        return self._records.get(file_hash)

    def add(self, file_hash: str, doc_id: str, filename: str, page_count: int) -> None:
        self._records[file_hash] = {
            "doc_id": doc_id,
            "filename": filename,
            "page_count": page_count,
        }
        self._save()

    def all_documents(self) -> list[dict]:
        return list(self._records.values())

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self._records, indent=2))