"""UTF-8 manifest text reader for the local filesystem."""

from pathlib import Path


class UTF8ManifestTextReader:
    def __call__(self, path: Path, /) -> str:
        return path.read_text(encoding="utf-8")
