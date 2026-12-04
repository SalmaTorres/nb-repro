"""PyPI HTTPS secondary adapter implementing PackageRegistryPort."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from nb_repro.domain.models import InvalidRegistryMetadataError, RegistryLookupError


class PyPIRegistryAdapter:
    """Queries PyPI JSON API, downloads verified wheels, and inspects wheel RECORD manifests."""

    def __init__(self, base_url: str = "https://pypi.org/pypi") -> None:
        self._base_url = base_url.rstrip("/")

    def get_package_metadata(
        self,
        package_name: str,
        network_timeout: float = 15.0,
    ) -> Mapping[str, Any]:
        """Fetch package JSON metadata from PyPI within network_timeout seconds.

        Returns an empty dict only for HTTP 404 (package does not exist).
        Raises RegistryLookupError for network failures and InvalidRegistryMetadataError
        for successful responses that do not contain a releases mapping.
        """
        encoded = urllib.parse.quote(package_name.strip())
        url = f"{self._base_url}/{encoded}/json"
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=network_timeout) as resp:
                payload = resp.read().decode("utf-8")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return {}
            raise RegistryLookupError(
                f"HTTP {exc.code} querying PyPI for {package_name!r}: {exc.reason}"
            ) from exc
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise RegistryLookupError(
                f"Network error querying PyPI for {package_name!r}: {exc}"
            ) from exc

        try:
            data = json.loads(payload)
        except json.JSONDecodeError as exc:
            raise InvalidRegistryMetadataError(
                f"Invalid JSON payload from PyPI for {package_name!r}: {exc}"
            ) from exc

        if not isinstance(data, dict) or not isinstance(data.get("releases"), Mapping):
            raise InvalidRegistryMetadataError(
                f"Missing or invalid releases metadata from PyPI for {package_name!r}"
            )
        return data

    def download_wheel(
        self,
        url: str,
        dest_path: str,
        expected_sha256: str,
        network_timeout: float = 15.0,
    ) -> str:
        """Download a wheel file and verify its SHA-256 hex digest."""
        target = Path(dest_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        digest = hashlib.sha256()
        req = urllib.request.Request(url)
        try:
            with urllib.request.urlopen(req, timeout=network_timeout) as resp, target.open("wb") as out:
                while chunk := resp.read(65536):
                    digest.update(chunk)
                    out.write(chunk)
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, OSError) as exc:
            target.unlink(missing_ok=True)
            raise RegistryLookupError(f"Error downloading wheel from {url}: {exc}") from exc

        actual = digest.hexdigest()
        if actual.lower() != expected_sha256.lower():
            target.unlink(missing_ok=True)
            raise RegistryLookupError(
                f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {actual}"
            )
        return str(target)

    def inspect_wheel_modules(self, wheel_path: str) -> frozenset[str]:
        """Inspect .dist-info/RECORD and top_level.txt inside wheel_path without extracting."""
        modules: set[str] = set()
        try:
            with zipfile.ZipFile(wheel_path, "r") as zf:
                names = zf.namelist()
                for entry in names:
                    if entry.endswith(".dist-info/top_level.txt"):
                        raw = zf.read(entry).decode("utf-8", errors="replace")
                        for line in raw.splitlines():
                            mod = line.strip().split("/")[0].strip()
                            if mod and not mod.startswith("."):
                                modules.add(mod)

                for entry in names:
                    if entry.endswith(".dist-info/RECORD"):
                        raw = zf.read(entry).decode("utf-8", errors="replace")
                        reader = csv.reader(io.StringIO(raw))
                        for row in reader:
                            if not row:
                                continue
                            rel = row[0].strip().lstrip("./")
                            if not rel:
                                continue
                            parts = rel.split("/")
                            head = parts[0]
                            if head.endswith(".dist-info") or head.endswith(".data") or head == "__pycache__":
                                continue
                            if len(parts) > 1:
                                modules.add(head)
                            elif head.endswith(".py"):
                                modules.add(head[:-3])
                            elif head.endswith((".pyd", ".so")):
                                modules.add(head.split(".")[0])
        except (OSError, zipfile.BadZipFile) as exc:
            raise RegistryLookupError(f"Failed inspecting wheel {wheel_path}: {exc}") from exc

        return frozenset(modules)
