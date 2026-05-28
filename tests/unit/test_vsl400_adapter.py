"""Unit tests for ``vsl.ingestion.adapters.vsl400`` (task 3.4).

Covers tasks.md task 3.4 (Phase 2 - External Dataset Integration):

* :meth:`Vsl400Adapter.stage` reads the Zenodo records API, downloads each
  file, extracts ``.zip`` artifacts, and writes a ``staged.json`` recording
  the access date, license metadata, and per-file ``xxh3_64`` chunk hashes.
* :meth:`Vsl400Adapter.stage` is **resumable** - a file already present on
  disk with the matching size and MD5 checksum is not re-downloaded.
* :meth:`Vsl400Adapter.stage` is **idempotent** - a second invocation
  whose recorded chunk hashes still match on-disk files skips the API
  call entirely.
* :meth:`Vsl400Adapter.iter_samples` yields one
  :class:`~vsl.ingestion.adapters.base.ExternalSample` per video in the
  expected directory layout, leaving ``mapped_label=None`` for the
  downstream alias table (Requirement 2.3).
* :meth:`Vsl400Adapter.iter_samples` raises :class:`RuntimeError` when
  invoked before :meth:`Vsl400Adapter.stage`.
* :meth:`Vsl400Adapter.iter_samples` produces a deterministic ordering
  across repeated calls.

Validates: Requirements 2.1, 2.5.
Design: Component 2 External Ingestion Pipeline.
"""

from __future__ import annotations

import hashlib
import io
import json
import zipfile
from pathlib import Path

import pytest
import xxhash

from vsl.ingestion.adapters.base import ExternalSample
from vsl.ingestion.adapters.vsl400 import (
    EXTRACTED_DIRNAME,
    STAGED_JSON_NAME,
    Vsl400Adapter,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _FakeResponse:
    """Minimal ``urlopen``-style context manager returning ``data``."""

    def __init__(self, data: bytes) -> None:
        self._buffer = io.BytesIO(data)

    def __enter__(self) -> "_FakeResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:  # noqa: D401
        self._buffer.close()

    def read(self, size: int = -1) -> bytes:
        return self._buffer.read(size) if size != -1 else self._buffer.read()


def _make_zip_bytes(members: dict[str, bytes]) -> bytes:
    """Serialize ``members`` as an in-memory ``.zip``."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for name, payload in members.items():
            zf.writestr(name, payload)
    return buf.getvalue()


def _md5(data: bytes) -> str:
    return hashlib.md5(data).hexdigest()  # noqa: S324 - parity with Zenodo API


def _xxh3_64(data: bytes) -> str:
    h = xxhash.xxh3_64()
    h.update(data)
    return h.hexdigest()


def _build_api_payload(
    record_id: str,
    files: list[tuple[str, bytes, str]],
    *,
    license_id: str = "cc-by-4.0",
    license_url: str = "https://creativecommons.org/licenses/by/4.0/legalcode",
) -> bytes:
    """Construct a Zenodo records-API JSON envelope and return its bytes.

    ``files`` is a list of ``(key, data, url)`` tuples.
    """
    return json.dumps(
        {
            "id": int(record_id) if record_id.isdigit() else record_id,
            "metadata": {
                "title": "VSL400",
                "license": {"id": license_id, "url": license_url},
            },
            "files": [
                {
                    "key": key,
                    "size": len(data),
                    "checksum": f"md5:{_md5(data)}",
                    "links": {"self": url},
                }
                for key, data, url in files
            ],
        }
    ).encode("utf-8")


class _UrlopenStub:
    """Programmable urlopen mock that maps URL prefixes to byte payloads.

    The stub also tracks call counts per URL so the tests can assert that
    a resume / idempotency code path skipped a particular download.
    """

    def __init__(self, mapping: dict[str, bytes]) -> None:
        self._mapping = dict(mapping)
        self.calls: list[str] = []

    def __call__(self, url: str, *args, **kwargs) -> _FakeResponse:
        self.calls.append(url)
        if url not in self._mapping:
            raise AssertionError(f"unexpected urlopen call: {url}")
        return _FakeResponse(self._mapping[url])


# ---------------------------------------------------------------------------
# stage()
# ---------------------------------------------------------------------------


class TestVsl400AdapterStage:
    """End-to-end staging behaviour, with all network IO mocked."""

    def _basic_setup(self, tmp_path: Path) -> tuple[Vsl400Adapter, _UrlopenStub, Path, bytes]:
        """Create an adapter wired to a stub urlopen with one zip artifact."""
        zip_bytes = _make_zip_bytes(
            {
                "xin_chao/signer_01/front.mp4": b"fakevideo-A",
                "xin_chao/signer_01/side.mp4": b"fakevideo-B",
                "cam_on/signer_02/front.mp4": b"fakevideo-C",
            }
        )

        record_id = "17943574"
        api_base = "https://zenodo.invalid/api/records"
        zip_url = "https://zenodo.invalid/api/records/17943574/files/vsl400.zip/content"

        api_payload = _build_api_payload(
            record_id=record_id,
            files=[("vsl400.zip", zip_bytes, zip_url)],
        )

        urlopen = _UrlopenStub(
            {
                f"{api_base}/{record_id}": api_payload,
                zip_url: zip_bytes,
            }
        )
        adapter = Vsl400Adapter(
            record_id=record_id,
            zenodo_api_base=api_base,
            urlopen=urlopen,
        )
        dest = tmp_path / "vsl400_stage"
        return adapter, urlopen, dest, zip_bytes

    def test_stage_downloads_files_extracts_zip_records_license(
        self, tmp_path: Path
    ) -> None:
        adapter, urlopen, dest, zip_bytes = self._basic_setup(tmp_path)

        result = adapter.stage(dest)

        # File landed under dest_dir/{key}.
        zip_path = dest / "vsl400.zip"
        assert zip_path.exists()
        assert zip_path.read_bytes() == zip_bytes

        # Zip was extracted under dest_dir/extracted/{stem}/.
        extracted_root = dest / EXTRACTED_DIRNAME / "vsl400"
        assert (extracted_root / "xin_chao" / "signer_01" / "front.mp4").exists()
        assert (extracted_root / "xin_chao" / "signer_01" / "side.mp4").exists()
        assert (extracted_root / "cam_on" / "signer_02" / "front.mp4").exists()

        # staged.json exists with license + chunk hashes.
        staged = json.loads((dest / STAGED_JSON_NAME).read_text(encoding="utf-8"))
        assert staged["name"] == "vsl400"
        assert staged["source_url"] == "https://zenodo.org/records/17943574"
        assert staged["record_id"] == "17943574"
        assert staged["license_id"] == "cc-by-4.0"
        assert staged["license_url"] == (
            "https://creativecommons.org/licenses/by/4.0/legalcode"
        )
        assert staged["access_date"]  # ISO timestamp non-empty

        # chunk_hashes are valid xxh3_64 hex (16 chars) and cover the zip
        # plus extracted files.
        chunk_hashes = staged["chunk_hashes"]
        assert "vsl400.zip" in chunk_hashes
        assert chunk_hashes["vsl400.zip"] == _xxh3_64(zip_bytes)
        for digest in chunk_hashes.values():
            assert isinstance(digest, str)
            assert len(digest) == 16
            int(digest, 16)  # valid hex
        # Extracted videos appear too.
        assert any(
            k.endswith("xin_chao/signer_01/front.mp4")
            for k in chunk_hashes
        )

        # StagedDataset return value matches the on-disk record.
        assert result.name == "vsl400"
        assert result.path == dest
        assert result.access_date == staged["access_date"]
        assert result.chunk_hashes == chunk_hashes

        # Two urlopen calls: API + zip download.
        assert len(urlopen.calls) == 2

    def test_stage_resumes_when_file_already_matches(self, tmp_path: Path) -> None:
        adapter, urlopen, dest, zip_bytes = self._basic_setup(tmp_path)

        # Pre-place the zip with the correct bytes so size+md5 match.
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "vsl400.zip").write_bytes(zip_bytes)

        adapter.stage(dest)

        # API call happened (no staged.json yet), but the zip itself was
        # not re-downloaded.
        api_calls = [u for u in urlopen.calls if u.endswith("/17943574")]
        download_calls = [u for u in urlopen.calls if u.endswith("/content")]
        assert len(api_calls) == 1
        assert download_calls == []  # resume skipped the download

    def test_stage_promotes_matching_part_file_without_redownload(self, tmp_path: Path) -> None:
        adapter, urlopen, dest, zip_bytes = self._basic_setup(tmp_path)

        dest.mkdir(parents=True, exist_ok=True)
        (dest / "vsl400.zip.part").write_bytes(zip_bytes)

        adapter.stage(dest)

        assert (dest / "vsl400.zip").read_bytes() == zip_bytes
        assert not (dest / "vsl400.zip.part").exists()
        download_calls = [u for u in urlopen.calls if u.endswith("/content")]
        assert download_calls == []

    def test_stage_second_invocation_is_idempotent(self, tmp_path: Path) -> None:
        adapter, urlopen, dest, _ = self._basic_setup(tmp_path)

        adapter.stage(dest)
        first_call_count = len(urlopen.calls)

        # Second call: hashes still match, so the API is not called and
        # nothing is downloaded again.
        adapter.stage(dest)
        assert len(urlopen.calls) == first_call_count

    def test_stage_records_chunk_hashes_match_xxh3_64_of_files(
        self, tmp_path: Path
    ) -> None:
        adapter, _, dest, _ = self._basic_setup(tmp_path)
        result = adapter.stage(dest)

        for rel, expected in result.chunk_hashes.items():
            actual = _xxh3_64((dest / rel).read_bytes())
            assert actual == expected, f"hash mismatch for {rel}"


# ---------------------------------------------------------------------------
# iter_samples()
# ---------------------------------------------------------------------------


class TestVsl400AdapterIterSamples:
    """Sample iteration over the staged extracted directory tree."""

    def _stage_with_layout(
        self,
        tmp_path: Path,
        members: dict[str, bytes],
    ) -> Vsl400Adapter:
        """Stage a fake zip whose internal layout is ``members``."""
        zip_bytes = _make_zip_bytes(members)
        record_id = "17943574"
        api_base = "https://zenodo.invalid/api/records"
        zip_url = (
            "https://zenodo.invalid/api/records/17943574/files/vsl400.zip/content"
        )
        urlopen = _UrlopenStub(
            {
                f"{api_base}/{record_id}": _build_api_payload(
                    record_id, [("vsl400.zip", zip_bytes, zip_url)]
                ),
                zip_url: zip_bytes,
            }
        )
        adapter = Vsl400Adapter(
            record_id=record_id,
            zenodo_api_base=api_base,
            urlopen=urlopen,
        )
        adapter.stage(tmp_path / "vsl400_stage")
        return adapter

    def test_iter_samples_label_first_layout(self, tmp_path: Path) -> None:
        adapter = self._stage_with_layout(
            tmp_path,
            {
                "xin_chao/signer_01/front.mp4": b"a",
                "xin_chao/signer_01/side.mp4": b"b",
                "xin_chao/signer_02/front.mp4": b"c",
                "cam_on/signer_03/top.mp4": b"d",
            },
        )

        samples = list(adapter.iter_samples())
        assert len(samples) == 4

        # All samples have the expected adapter contract.
        for sample in samples:
            assert isinstance(sample, ExternalSample)
            assert sample.modality == "video"
            # mapped_label deferred to the alias-table mapping per Req 2.3.
            assert sample.mapped_label is None
            assert sample.video_path is not None
            assert sample.video_path.exists()
            assert sample.external_id.startswith("vsl400/")

        labels = {s.original_label for s in samples}
        signers = {s.signer_id for s in samples}
        assert labels == {"xin_chao", "cam_on"}
        assert signers == {"signer_01", "signer_02", "signer_03"}

    def test_iter_samples_view_first_layout(self, tmp_path: Path) -> None:
        # Top-level directories are dominated by view names, so the
        # adapter selects the view-first layout.
        adapter = self._stage_with_layout(
            tmp_path,
            {
                "front/xin_chao/signer_01.mp4": b"a",
                "front/cam_on/signer_02.mp4": b"b",
                "side/xin_chao/signer_01.mp4": b"c",
                "side/cam_on/signer_02.mp4": b"d",
                "top/xin_chao/signer_01.mp4": b"e",
            },
        )

        samples = list(adapter.iter_samples())
        labels = {s.original_label for s in samples}
        signers = {s.signer_id for s in samples}
        assert labels == {"xin_chao", "cam_on"}
        assert signers == {"signer_01", "signer_02"}

    def test_iter_samples_before_stage_raises_runtime_error(self) -> None:
        adapter = Vsl400Adapter(urlopen=lambda *a, **kw: None)
        with pytest.raises(RuntimeError):
            list(adapter.iter_samples())

    def test_iter_samples_is_deterministic(self, tmp_path: Path) -> None:
        adapter = self._stage_with_layout(
            tmp_path,
            {
                "alpha/signer_01/front.mp4": b"a",
                "alpha/signer_02/side.mp4": b"b",
                "beta/signer_03/front.mp4": b"c",
                "gamma/signer_04/top.mp4": b"d",
                "alpha/signer_05/side.mp4": b"e",
            },
        )

        first = [s.external_id for s in adapter.iter_samples()]
        second = [s.external_id for s in adapter.iter_samples()]
        assert first == second
        # Sorted lexicographically by external_id.
        assert first == sorted(first)
