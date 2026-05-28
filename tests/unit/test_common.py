"""Smoke unit tests for ``vsl.common``.

Covers tasks.md task 1.8 (Phase 0 - Environment and Bootstrap):

* ``seed_all`` produces identical NumPy and torch draws across two calls.
* ``compute_manifest_hash`` is stable under row-order permutation when the
  hash is computed with ``sort_by=["sample_id"]``, and is also stable under
  the default sort (which sorts by every column).
* ``paths.assert_under_root`` accepts a path inside the project root and
  rejects paths outside it (including ``..`` traversal escapes), and
  ``paths.keypoints_dir`` rejects a backend name that contains a path
  separator.

Validates: Requirements 5.4, 11.5, 11.6.
Design: Cross-cutting Concerns - Reproducibility, Configuration System.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
import torch

from vsl.common import manifests, paths, seeding


# ---------------------------------------------------------------------------
# seed_all
# ---------------------------------------------------------------------------


class TestSeedAll:
    """Reproducibility contract from Requirement 11.5."""

    def test_numpy_default_rng_draws_match_after_reseed(self) -> None:
        """Two ``seed_all`` calls produce identical ``default_rng`` draws."""
        seeding.seed_all(42)
        first = seeding.default_rng().random(8)

        seeding.seed_all(42)
        second = seeding.default_rng().random(8)

        np.testing.assert_array_equal(first, second)

    def test_numpy_legacy_global_draws_match_after_reseed(self) -> None:
        """Legacy ``np.random.*`` callers also see deterministic draws."""
        seeding.seed_all(42)
        first = np.random.rand(8)

        seeding.seed_all(42)
        second = np.random.rand(8)

        np.testing.assert_array_equal(first, second)

    def test_python_random_module_matches_after_reseed(self) -> None:
        """``random.random`` is also reseeded by ``seed_all``."""
        import random

        seeding.seed_all(42)
        first = [random.random() for _ in range(8)]

        seeding.seed_all(42)
        second = [random.random() for _ in range(8)]

        assert first == second

    def test_torch_cpu_draws_match_after_reseed(self) -> None:
        """``torch.rand`` is reproducible after a second ``seed_all`` call."""
        seeding.seed_all(42)
        first = torch.rand(5)

        seeding.seed_all(42)
        second = torch.rand(5)

        assert torch.equal(first, second)

    def test_default_rng_raises_before_seed_all(self) -> None:
        """Forgetting to call ``seed_all`` is a hard error, not a silent miss."""
        # Force a clean module state so the test does not depend on order.
        seeding._DEFAULT_RNG = None  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="seed_all"):
            seeding.default_rng()

    def test_negative_seed_rejected(self) -> None:
        """Negative seeds are rejected before any global state is touched."""
        with pytest.raises(ValueError):
            seeding.seed_all(-1)


# ---------------------------------------------------------------------------
# compute_manifest_hash
# ---------------------------------------------------------------------------


def _toy_manifest() -> pd.DataFrame:
    """Build a small, mixed-dtype manifest with a ``sample_id`` column."""
    return pd.DataFrame(
        {
            "sample_id": ["s_003", "s_001", "s_002", "s_004"],
            "label": ["xin chào", "cảm ơn", "tạm biệt", "xin lỗi"],
            "signer_id": ["A", "B", "A", "C"],
            "duration_s": [1.5, 2.0, 1.25, 1.75],
        }
    )


class TestComputeManifestHash:
    """Stability contract from design Cross-cutting Concerns / Property 11."""

    def test_hash_is_stable_under_row_permutation_when_sorted_by_sample_id(
        self,
    ) -> None:
        df = _toy_manifest()
        permuted = df.sample(frac=1.0, random_state=0).reset_index(drop=True)

        original_hash = manifests.compute_manifest_hash(df, sort_by=["sample_id"])
        permuted_hash = manifests.compute_manifest_hash(permuted, sort_by=["sample_id"])

        assert original_hash == permuted_hash

    def test_default_hash_is_stable_under_row_permutation(self) -> None:
        """Without ``sort_by`` the function still sorts by every column."""
        df = _toy_manifest()
        permuted = df.sample(frac=1.0, random_state=1).reset_index(drop=True)

        assert manifests.compute_manifest_hash(df) == manifests.compute_manifest_hash(
            permuted
        )

    def test_hash_changes_when_a_value_changes(self) -> None:
        """A real content change must produce a different hash."""
        df = _toy_manifest()
        mutated = df.copy()
        mutated.loc[0, "label"] = "khác"

        assert manifests.compute_manifest_hash(df, sort_by=["sample_id"]) != (
            manifests.compute_manifest_hash(mutated, sort_by=["sample_id"])
        )

    def test_hash_format_is_xxh3_64_hex(self) -> None:
        """xxh3_64 hex digests are 16 lowercase hex characters."""
        h = manifests.compute_manifest_hash(_toy_manifest(), sort_by=["sample_id"])
        assert len(h) == 16
        assert all(ch in "0123456789abcdef" for ch in h)

    def test_missing_sort_column_raises_keyerror(self) -> None:
        with pytest.raises(KeyError):
            manifests.compute_manifest_hash(_toy_manifest(), sort_by=["does_not_exist"])


# ---------------------------------------------------------------------------
# paths
# ---------------------------------------------------------------------------


class TestPaths:
    """Project-root containment contract from Requirement 11.6."""

    def test_assert_under_root_accepts_path_inside_root(self) -> None:
        resolved = paths.assert_under_root("D:/Duy/LVCF/DACD/model/data/foo.parquet")
        assert resolved.is_absolute()
        assert resolved.is_relative_to(paths.PROJECT_ROOT)

    def test_assert_under_root_accepts_root_itself(self) -> None:
        resolved = paths.assert_under_root(paths.PROJECT_ROOT)
        assert resolved == paths.PROJECT_ROOT

    def test_assert_under_root_rejects_other_drive(self) -> None:
        with pytest.raises(ValueError, match="escapes project root"):
            paths.assert_under_root("C:/Windows/system32")

    def test_assert_under_root_rejects_traversal_escape(self) -> None:
        # `D:/Duy/LVCF/DACD/model/../escape.txt` resolves to
        # `D:/Duy/LVCF/DACD/escape.txt`, which is one level above the root.
        with pytest.raises(ValueError, match="escapes project root"):
            paths.assert_under_root("D:/Duy/LVCF/DACD/model/../escape.txt")

    def test_keypoints_dir_returns_path_under_root(self) -> None:
        d = paths.keypoints_dir("mediapipe")
        assert d == paths.PROJECT_ROOT / "data" / "keypoints" / "mediapipe"
        assert d.is_relative_to(paths.PROJECT_ROOT)

    def test_keypoints_dir_rejects_traversal_backend_name(self) -> None:
        with pytest.raises(ValueError):
            paths.keypoints_dir("../escape")

    def test_keypoints_dir_rejects_separator_in_backend_name(self) -> None:
        with pytest.raises(ValueError):
            paths.keypoints_dir("media/pipe")

    def test_keypoints_dir_rejects_empty_backend_name(self) -> None:
        with pytest.raises(ValueError):
            paths.keypoints_dir("")

    def test_other_stage_dirs_are_under_root(self) -> None:
        for d in (
            paths.manifests_dir(),
            paths.augmented_dir("mediapipe"),
            paths.splits_dir(),
            paths.reports_dir(),
            paths.runs_dir(),
            paths.external_dir(),
        ):
            assert d.is_relative_to(paths.PROJECT_ROOT)
