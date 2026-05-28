"""Class-policy resolution, leakage checks, and split manifest writing.

Validates: Requirements 5.3, 5.5, 5.6.
Design: Component 5 Splitting Pipeline - Policy resolution and leakage check.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from vsl.common.manifests import read_parquet, write_parquet
from vsl.common.paths import PROJECT_ROOT, assert_under_root
from vsl.splitting.base import SplitResult, Splitter
from vsl.splitting.kfold import KFoldSplitter
from vsl.splitting.loso import LeaveOneSignerOutSplitter
from vsl.splitting.signer_holdout import SignerHoldoutSplitter

__all__ = [
    "assert_no_signer_leakage",
    "build_splitter",
    "resolve_class_policies",
    "run_splitting_pipeline",
    "write_split_manifest",
]


def resolve_class_policies(manifest: pd.DataFrame) -> dict[str, str]:
    """Resolve the configured low-resource policy per class."""
    if "label_class_idx" not in manifest.columns:
        return {}
    if "signer_id" not in manifest.columns:
        return {str(label): "kfold" for label in sorted(manifest["label_class_idx"].unique())}

    policies: dict[str, str] = {}
    for label, group in manifest.groupby("label_class_idx", sort=True):
        signers = {str(item) for item in group["signer_id"].dropna() if str(item).strip()}
        if len(signers) >= 2:
            policy = "signer_holdout"
        elif len(group) >= 2:
            policy = "kfold"
        else:
            policy = "kfold"
        policies[str(label)] = policy
    return policies


def assert_no_signer_leakage(manifest: pd.DataFrame, assignments: pd.DataFrame) -> None:
    """Raise if a signer appears in more than one partition."""
    if "signer_id" not in manifest.columns:
        return
    joined = assignments[["sample_id", "partition"]].merge(
        manifest[["sample_id", "signer_id"]], on="sample_id", how="left"
    )
    for signer_id, group in joined.dropna(subset=["signer_id"]).groupby("signer_id"):
        partitions = sorted(set(group["partition"].astype(str)))
        if len(partitions) > 1:
            raise ValueError(f"signer leakage detected for {signer_id!r}: {partitions}")


def build_splitter(config: dict[str, Any]) -> Splitter:
    """Build a splitter from a config mapping."""
    name = str(config.get("name", "signer_holdout"))
    if name == "signer_holdout":
        ratios = config.get("ratios", [0.70, 0.15, 0.15])
        if len(ratios) != 3:
            raise ValueError("signer_holdout.ratios must contain three values")
        return SignerHoldoutSplitter(ratios=(float(ratios[0]), float(ratios[1]), float(ratios[2])))
    if name == "loso":
        return LeaveOneSignerOutSplitter()
    if name == "kfold":
        return KFoldSplitter(k=int(config.get("k", 5)))
    raise ValueError(f"Unsupported splitter {name!r}")


def run_splitting_pipeline(
    *,
    manifest_path: str | Path,
    output_path: str | Path,
    splitter: Splitter,
    seed: int,
) -> SplitResult:
    """Load a manifest, run a splitter, validate leakage, and write output."""
    manifest = read_parquet(manifest_path)
    result = splitter.split(manifest, seed)
    policies = resolve_class_policies(manifest)
    if policies:
        assignments = result.assignments.merge(
            manifest[["sample_id", "label_class_idx"]], on="sample_id", how="left"
        )
        assignments["class_policy"] = assignments["label_class_idx"].map(
            lambda value: policies.get(str(value), result.splitter)
        )
        assignments = assignments.drop(columns=["label_class_idx"])
        result = SplitResult(
            assignments=assignments,
            policy_per_class=policies,
            input_manifest_hash=result.input_manifest_hash,
            seed=result.seed,
            splitter=result.splitter,
        )
    if splitter.name == "signer_holdout":
        assert_no_signer_leakage(manifest, result.assignments)
    write_split_manifest(result, output_path)
    return result


def write_split_manifest(result: SplitResult, output_path: str | Path) -> Path:
    """Write split assignments and a JSON metadata sidecar."""
    target = write_parquet(result.to_frame(), output_path)
    metadata_path = assert_under_root(target.with_suffix(target.suffix + ".meta.json"))
    metadata = {
        "splitter": result.splitter,
        "seed": int(result.seed),
        "input_manifest_hash": result.input_manifest_hash,
        "policy_per_class": result.policy_per_class,
        "summary": result.summary(),
    }
    tmp_path = metadata_path.with_suffix(metadata_path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8")
    tmp_path.replace(metadata_path)
    return target


def default_split_output(split_id: str) -> Path:
    """Return the default split manifest path for ``split_id``."""
    return assert_under_root(PROJECT_ROOT / "data" / "splits" / f"{split_id}.parquet")
