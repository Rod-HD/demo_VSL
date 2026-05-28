"""Dataset splitting and versioning."""

from vsl.splitting.base import PARTITIONS, SplitResult, Splitter
from vsl.splitting.kfold import KFoldSplitter
from vsl.splitting.loso import LeaveOneSignerOutSplitter
from vsl.splitting.pipeline import (
    assert_no_signer_leakage,
    build_splitter,
    default_split_output,
    resolve_class_policies,
    run_splitting_pipeline,
    write_split_manifest,
)
from vsl.splitting.signer_holdout import SignerHoldoutSplitter

__all__ = [
    "PARTITIONS",
    "KFoldSplitter",
    "LeaveOneSignerOutSplitter",
    "SignerHoldoutSplitter",
    "SplitResult",
    "Splitter",
    "assert_no_signer_leakage",
    "build_splitter",
    "default_split_output",
    "resolve_class_policies",
    "run_splitting_pipeline",
    "write_split_manifest",
]
