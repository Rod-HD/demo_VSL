"""MMPose RTMPose whole-body keypoint extractor.

The class exposes a tested schema-slicing path independent of MMPose
runtime imports, while ``extract`` lazily imports MMPose/MMPDet for real
video processing.

Validates: Requirements 3.1, 3.2, 3.3.
Design: Component 3 - MMPoseRTMPoseExtractor.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import OmegaConf

from vsl.common.paths import PROJECT_ROOT, assert_under_root
from vsl.extractors.base import KeypointExtractor, KeypointSequence

__all__ = ["MMPoseRTMPoseExtractor"]


_DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "extractors" / "mmpose.yaml"


class MMPoseRTMPoseExtractor(KeypointExtractor):
    """Extract COCO-WholeBody keypoints with an RTMPose model."""

    def __init__(
        self,
        *,
        schema_name: str | None = None,
        config_path: str | Path = _DEFAULT_CONFIG,
        pose_config: str | Path | None = None,
        pose_checkpoint: str | Path | None = None,
        detector_config: str | Path | None = None,
        detector_checkpoint: str | Path | None = None,
        device: str = "cuda:0",
        bbox_score_threshold: float = 0.3,
        use_detector: bool = True,
    ) -> None:
        self.config_path = assert_under_root(config_path)
        self.config = OmegaConf.load(self.config_path)
        OmegaConf.resolve(self.config)
        selected_schema = schema_name or str(self.config.default_schema)
        if selected_schema not in self.config.schemas:
            raise ValueError(
                f"Unknown MMPose schema {selected_schema!r}; "
                f"available schemas: {sorted(self.config.schemas.keys())!r}"
            )
        self._schema_name = selected_schema
        self._schema = self.config.schemas[selected_schema]
        self.pose_config = Path(pose_config) if pose_config is not None else None
        self.pose_checkpoint = Path(pose_checkpoint) if pose_checkpoint is not None else None
        self.detector_config = Path(detector_config) if detector_config is not None else None
        self.detector_checkpoint = (
            Path(detector_checkpoint) if detector_checkpoint is not None else None
        )
        self.device = device
        self.bbox_score_threshold = float(bbox_score_threshold)
        self.use_detector = bool(use_detector)
        self._detector_model: Any | None = None
        self._pose_model: Any | None = None
        self._inference_detector: Any | None = None
        self._inference_topdown: Any | None = None
        self._init_default_scope: Any | None = None

    @property
    def schema_name(self) -> str:
        return self._schema_name

    @property
    def schema_dim(self) -> tuple[int, int]:
        k, d = self._schema.schema_dim
        return int(k), int(d)

    @property
    def version(self) -> str:
        try:
            import mmpose  # type: ignore

            return str(getattr(mmpose, "__version__", "unknown"))
        except ImportError:
            return "mmpose-not-imported"

    def extract(self, video_path: Path) -> KeypointSequence:
        """Run RTMPose whole-body inference over ``video_path``."""
        video_path = assert_under_root(video_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"video_path does not exist: {video_path}")
        if self.pose_config is None or self.pose_checkpoint is None:
            raise RuntimeError(
                "MMPoseRTMPoseExtractor requires pose_config and pose_checkpoint "
                "for real extraction."
            )
        if self.use_detector and (
            self.detector_config is None or self.detector_checkpoint is None
        ):
            raise RuntimeError(
                "MMPoseRTMPoseExtractor requires detector_config and detector_checkpoint "
                "for person detection."
            )

        try:
            import cv2  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "MMPoseRTMPoseExtractor requires cv2. "
                "Install project dependencies through scripts/install.py."
            ) from exc

        detector, pose_model = self._load_models()

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0

        keypoints: list[np.ndarray] = []
        confidence: list[np.ndarray] = []
        timestamps: list[float] = []
        frame_idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            if self.use_detector:
                self._init_default_scope("mmdet")
                bboxes = self._detect_person_bboxes(
                    self._inference_detector(detector, frame_bgr),
                    threshold=self.bbox_score_threshold,
                )
            else:
                height, width = frame_bgr.shape[:2]
                bboxes = np.asarray([[0, 0, width, height]], dtype=np.float32)
            self._init_default_scope("mmpose")
            pose_results = self._inference_topdown(pose_model, frame_bgr, bboxes=bboxes)
            frame_kpts, frame_conf = self.frame_from_pose_results(pose_results)
            keypoints.append(frame_kpts)
            confidence.append(frame_conf)
            pos_msec = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
            timestamps.append(pos_msec / 1000.0 if pos_msec > 0 else frame_idx / fps)
            frame_idx += 1

        cap.release()
        if not keypoints:
            raise RuntimeError(f"No frames decoded from video: {video_path}")

        return KeypointSequence(
            keypoints=np.stack(keypoints, axis=0),
            confidence=np.stack(confidence, axis=0),
            timestamps=np.asarray(timestamps, dtype=np.float64),
            fps=fps,
            source_video=str(video_path),
            extractor_name="mmpose_rtmpose",
            extractor_version=self.version,
            schema_name=self.schema_name,
        )

    def _load_models(self) -> tuple[Any, Any]:
        if (not self.use_detector or self._detector_model is not None) and self._pose_model is not None:
            return self._detector_model, self._pose_model

        try:
            from mmdet.apis import inference_detector, init_detector  # type: ignore
            from mmengine.registry import init_default_scope  # type: ignore
            from mmpose.apis import inference_topdown, init_model  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "MMPoseRTMPoseExtractor requires mmdet, mmengine, and mmpose. "
                "Install project dependencies through scripts/install.py."
            ) from exc

        self._inference_detector = inference_detector
        self._inference_topdown = inference_topdown
        self._init_default_scope = init_default_scope
        if self.use_detector:
            self._init_default_scope("mmdet")
            self._detector_model = init_detector(
                str(self.detector_config), str(self.detector_checkpoint), device=self.device
            )
        self._init_default_scope("mmpose")
        self._pose_model = init_model(
            str(self.pose_config), str(self.pose_checkpoint), device=self.device
        )
        return self._detector_model, self._pose_model

    def frame_from_pose_results(self, pose_results: Any) -> tuple[np.ndarray, np.ndarray]:
        """Convert MMPose top-down result objects into one frame array."""
        keypoints, scores = self._best_instance_arrays(pose_results)
        return self.frame_from_wholebody(keypoints, scores)

    def frame_from_wholebody(
        self,
        keypoints: np.ndarray | None,
        scores: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Slice a full 133-point COCO-WholeBody frame to this schema."""
        full_kpts = np.full((133, 2), np.nan, dtype=np.float32)
        full_conf = np.zeros((133,), dtype=np.float32)

        if keypoints is not None:
            arr = np.asarray(keypoints, dtype=np.float32)
            if arr.shape != (133, 2):
                raise ValueError(f"keypoints must have shape (133, 2), got {arr.shape}")
            full_kpts = arr
            if scores is None:
                full_conf = np.ones((133,), dtype=np.float32)
            else:
                conf = np.asarray(scores, dtype=np.float32)
                if conf.shape != (133,):
                    raise ValueError(f"scores must have shape (133,), got {conf.shape}")
                full_conf = conf

        indices = self._schema_indices()
        selected_kpts = full_kpts[indices].astype(np.float32, copy=False)
        selected_conf = full_conf[indices].astype(np.float32, copy=False)
        expected_k, expected_d = self.schema_dim
        if selected_kpts.shape != (expected_k, expected_d):
            raise RuntimeError(
                f"MMPose schema {self.schema_name!r} produced {selected_kpts.shape}, "
                f"expected {(expected_k, expected_d)}"
            )
        return selected_kpts, selected_conf

    def _schema_indices(self) -> list[int]:
        if getattr(self._schema, "wholebody_indices", None) == "all":
            return list(range(133))
        return [
            *[int(i) for i in self._schema.pose_indices],
            *[int(i) for i in self._schema.left_hand_indices],
            *[int(i) for i in self._schema.right_hand_indices],
            *[int(i) for i in self._schema.face_subset_indices],
        ]

    def _best_instance_arrays(self, pose_results: Any) -> tuple[np.ndarray | None, np.ndarray | None]:
        if not pose_results:
            return None, None

        candidates: list[tuple[np.ndarray, np.ndarray | None]] = []
        for item in pose_results:
            pred = getattr(item, "pred_instances", item)
            keypoints = getattr(pred, "keypoints", None)
            scores = getattr(pred, "keypoint_scores", None)
            if keypoints is None:
                continue
            keypoints_arr = _as_numpy(keypoints, dtype=np.float32)
            scores_arr = _as_numpy(scores, dtype=np.float32) if scores is not None else None
            if keypoints_arr.ndim == 3:
                for idx in range(keypoints_arr.shape[0]):
                    score = scores_arr[idx] if scores_arr is not None else None
                    candidates.append((keypoints_arr[idx], score))
            elif keypoints_arr.ndim == 2:
                candidates.append((keypoints_arr, scores_arr))

        if not candidates:
            return None, None

        def mean_score(candidate: tuple[np.ndarray, np.ndarray | None]) -> float:
            score = candidate[1]
            return float(np.nanmean(score)) if score is not None else 1.0

        return max(candidates, key=mean_score)

    def _detect_person_bboxes(self, detection_result: Any, *, threshold: float) -> np.ndarray:
        """Extract ``xyxy`` person boxes from common MMDetection result shapes."""
        pred = getattr(detection_result, "pred_instances", detection_result)
        bboxes = getattr(pred, "bboxes", None)
        scores = getattr(pred, "scores", None)
        labels = getattr(pred, "labels", None)
        if bboxes is None or scores is None:
            return np.zeros((0, 4), dtype=np.float32)

        bboxes_arr = _as_numpy(bboxes, dtype=np.float32)
        scores_arr = _as_numpy(scores, dtype=np.float32)
        labels_arr = _as_numpy(labels, dtype=np.int64) if labels is not None else np.zeros_like(scores_arr)
        keep = (scores_arr >= threshold) & (labels_arr == 0)
        return bboxes_arr[keep, :4]


def _as_numpy(value: Any, *, dtype: np.dtype[Any] | type[np.generic]) -> np.ndarray:
    """Convert NumPy-like, CPU tensor, or CUDA tensor values to a NumPy array."""
    if hasattr(value, "detach"):
        value = value.detach()
    if hasattr(value, "cpu"):
        value = value.cpu()
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)
