"""MediaPipe Holistic keypoint extractor.

The implementation keeps MediaPipe and OpenCV imports lazy so unit tests
can exercise schema selection without loading heavy native dependencies.

Validates: Requirements 3.1, 3.2, 3.3.
Design: Component 3 - MediaPipeHolisticExtractor.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from omegaconf import DictConfig, OmegaConf

from vsl.common.paths import PROJECT_ROOT, assert_under_root
from vsl.extractors.base import KeypointExtractor, KeypointSequence

__all__ = ["MediaPipeHolisticExtractor"]


_DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "extractors" / "mediapipe.yaml"


class MediaPipeHolisticExtractor(KeypointExtractor):
    """Extract MediaPipe Holistic keypoint sequences from videos."""

    def __init__(
        self,
        *,
        schema_name: str | None = None,
        config_path: str | Path = _DEFAULT_CONFIG,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        self.config_path = assert_under_root(config_path)
        self.config = OmegaConf.load(self.config_path)
        OmegaConf.resolve(self.config)
        selected_schema = schema_name or str(self.config.default_schema)
        if selected_schema not in self.config.schemas:
            raise ValueError(
                f"Unknown MediaPipe schema {selected_schema!r}; "
                f"available schemas: {sorted(self.config.schemas.keys())!r}"
            )
        self._schema_name = selected_schema
        self._schema = self.config.schemas[selected_schema]
        self.model_complexity = int(model_complexity)
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)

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
            import mediapipe as mp  # type: ignore

            return str(getattr(mp, "__version__", "unknown"))
        except ImportError:
            return "mediapipe-not-imported"

    def extract(self, video_path: Path) -> KeypointSequence:
        """Run MediaPipe Holistic over ``video_path``."""
        video_path = assert_under_root(video_path)
        if not video_path.is_file():
            raise FileNotFoundError(f"video_path does not exist: {video_path}")

        try:
            import cv2  # type: ignore
            import mediapipe as mp  # type: ignore
        except ImportError as exc:
            raise RuntimeError(
                "MediaPipeHolisticExtractor requires cv2 and mediapipe. "
                "Install project dependencies through scripts/install.py."
            ) from exc

        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video: {video_path}")

        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if not np.isfinite(fps) or fps <= 0:
            fps = 30.0

        keypoints: list[np.ndarray] = []
        confidence: list[np.ndarray] = []
        timestamps: list[float] = []

        holistic_cls = mp.solutions.holistic.Holistic
        with holistic_cls(
            static_image_mode=False,
            model_complexity=self.model_complexity,
            smooth_landmarks=True,
            enable_segmentation=False,
            refine_face_landmarks=True,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        ) as holistic:
            frame_idx = 0
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                result = holistic.process(frame_rgb)
                frame_kpts, frame_conf = self.frame_from_result(result)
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
            extractor_name="mediapipe_holistic",
            extractor_version=self.version,
            schema_name=self.schema_name,
        )

    def frame_from_result(self, result: Any) -> tuple[np.ndarray, np.ndarray]:
        """Convert one MediaPipe result object into ``(K, D)`` arrays."""
        parts: list[np.ndarray] = []
        confidences: list[np.ndarray] = []

        pose_indices = self._indices(self._schema.pose_indices, int(self.config.source.pose_keypoints))
        left_indices = self._indices(
            self._schema.left_hand_indices, int(self.config.source.left_hand_keypoints)
        )
        right_indices = self._indices(
            self._schema.right_hand_indices, int(self.config.source.right_hand_keypoints)
        )
        face_indices = self._indices(
            self._schema.face_subset_indices, int(self.config.source.face_keypoints)
        )

        for landmarks, indices, total, use_visibility in (
            (getattr(result, "pose_landmarks", None), pose_indices, 33, True),
            (getattr(result, "left_hand_landmarks", None), left_indices, 21, False),
            (getattr(result, "right_hand_landmarks", None), right_indices, 21, False),
            (getattr(result, "face_landmarks", None), face_indices, 468, False),
        ):
            arr, conf = self._landmark_subset(
                landmarks,
                indices=indices,
                total_keypoints=total,
                use_visibility=use_visibility,
            )
            parts.append(arr)
            confidences.append(conf)

        keypoints = np.concatenate(parts, axis=0).astype(np.float32, copy=False)
        confidence = np.concatenate(confidences, axis=0).astype(np.float32, copy=False)
        expected_k, expected_d = self.schema_dim
        if keypoints.shape != (expected_k, expected_d):
            raise RuntimeError(
                f"MediaPipe schema {self.schema_name!r} produced {keypoints.shape}, "
                f"expected {(expected_k, expected_d)}"
            )
        return keypoints, confidence

    def _indices(self, configured: Any, total: int) -> list[int]:
        if configured == "all":
            return list(range(total))
        return [int(i) for i in configured]

    def _landmark_subset(
        self,
        landmarks: Any,
        *,
        indices: Iterable[int],
        total_keypoints: int,
        use_visibility: bool,
    ) -> tuple[np.ndarray, np.ndarray]:
        full = np.full((total_keypoints, 3), np.nan, dtype=np.float32)
        conf = np.zeros((total_keypoints,), dtype=np.float32)
        landmark_items = getattr(landmarks, "landmark", None) if landmarks is not None else None

        if landmark_items is not None:
            for idx, landmark in enumerate(landmark_items[:total_keypoints]):
                full[idx, 0] = float(getattr(landmark, "x", np.nan))
                full[idx, 1] = float(getattr(landmark, "y", np.nan))
                full[idx, 2] = float(getattr(landmark, "z", np.nan))
                if use_visibility:
                    conf[idx] = float(getattr(landmark, "visibility", 0.0))
                else:
                    conf[idx] = float(getattr(landmark, "presence", 1.0))

        selected = self._indices(list(indices), total_keypoints)
        return full[selected], conf[selected]
