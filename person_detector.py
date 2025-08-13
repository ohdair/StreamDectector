# person_detector.py
import cv2
import numpy as np
from typing import List, Tuple, Optional
from ultralytics import YOLO


class ROIPersonDetector:
    """
    ROI(비율)로 지정된 영역만 크롭하여 '사람'을 검출하고,
    원본 프레임 좌표계로 바운딩박스를 돌려주는 경량 클래스.
    - ROI는 (x1%, y1%, x2%, y2%) 형식으로 0~1 사이 비율
    - 프레임 해상도가 바뀌면 ROI 픽셀 좌표를 자동 재계산
    - 그리기(annotate): ROI는 '흰색', 박스는 '회색 & 얇게'
    """

    # 색/스타일 (BGR)
    ROI_COLOR = (255, 255, 255)  # 흰색
    ROI_THICKNESS = 2
    BOX_COLOR = (170, 170, 170)  # 회색
    BOX_THICKNESS = 1
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SCALE = 0.45
    FONT_THICKNESS = 1

    def __init__(
        self,
        model_path: str,
        roi_pct: Tuple[float, float, float, float],
        conf_thresh: float = 0.25,
        imgsz: Optional[int] = None,  # 필요 시 YOLO 입력 사이즈 지정(예: 640)
    ):
        self.model = YOLO(model_path)
        self.conf_thresh = float(conf_thresh)
        self.imgsz = imgsz

        # ROI 비율 검증/저장
        x1p, y1p, x2p, y2p = roi_pct
        self.roi_pct = (
            float(np.clip(x1p, 0.0, 1.0)),
            float(np.clip(y1p, 0.0, 1.0)),
            float(np.clip(x2p, 0.0, 1.0)),
            float(np.clip(y2p, 0.0, 1.0)),
        )

        # 내부 상태
        self.pixel_roi: Optional[Tuple[int, int, int, int]] = None
        self._last_shape: Optional[Tuple[int, int]] = None  # (H, W)

    # --- ROI 유틸 ---
    def set_roi_pct(self, roi_pct: Tuple[float, float, float, float]) -> None:
        """실행 중 ROI 비율 변경."""
        x1p, y1p, x2p, y2p = roi_pct
        self.roi_pct = (
            float(np.clip(x1p, 0.0, 1.0)),
            float(np.clip(y1p, 0.0, 1.0)),
            float(np.clip(x2p, 0.0, 1.0)),
            float(np.clip(y2p, 0.0, 1.0)),
        )
        self.pixel_roi = None  # 다음 프레임에서 다시 계산

    def _compute_pixel_roi(self, frame: np.ndarray) -> None:
        """비율 ROI → 현재 프레임 크기에 맞춘 픽셀 좌표."""
        h, w = frame.shape[:2]
        x1p, y1p, x2p, y2p = self.roi_pct

        x1 = int(round(x1p * w))
        y1 = int(round(y1p * h))
        x2 = int(round(x2p * w))
        y2 = int(round(y2p * h))

        # 경계/최소 폭·높이 보정
        x1 = int(np.clip(x1, 0, max(0, w - 2)))
        y1 = int(np.clip(y1, 0, max(0, h - 2)))
        x2 = int(np.clip(x2, x1 + 1, w - 1))
        y2 = int(np.clip(y2, y1 + 1, h - 1))

        self.pixel_roi = (x1, y1, x2, y2)
        self._last_shape = (h, w)

    def _ensure_pixel_roi(self, frame: np.ndarray) -> bool:
        """픽셀 ROI가 유효한지 확인하고 필요시 재계산. 유효하면 True."""
        if self.pixel_roi is None or self._last_shape != frame.shape[:2]:
            self._compute_pixel_roi(frame)
        x1, y1, x2, y2 = self.pixel_roi
        return (x2 - x1) > 1 and (y2 - y1) > 1

    # --- 추론 ---
    def detect(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float]]:
        if not self._ensure_pixel_roi(frame):
            return []

        x1, y1, x2, y2 = self.pixel_roi
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return []

        # ← 여기만 수정: imgsz가 None이면 전달하지 않음
        infer_kwargs = dict(classes=[0], conf=self.conf_thresh, verbose=False)
        if self.imgsz is not None:
            infer_kwargs["imgsz"] = self.imgsz

        results = self.model(crop, **infer_kwargs)

        detections: List[Tuple[int, int, int, int, float]] = []
        for res in results:
            if res.boxes is None:
                continue
            for box in res.boxes:
                bx1, by1, bx2, by2 = map(int, box.xyxy[0].cpu().numpy())
                conf = float(box.conf[0].cpu().numpy())
                detections.append((bx1 + x1, by1 + y1, bx2 + x1, by2 + y1, conf))
        return detections

    # --- 그리기 ---
    def annotate(
        self,
        frame: np.ndarray,
        detections: List[Tuple[int, int, int, int, float]],
    ) -> np.ndarray:
        """
        원본 프레임 위에
          - ROI (흰색 라운드 없음, 사각형)  / thickness=2
          - 박스 (회색, 얇게) + conf 텍스트(회색)
        를 그려서 반환.
        """
        vis = frame  # 이미 상위에서 copy() 해줬다면 추가 복사 불필요
        if self.pixel_roi:
            x1, y1, x2, y2 = self.pixel_roi
            cv2.rectangle(vis, (x1, y1), (x2, y2), self.ROI_COLOR, self.ROI_THICKNESS)

        for bx1, by1, bx2, by2, conf in detections:
            cv2.rectangle(
                vis, (bx1, by1), (bx2, by2), self.BOX_COLOR, self.BOX_THICKNESS
            )
            cv2.putText(
                vis,
                f"{conf:.2f}",
                (bx1, max(0, by1 - 4)),
                self.FONT,
                self.FONT_SCALE,
                self.BOX_COLOR,
                self.FONT_THICKNESS,
                cv2.LINE_AA,
            )
        return vis
