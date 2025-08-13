# count_gauge.py
import numpy as np
import cv2
from io import BytesIO
from PIL import Image, ImageDraw, ImageFont

_PIL_OK = True


class CountGauge:
    """
    세로 캡슐형 인원 게이지 (최종 단일 진입점: draw_step5).
    - 내부 고정: 한글 폰트 자동 탐색/적용, 그라디언트 스톱
    - 라벨은 화면 우측 상단에 1개(안전/보통/혼잡/위험)만 표기
    - 라벨 색은 마커 위치의 그라디언트 색과 1:1 일치
    """

    # 내부 고정 그라디언트 스톱 (bottom 기준)
    # green: [0, G], yellow: (G, Y], orange: (Y, O], red: (O, 1]
    _GRADIENT_STOPS = (0.25, 0.65, 0.90)  # 필요시 이 상수만 조정

    def __init__(
        self,
        max_count: int = 50,
        bar_width: int = 56,
        margin: int = 16,
        corner: int | None = None,
        font_scale: float = 0.5,  # 숫자(오른쪽)의 OpenCV 폰트 스케일
        rail_color=(48, 48, 48),
        outline_color=(70, 70, 70),
    ):
        self.max_count = int(max_count)
        self.bar_width = int(bar_width)
        self.margin = int(margin)
        self.corner = corner
        self.font_scale = float(font_scale)
        self.rail_color = tuple(rail_color)
        self.outline_color = tuple(outline_color)

        # OpenCV 기본 폰트(숫자 용)
        self.font = cv2.FONT_HERSHEY_SIMPLEX

        # 한글 라벨용 폰트 메모리(자동 부트스트랩)
        self._font_bytes = None
        self._bootstrap_font()

        # 내부 지오메트리 캐시
        self._geom = None  # (x1,y1,x2,y2,bw,bh,r,mask)

    # ---------- 폰트 ----------
    def _find_korean_font(self):
        import os

        candidates = [
            "/System/Library/Fonts/AppleSDGothicNeo.ttc",  # macOS
            "/Library/Fonts/AppleSDGothicNeo.ttc",
            "/usr/share/fonts/truetype/nanum/NanumGothic.ttf",  # Linux
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
            "C:\\Windows\\Fonts\\malgun.ttf",  # Windows
        ]
        for p in candidates:
            if os.path.exists(p):
                return p
        return None

    def _bootstrap_font(self):
        """시스템에서 한글 폰트를 찾아 메모리로 로드(라벨에 사용). 실패시 OpenCV 폴백."""
        if not _PIL_OK:
            return
        path = self._find_korean_font()
        if not path:
            return
        try:
            with open(path, "rb") as f:
                self._font_bytes = f.read()
        except Exception:
            self._font_bytes = None

    # ---------- 지오메트리/유틸 ----------
    def _compute_geometry(self, frame_shape):
        h, w = frame_shape[:2]
        bar_h = int(h * 0.82)
        x1 = max(0, w - self.margin - self.bar_width)
        y1 = max(0, (h - bar_h) // 2)
        x2 = min(w, x1 + self.bar_width)
        y2 = min(h, y1 + bar_h)

        bw, bh = (x2 - x1), (y2 - y1)
        if bw < 4 or bh < 4:
            return None

        r = self.bar_width // 2 if self.corner is None else int(self.corner)
        r = int(np.clip(r, 4, (bh - 2) // 2))

        # 캡슐 마스크 (직사각형 + 상/하 반원)
        mask = np.zeros((bh, bw), dtype=np.uint8)
        cx = bw // 2
        cv2.rectangle(mask, (0, r), (bw - 1, bh - r - 1), 255, -1)
        cv2.circle(mask, (cx, r), r, 255, -1)
        cv2.circle(mask, (cx, bh - r - 1), r, 255, -1)
        return (x1, y1, x2, y2, bw, bh, r, mask)

    def _ensure_geometry(self, frame):
        g = self._geom
        if g is None:
            g = self._compute_geometry(frame.shape)
            self._geom = g
        else:
            h, w = frame.shape[:2]
            x1, y1, x2, y2, *_ = g
            if x2 > w or y2 > h:
                g = self._compute_geometry(frame.shape)
                self._geom = g
        return g

    def _ensure_bgr3(self, frame):
        if frame.ndim == 2:
            return cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
        if frame.shape[2] == 4:
            return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)
        return frame

    # ---------- 게이지 틀/채우기 ----------
    def _draw_capsule_rail(self, frame):
        frame = self._ensure_bgr3(frame)
        g = self._ensure_geometry(frame)
        if g is None:
            return frame
        x1, y1, x2, y2, bw, bh, _, mask = g

        roi = frame[y1:y2, x1:x2]
        rail = np.full((bh, bw, 3), self.rail_color, dtype=np.uint8)

        alpha = (mask.astype(np.float32) / 255.0)[..., None]
        roi[:] = (
            rail.astype(np.float32) * alpha + roi.astype(np.float32) * (1.0 - alpha)
        ).astype(np.uint8)

        # 외곽선
        edges = cv2.Canny(mask, 50, 150)
        roi[edges > 0] = self.outline_color
        return frame

    def _build_gradient(self, bh, bw):
        G, Y, R = self._GRADIENT_STOPS
        green = np.array([0, 255, 0], np.float32)
        yellow = np.array([0, 255, 255], np.float32)
        orange = np.array([0, 165, 255], np.float32)
        red = np.array([0, 0, 255], np.float32)

        def lerp(c0, c1, t):
            return c0 + (c1 - c0) * float(t)

        rows = []
        # j: 0=top, bh-1=bottom
        for j in range(bh):
            pos = 1.0 - (j / max(1, bh - 1))  # bottom 기준 0..1
            if pos <= G:
                t = pos / G
                c = lerp(green, yellow, t)
            elif pos <= Y:
                t = (pos - G) / (Y - G)
                c = lerp(yellow, orange, t)
            elif pos <= R:
                t = (pos - Y) / (R - Y)
                c = lerp(orange, red, t)
            else:
                c = red
            rows.append(np.tile(c.astype(np.uint8), (bw, 1)))
        return np.stack(rows, axis=0)  # (bh, bw, 3)

    def _blend_capsule(self, frame, content_bgr):
        frame = self._ensure_bgr3(frame)
        g = self._ensure_geometry(frame)
        if g is None:
            return frame
        x1, y1, x2, y2, bw, bh, _, mask = g

        if content_bgr.shape[:2] != (bh, bw):
            content_bgr = cv2.resize(
                content_bgr, (bw, bh), interpolation=cv2.INTER_LINEAR
            )
        if content_bgr.ndim == 2:
            content_bgr = cv2.cvtColor(content_bgr, cv2.COLOR_GRAY2BGR)
        elif content_bgr.shape[2] > 3:
            content_bgr = content_bgr[:, :, :3]

        roi = frame[y1:y2, x1:x2]
        m = mask == 255
        roi[m] = content_bgr[m]
        edges = cv2.Canny(mask, 50, 150)
        roi[edges > 0] = (70, 70, 70)
        return frame

    # ---------- 값→좌표/그리기 ----------
    def _value_to_y(self, count: int):
        g = self._geom
        if g is None:
            return None
        x1, y1, x2, y2, _, bh, _, _ = g
        c = int(round(np.clip(count, 0, self.max_count)))
        frac = 1.0 - (c / float(self.max_count if self.max_count > 0 else 1))
        return y1 + int(frac * (bh - 1)), c

    def _draw_value_text(self, frame, count: int):
        y_value, c = self._value_to_y(count)
        if y_value is None:
            return frame
        x1, y1, x2, y2, *_ = self._geom

        text = f"{c}"
        (tw, th), _ = cv2.getTextSize(text, self.font, self.font_scale, 2)
        pad = 4
        tx = x2 + 10
        if tx + tw + pad > frame.shape[1]:
            tx = max(2, x1 - tw - 6)
        ty = max(y1 + th + 2, min(y2 - 2, y_value + th // 2))

        # 얇은 외곽선 + 흰색 본문
        cv2.putText(
            frame, text, (tx, ty), self.font, self.font_scale, (0, 0, 0), 2, cv2.LINE_AA
        )
        cv2.putText(
            frame,
            text,
            (tx, ty),
            self.font,
            self.font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return frame

    def _draw_marker(self, frame, y_pos: int):
        x1, y1, x2, y2, *_ = self._geom
        y = int(np.clip(y_pos, y1, y2 - 1))
        pad = 4
        cv2.line(frame, (x1 + pad, y), (x2 - pad, y), (0, 0, 0), 3, cv2.LINE_AA)
        cv2.line(frame, (x1 + pad, y), (x2 - pad, y), (255, 255, 255), 2, cv2.LINE_AA)
        return frame

    # ---------- 상태 라벨 ----------
    def _status_label(self, count: int) -> str:
        c = int(np.clip(round(count), 0, self.max_count))
        if c <= 12:
            return "안전"
        if c <= 25:
            return "보통"
        if c <= 37:
            return "혼잡"
        return "위험"

    def _put_korean_text(self, frame, text, color_bgr, font_size=18, margin=12):
        """우측 상단에 한국어 라벨 출력 (Pillow 우선, 실패 시 OpenCV 폴백)."""
        H, W = frame.shape[:2]
        x_right = W - margin
        y_top = margin

        # Pillow 경로
        if _PIL_OK and self._font_bytes:
            try:
                font = ImageFont.truetype(BytesIO(self._font_bytes), font_size)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil = Image.fromarray(rgb)
                draw = ImageDraw.Draw(pil)
                bbox = draw.textbbox((0, 0), text, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
                x = max(2, x_right - tw)
                y = max(2, y_top)
                draw.text((x + 1, y + 1), text, font=font, fill=(0, 0, 0))
                col_rgb = (int(color_bgr[2]), int(color_bgr[1]), int(color_bgr[0]))
                draw.text((x, y), text, font=font, fill=col_rgb)
                frame[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
                return frame
            except Exception:
                pass  # 폴백

        # OpenCV 폴백(한글 미표기 가능)
        (tw, th), _ = cv2.getTextSize(text, self.font, self.font_scale, 2)
        x = max(2, x_right - tw)
        y = max(2 + th, y_top + th)
        cv2.putText(
            frame, text, (x, y), self.font, self.font_scale, (0, 0, 0), 2, cv2.LINE_AA
        )
        cv2.putText(
            frame, text, (x, y), self.font, self.font_scale, color_bgr, 1, cv2.LINE_AA
        )
        return frame

    # ---------- 외부 진입점 ----------
    def draw_gauge(self, frame, count: int):
        """
        내부 그라데이션 + 마커 + 수치 + 상태 라벨(우측 상단, 한글).
        외부에서는 이 함수만 호출하세요.
        """
        frame = self._ensure_bgr3(frame)
        g = self._ensure_geometry(frame)
        if g is None:
            return frame
        x1, y1, x2, y2, bw, bh, _, _ = g

        # 1) 틀 + 그라데이션 채우기
        self._draw_capsule_rail(frame)
        grad = self._build_gradient(bh, bw)
        self._blend_capsule(frame, grad)

        # 2) 마커 + 수치
        y_target, _ = self._value_to_y(count)
        self._draw_marker(frame, y_target)
        self._draw_value_text(frame, count)

        # 3) 라벨(색은 마커 위치의 그라데이션에서 샘플)
        y_local = int(np.clip(y_target - y1, 0, bh - 1))
        col_bgr = tuple(int(v) for v in grad[y_local, bw // 2, :])
        label_text = self._status_label(count)

        # 게이지 높이에 비례해 한글 라벨 폰트 크기 조절
        return self._put_korean_text(
            frame, label_text, col_bgr, font_size=16, margin=12
        )
