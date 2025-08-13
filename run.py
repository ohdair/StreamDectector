#!/usr/bin/env python3
import os
import sys
import time
import threading
from typing import Tuple


DEFAULT_STREAM_URL: str = "https://youtu.be/Nbs_WkWTD7M"
MODEL_DIR: str = os.path.join(os.path.dirname(__file__), "models")
MODEL_PATH: str = os.path.join(MODEL_DIR, "yolov8s.pt")


def ask_roi_pct() -> Tuple[float, float, float, float]:
    print("Enter ROI as four ratios x1 y1 x2 y2 in 0..1 (press Enter for full frame)")
    raw = input("ROI (default: 0 0 1 1): ").strip()
    if not raw:
        return 0.0, 0.0, 1.0, 1.0
    try:
        x1s, y1s, x2s, y2s = raw.split()
        x1, y1, x2, y2 = float(x1s), float(y1s), float(x2s), float(y2s)
    except Exception:
        print("[setup] Invalid ROI. Using full frame.")
        return 0.0, 0.0, 1.0, 1.0
    x1 = max(0.0, min(1.0, x1))
    y1 = max(0.0, min(1.0, y1))
    x2 = max(0.0, min(1.0, x2))
    y2 = max(0.0, min(1.0, y2))
    if x2 <= x1 or y2 <= y1:
        print("[setup] ROI bounds invalid. Using full frame.")
        return 0.0, 0.0, 1.0, 1.0
    return x1, y1, x2, y2


class CSVLogger:
    def __init__(self, path: str):
        import csv

        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_header = not os.path.exists(path)
        self._f = open(path, "a", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        if write_header:
            self._w.writerow(["timestamp", "count"])  # day5 format
            self._f.flush()
        self._lock = threading.Lock()

    def log(self, timestamp_iso: str, count: int) -> None:
        with self._lock:
            self._w.writerow([timestamp_iso, count])
            self._f.flush()

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


def main() -> None:
    # 0) ensure deps & model
    from setup_env import ensure_packages, ensure_model, MODEL_URL, find_ffmpeg_path

    ensure_packages()
    model_path = ensure_model(MODEL_PATH, MODEL_URL)

    # 1) import after installation
    import cv2  # type: ignore

    from video_streamer import VideoStreamer  # type: ignore
    from person_detector import ROIPersonDetector  # type: ignore
    from count_gauge import CountGauge  # type: ignore

    # 2) args
    stream_url = (
        sys.argv[1] if len(sys.argv) > 1 and sys.argv[1].strip() else DEFAULT_STREAM_URL
    )
    print(f"[run] Stream URL: {stream_url}")
    roi_pct = ask_roi_pct()
    print(f"[run] ROI: {roi_pct}")

    # 3) init components
    _ = find_ffmpeg_path()  # resolve ffmpeg
    stream = VideoStreamer(
        stream_url,
        target_size=(854, 480),
        target_fps=30,
        prefer_hls=True,
        pace_output=True,
    )
    detector = ROIPersonDetector(
        model_path=model_path, roi_pct=roi_pct, conf_thresh=0.15
    )
    gauge = CountGauge(max_count=30, bar_width=14, margin=16)

    # 4) threading state
    from datetime import datetime
    import csv  # noqa: F401 (ensure present for logger type hints)

    frame_lock = threading.Lock()
    det_lock = threading.Lock()
    stop_evt = threading.Event()
    frame_container = {"frame": None}
    det_container = {"dets": []}
    log_path = os.path.join(
        "logs", f"detections_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
    )
    logger = CSVLogger(log_path)

    def producer_handler(frame):
        with frame_lock:
            frame_container["frame"] = frame

    DETECT_INTERVAL = 1.0

    def consumer():
        last_det_t = 0.0
        while not stop_evt.is_set():
            now = time.monotonic()
            remain = DETECT_INTERVAL - (now - last_det_t)
            if remain > 0:
                time.sleep(min(remain, 0.01))
                continue
            with frame_lock:
                src = frame_container["frame"]
            if src is None:
                time.sleep(0.01)
                continue
            try:
                dets = detector.detect(src)
            except Exception as e:  # pragma: no cover
                print(f"[detect] error: {e}")
                dets = []
            with det_lock:
                det_container["dets"] = dets
            try:
                ts = datetime.now().isoformat(timespec="seconds")
                logger.log(ts, len(dets))
            except Exception:
                pass
            last_det_t = time.monotonic()

    t_stream = threading.Thread(
        target=lambda: stream.run(producer_handler), daemon=True
    )
    t_stream.start()
    t_consumer = threading.Thread(target=consumer, daemon=True)
    t_consumer.start()

    window_name = "ROI Detection"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
    try:
        while not stop_evt.is_set():
            with frame_lock:
                frame = frame_container["frame"]
            if frame is None:
                time.sleep(0.005)
                continue
            with det_lock:
                dets = list(det_container["dets"])  # shallow copy
            count = len(dets)
            vis = detector.annotate(frame.copy(), dets)
            vis = gauge.draw_gauge(vis, count=count)
            if count > gauge.max_count:
                h, w = vis.shape[:2]
                color = (0, 0, 255)
                thickness = 6
                import cv2 as _cv

                _cv.rectangle(vis, (0, 0), (w - 1, h - 1), color, thickness)
            cv2.imshow(window_name, vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                stop_evt.set()
                break
    finally:
        stop_evt.set()
        try:
            t_stream.join(timeout=1.0)
            t_consumer.join(timeout=1.0)
        except Exception:
            pass
        try:
            stream.release()
        except Exception:
            pass
        try:
            logger.close()
        except Exception:
            pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
