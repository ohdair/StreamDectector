# src/video_streamer.py
import time
import subprocess
import shutil
import numpy as np
from yt_dlp import YoutubeDL


def _find_ffmpeg():
    """ffmpeg 바이너리 경로 탐색 (시스템 or imageio-ffmpeg)."""
    path = shutil.which("ffmpeg")
    if path:
        return path
    try:
        from imageio_ffmpeg import get_ffmpeg_exe

        return get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


class VideoStreamer:
    """
    - YouTube URL → yt-dlp로 HLS(영상 포함) 선택
    - FFmpeg 파이프(rawvideo bgr24)로 디코드
    - run(frame_handler)에서 고정 FPS로 페이싱하여 프레임 전달
    """

    def __init__(
        self,
        src: str,
        target_size=(854, 480),
        target_fps: int = 30,
        prefer_hls: bool = True,
        pace_output: bool = True,
    ):
        self.src = src
        self.w, self.h = target_size
        self.target_fps = int(target_fps)
        self.pace_output = pace_output
        self.ffmpeg_bin = _find_ffmpeg()

        self.stream_url, self.http_headers = self._extract_url_and_headers(
            src, prefer_hls
        )

        self.proc = self._spawn_ffmpeg(
            self.stream_url, self.http_headers, self.w, self.h, self.target_fps
        )
        self.frame_size = self.w * self.h * 3  # bgr24

    # ---------------- URL & 헤더 추출 ----------------
    def _extract_url_and_headers(self, url: str, prefer_hls: bool):
        """
        - HLS(m3u8*) 중 '영상 트랙(vcodec != none)'만 후보
        - 해상도 높은 순으로 선택(>=480 우선), 없으면 MP4 폴백
        """
        ydl_opts = {
            "format": "bestvideo*+bestaudio/best",
            "quiet": True,
            "skip_download": True,
        }
        with YoutubeDL(ydl_opts) as ydl:
            info = ydl.extract_info(url, download=False)

        headers = info.get("http_headers") or {}
        fmts = info.get("formats", []) or []

        def is_hls_video(f):
            proto = f.get("protocol") or ""
            ext = f.get("ext") or ""
            vcodec = f.get("vcodec") or ""
            return (
                (proto.startswith("m3u8") or ext == "m3u8")
                and vcodec != "none"
                and f.get("url")
            )

        if prefer_hls:
            hls = [f for f in fmts if is_hls_video(f)]
            for f in hls:
                f["_h"] = int(f.get("height") or 0)
            hls.sort(key=lambda x: x["_h"], reverse=True)
            for f in hls:
                if f["_h"] >= 480:
                    return f["url"], headers
            if hls:
                return hls[0]["url"], headers

        # MP4 폴백
        mp4 = next(
            (
                f
                for f in fmts
                if f.get("ext") == "mp4"
                and str(f.get("protocol", "")).startswith("https")
                and f.get("url")
            ),
            None,
        )
        if mp4:
            return mp4["url"], headers

        # 최후의 수단
        return info.get("url"), headers

    # ---------------- FFmpeg 파이프 ----------------
    def _spawn_ffmpeg(self, url: str, headers: dict, width: int, height: int, fps: int):
        ua = headers.get("User-Agent", "Mozilla/5.0")
        hdrs = {
            **headers,
            "Referer": "https://www.youtube.com",
            "Origin": "https://www.youtube.com",
        }
        headers_str = "".join(f"{k}: {v}\r\n" for k, v in hdrs.items())

        cmd = [
            self.ffmpeg_bin,
            "-hide_banner",
            "-loglevel",
            "error",
            "-user_agent",
            ua,
            "-headers",
            headers_str,
            # HLS 초기 세그먼트 호환성
            "-allowed_extensions",
            "ALL",
            "-protocol_whitelist",
            "file,http,https,tcp,tls,crypto",
            "-seekable",
            "0",
            "-i",
            url,
            "-an",
            # 가변 프레임 → 고정 FPS & 크기
            "-vf",
            f"fps={fps},scale={width}:{height}",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=10**7,
        )

    # ---------------- 프레임 읽기 ----------------
    def _read_exact(self, n: int):
        s = self.proc.stdout
        buf = bytearray()
        while len(buf) < n:
            chunk = s.read(n - len(buf))
            if not chunk:
                return None
            buf.extend(chunk)
        return bytes(buf)

    def next_frame(self):
        if self.proc is None or self.proc.poll() is not None:
            return None
        raw = self._read_exact(self.frame_size)
        if raw is None:
            return None
        return np.frombuffer(raw, dtype=np.uint8).reshape(self.h, self.w, 3)

    # ---------------- 런루프(페이싱) ----------------
    def run(self, frame_handler):
        try:
            interval = 1.0 / max(1, self.target_fps)
            next_t = None
            while True:
                frame = self.next_frame()
                if frame is None:
                    time.sleep(0.002)
                    continue

                if self.pace_output:
                    now = time.perf_counter()
                    if next_t is None:
                        next_t = now
                    if now < next_t:
                        time.sleep(next_t - now)
                    next_t += interval

                frame_handler(frame)
        finally:
            self.release()

    def release(self):
        if getattr(self, "proc", None):
            try:
                self.proc.terminate()
            except Exception:
                pass
            self.proc = None
