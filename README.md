# CCTV Crowd Density & ROI Person Detection (Realtime HLS)
요약: 유튜브 HLS 실시간 스트림을 FFmpeg 파이프 + 타임스탬프 페이싱으로 안정 재생하고, 표시(30FPS)와 감지(1Hz)를 스레드 분리. 화면 ROI만 YOLO로 감지하여 지연과 연산량을 대폭 감소. 결과는 CSV 로깅과 그라데이션 게이지 UI로 시각화.

![무제 (2)](https://github.com/user-attachments/assets/e6820ea3-0199-4c88-93db-f100858dee3b)

## 🔥 하이라이트
- 끊김 개선: FFmpeg+HLS 페이싱으로 스톨 빈도·지속 크게 감소, 29.99 FPS 근접 유지.
- 실시간 감지 분리: Latest-frame 단일 버퍼 + Producer/Consumer 스레드로 표시는 부드럽고 감지는 1Hz로 안정.
- ROI 최적화: ROI만 감지(전체의 ~42%) → 평균 추론 시간 ~0.042s (vs 전체 감지 ~0.052s).

## 🧱 아키텍처
<img width="488" height="570" alt="스크린샷 2025-08-13 오후 2 21 38" src="https://github.com/user-attachments/assets/5aee5bc6-da52-4631-ba1b-5c25aaadf75f" />

- Input(yt-dlp) → FFmpeg 파이프(HLS/MP4, reconnect, 페이싱) → Latest-frame Buffer(1)
- 표시 스레드(30FPS) ⇄ 감지 스레드(1Hz, ROI YOLO)
- Overlay(ROI/박스) + CountGauge(안전/보통/혼잡/위험) → CSV Logger

## ✨ 기능
- 유튜브 HLS 실시간 스트림 안정 재생(페이싱/재연결/헤더)
- 스레드 분리: 표시와 감지 분리, 단일 최신 프레임 버퍼로 지연 누적 방지
- ROI-Only 인퍼런스: 불필요 연산 최소화, 원본 좌표 보정
- 1Hz 로깅: timestamp,count CSV 자동 저장
- 게이지 UI: 캡슐형 그라데이션 + 상태 라벨(한국어)
- 설정된 게이지 설정이 넘어가면 경고 표시

## 📦 설치
```shell
# terminal 
python run.py "Youtube URL" (default: 오사카 도톤보리 Live Cam)
ROI (default: 0 0 1 1): "0.35 0.4 0.8 0.8" (ROI 영역 설정)
```
- q 키 종료
- 로그: logs/detections_YYYYMMDD_HHMMSS.csv
- 게이지: 화면 우측, “안전/보통/혼잡/위험” 단일 라벨로 상태 표시
<img width="901" height="147" alt="스크린샷 2025-08-13 오후 9 28 10" src="https://github.com/user-attachments/assets/a5ca6be1-c56e-40d4-abdf-b2b25c073289" />

## ⚙️ 주요 파라미터
- VideoStreamer
  - prefer_hls=True / HLS 실패 시 MP4 폴백
  - target_size=(854,480), target_fps=30, pace_output=True
- ROIPersonDetector
  - roi_pct=(0.35,0.4,0.8,0.8) # (x1,y1,x2,y2) 비율
  - conf_thresh=0.15, imgsz=640(권장)
  - 1초마다 감지 & CSV 기록
- CountGauge
  - max_count=50, bar_width, margin
- 내부 고정: 한국어 폰트 적용, 그라데이션 스톱(초→노→주→빨)

## 📊 성능/품질 지표
재생 안정화 (최종 FPS: 29.99)

<img width="653" height="94" alt="스크린샷 2025-08-13 오후 10 12 49" src="https://github.com/user-attachments/assets/6c751eba-8f25-4692-b8f1-3369a5e640e7" />

- 스톨 빈도: 10.8/min → 6.52/min → 1.65/min
  - 페이싱 도입 시 39.4% 감소, 최종 구성에서 **84.7% 감소**(베이스라인 대비)
- 스톨 지속: 1.62s → 0.34s → 0.064s
  - 베이스라인 대비 96% 감소, 페이싱 대비로도 **81.2% 감소**

## 📄 스크린샷
<img width="654" alt="스크린샷 2025-08-13 오후 9 18 08" src="https://github.com/user-attachments/assets/ad887c48-c223-40c2-88c1-cb9f24fd320b" />
<img width="654" alt="shot_20250813_113124_count22" src="https://github.com/user-attachments/assets/f2f86a86-bc25-4999-aa01-4a022ced62e9" />
<img width="654" alt="per_minute_band" src="https://github.com/user-attachments/assets/ff64d91f-b2f8-4fdc-b403-38bef1983dc0" />
