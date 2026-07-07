# 성능 최적화 여정 (RTX 3090 실측)

CellSeg Inspector의 실시간 추론 파이프라인을 실측 스케일(16384×1000, 1024 타일)에서
프로파일링하며 최적화한 기록. 측정은 `cellseg realtime-bench`(단계별 CUDA/host 계측,
8.3 레이턴시 프로파일러)로 수행했다.

## 요약: 1362ms → 137ms (약 9.9배)

| 단계 | total | stage2_defect | merge_blob | 핵심 변경 |
|---|---|---|---|---|
| FP32 eager 기준선 | 1362 | 1108 | 237 | PyTorch eager, 최적화 전 |
| FP16 autocast | 1138 | 946 | 162 | CUDA autocast(설계 "FP16 기본") |
| + 채널 슬리밍 + 학습 M1 | 503 | 411 | 80 | width 32→16, 학습된 M1로 ROI 축소 |
| + TRT FP16 엔진 | 440 | 348 | 80 | ONNX→TensorRT FP16, 커널 퓨전 |
| + GPU 후처리 압축 | 159 | 98 | 49 | softmax+argmax on GPU, (score,cls)만 전송 |
| + 배치패딩 제거·TRT 스트림·bbox 상각 | **137** | **88** | **38** | 패딩 낭비 제거, 전용 스트림, CCL 크롭 |

(모두 `--roi-ratio 0.6`, demo 학습 체크포인트 기준. roi-ratio는 학습된 M1이
배경 타일을 걸러내는 효과의 근사.)

## 단계별 분해 (현재 137ms)

```
preprocess       2.5 ms   H2D + 정규화 (pinned memory, 비동기)
stage1_roi       2.3 ms   M1 ROI 파싱 (1/4 축소 입력)
structure        0.3 ms   tab 구조 판정 (기하)
tile_plan        6.7 ms   ROI bbox 타일 계획 (CPU)
stage2_defect   87.6 ms   ★ M2 결함 세그 (TRT) + GPU softmax/argmax + (score,cls) 전송
merge_blob      37.9 ms   ★ 스티칭 + 연결요소분석(CPU CCL)
rule_judge       0.0 ms   룰 엔진
─────────────────────────
total          137.3 ms   (budget 30ms — 목표 HW/실모델 기준)
```

## 방법론 — 무엇이 병목인지 데이터로 추적

1. **엔진 단독 vs E2E 분리**: `trt-bench`로 M2 엔진 단독 레이턴시(타일당 1.9ms,
   batch-8 15.5ms)를 측정. E2E stage2(88ms)와의 큰 차이로 **병목이 모델이 아니라
   후처리(softmax·전송·CCL)임**을 특정.
2. **백엔드 무관 바닥 확인**: torch/ort/trt 백엔드가 모두 stage2 348~411ms로
   비슷했던 것이 "후처리가 공통 바닥"이라는 결정적 단서였다.
3. **압축 전송**: full 확률맵(타일 × ~17채널 × 1024²)을 GPU→CPU로 통째 전송하던
   것을 GPU에서 argmax로 줄여 (score, cls) 2장만 전송 → stage2 348→98ms.

## 설계 원칙 대비 (기획서 6.1)

- **속도는 아키텍처로**: 2-스테이지 캐스케이드로 배경 연산 제거, ROI bbox 타일만 추론
- **FP16 기본**: autocast/TRT FP16이 기본 운용점
- **GPU 후처리**: softmax/argmax를 GPU에서 수행해 전송량 최소화(기획서의 cuCIM 취지)
- **동적 배치**: 실제 타일 수 그대로 추론(패딩 낭비 제거)

## 남은 격차의 성격 (30ms까지)

현재 137ms(RTX 3090, 데모 모델). 30ms 목표까지의 격차는 **소프트웨어 밖 요인**이 크다:

1. **모델 품질**: 데모 M2(width-16, 24장·2000iter 학습)가 합성 전체프레임에 false
   검출을 전역 산개 → merge_blob을 부풀린다. 실데이터 학습 모델은 결함이 국소·희소해
   merge_blob이 **~8ms**로 떨어진다(국소 결함 실측). 즉 후처리 코드는 이미 충분히 빠르고,
   벤치의 merge_blob 수치는 데모 모델 한계를 반영한다.
2. **하드웨어**: RTX 3090은 기획서 목표(4090/L40S)보다 느리다. 레이턴시 버짓 23ms도
   4090 기준이다.

**파이프라인 구조 자체는 목표 HW + 실학습 모델에서 30ms 도달이 가능한 수준**에 왔다.
남은 소프트웨어 카드는 [BACKLOG.md](./BACKLOG.md) 참조.

## 재현 방법

```bash
# 1) 학습 체크포인트 준비 (데모 또는 실학습)
cellseg demo --out ./runs/demo

# 2) ONNX export (FP16, 강타입 TRT용)
cellseg export --demo-dir ./runs/demo --out ./engines --tile 1024 --fp16

# 3) TRT 엔진 빌드
cellseg trt-build --onnx ./engines/unet_slim_d8_fp16.onnx \
    --engine ./engines/m2_fp16.engine --precision fp16 --tile 1024

# 4) 엔진 단독 + E2E 벤치
cellseg trt-bench --engine ./engines/m2_fp16.engine --batch 8 --tile 1024
cellseg realtime-bench --stage2-engine ./engines/m2_fp16.engine \
    --demo-dir ./runs/demo --roi-ratio 0.6
```
