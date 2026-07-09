# 보류(Pending) 백로그

성능 최적화와 모델 개발 관련 미착수/보류 항목. 우선순위는 실데이터 파일럿 이후
재평가한다. (현재 우선순위: **UI 기반 E2E 워크플로** — [WORKFLOW.md](./WORKFLOW.md))

## S/W 성능 최적화 (30ms KPI까지)

| 항목 | 기대 효과 | 근거/비고 | 상태 |
|---|---|---|---|
| **stage2 정밀 계측** | 진단 | stage2 88ms 중 엔진 추론은 ~20ms(trt-bench 1.9ms/tile). 나머지 ~68ms의 정체(softmax/argmax/D2H 전송/호출 오버헤드)를 세부 계측해 타깃 확정 | 보류 |
| **INT8 양자화** | stage2 −30~40% | 강타입 TRT 11은 QDQ 삽입 ONNX 필요(또는 TRT 10 설치 + `export/quantize.py` 경로). recall 하락 ≤0.2%p 게이트는 구현됨 | 보류 |
| **GPU 연결요소분석(CCL)** | merge_blob −대폭 | CuPy/cuCIM `label`로 CPU CCL 대체. `pip install cupy-cuda13x` 필요. 단, 실학습 모델이면 merge_blob이 이미 ~8ms라 우선순위 낮음 | 보류 |
| **tile_plan 벡터화** | −5ms | ROI bbox 타일 계획 CPU 로직 최적화 | 보류 |
| **3-스레드 러너 중첩** | 처리량 | 수신/추론/출력 중첩으로 지속 처리량(KPI-02 ≥33장/s). 러너는 구현됨(`inference/runner.py`), 실측 미수행 | 보류 |
| **CUDA Graph** | 커널 런치 제거 | 고정 배치 프로파일 + CUDA Graph로 런치 오버헤드 제거(기획서 INF-04) | 보류 |
| **듀얼 GPU 파이프라인** | 처리량 2배 | 짝/홀 이미지 분배(기획서 6.1 대응 카드) | 보류 |
| **C++ 런타임 포팅** | GIL 제거 | Phase 3 옵션(기획서 3.2) | 보류 |

## 툴체인 메모

- 목표 환경은 **CUDA 12.x + TensorRT 10.x**(기획서 §3.3, §11). 검증 장비는 CUDA 13 +
  TRT 11.1로 더 신형이며, TRT 11은 강타입 API(BuilderFlag.FP16/INT8 제거)로 전환됨.
  코드는 TRT 8/10/11 모두 호환(`inference/trt.py`, `trt-doctor` 진단 명령).
- 진짜 FP16/INT8 엔진: TRT 11은 FP16 ONNX(`export --fp16`) 또는 QDQ ONNX 필요.
  TRT 10 설치 시 기존 약타입 경로(BuilderFlag)가 그대로 동작.

## 모델 개발 대안 (검출력)

| 항목 | 목적 | 비고 | 상태 |
|---|---|---|---|
| **실데이터 학습 파일럿** | 검출력 확보 | 기획서 P1 DoD: 라벨 500장 → 오프라인 recall 리포트. **최우선 가치** | 대기(데이터 필요) |
| M3 anomaly 실학습·캘리브레이션 | 미지 결함 안전망 | 구조는 구현됨(`models/anomaly.py`), 실데이터 캘리브레이션 미수행 | 보류 |
| 파인튜닝/드리프트 대응 | 신규 lot 적응 | Trainer `init_from`/finetune 구현됨, 운영 루프 미검증 | 보류 |
| 지식 증류/foundation 특징 | backbone 개선 | 기획서 MDL-10 연구 슬롯 | 보류 |
| Copy-paste·파라메트릭 합성 튜닝 | 희귀 클래스 증폭 | 구현됨(`data/synthesis.py`), 실데이터 도메인 갭 검증 필요 | 보류 |
| **M1 경계 무시밴드(boundary-ignore)** | ROI 라벨 경계 잡음 완화 | `LossCombiner`에 `ignore_index` 지원(CE/Tversky/Boundary 모두 마스킹). M1 학습 `roi_boundary_ignore`(px)로 경계 ±N을 255로 표시해 손실에서 제외 | ✅ 구현 |
| **M1 학습 전략 개선 (가로 위치-구조 ROI)** | M1 ROI 분할 품질 | 현재 랜덤 정사각 크롭+1/4 다운스케일이 노칭 같은 가로 10:1·위치구조 ROI에 부적합(대부분 electrode만 크롭됨 → insulation/tab 미학습). 개선안: (a) 전체 다운스케일 이미지/가로 타일 학습, (b) ROI-인지 크롭(insulation/tab 포함 보장), (c) downscale 2 + iters/width↑, (d) 경계무시밴드 병행. 규칙적 공정은 라벨ROI로 대체 가능하나 **무라벨 자동화엔 필수** | 보류(사용자 요청) |

## 미구현 UI/연동 (별도 트랙)

| 항목 | 비고 | 상태 |
|---|---|---|
| SAM2 보조 라벨링 (LBL-05) | 외부 모델 의존 | 보류 |
| ZeroMQ/gRPC 엔진 제어 채널 | 현재 프로세스 분리는 mp.Queue(`service/engine.py`) | 보류 |
| 그래버 SDK 실연동 (IMG-03) | 인터페이스만 정의 | 보류 |
| 설비 TCP 판정 출력 | 인터페이스 지점 확보 | 보류 |
| OpenSeadragon 정식 딥줌 | 현재 자립형 캔버스 뷰어로 대체 | 보류 |
| **공정별 ROI 세트 — 노칭 외 공정** | 구조는 구현됨(`configs/schema/processes.yaml`, `/api/processes` rois). 노칭만 정의(electrode/insulation/tab). 라미네이션·스태킹·셀조립·폴딩·리드·패키징·버스바는 실제 ROI 구성 확인 후 YAML에 추가(미정의 공정은 전역 ROI로 폴백) | 대기(공정 ROI 정보 필요) |
