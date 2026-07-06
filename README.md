# CellSeg Inspector

2차전지 셀 외관 결함검사 딥러닝 세그멘테이션 플랫폼.
[기획서](./2차전지_결함검사_세그멘테이션_프로그램_기획서.md)를 토대로 구현한
**이미지 로드 → 데이터셋/라벨 관리 → 학습 → 모델 관리 → 추론(실시간/배치) →
판정 → 평가/환류** 전체 수명주기 소프트웨어이다.

## 문서

- [docs/WORKFLOW.md](./docs/WORKFLOW.md) — UI 기반 E2E 워크플로(내 이미지로 학습→추론→확인)
- [docs/PERFORMANCE.md](./docs/PERFORMANCE.md) — 실시간 추론 최적화 여정(1362→137ms, RTX 3090)
- [docs/BACKLOG.md](./docs/BACKLOG.md) — 보류(pending) 성능·모델 개발 항목

## 핵심 설계 원칙 (기획서 2.4 → 코드 매핑)

| 원칙 | 구현 |
|---|---|
| 속도는 아키텍처로, 검출력은 해상도로 | 2-스테이지 캐스케이드: M1은 1/4 축소 ROI 파싱, M2는 원본 해상도 타일(`cellseg/inference/pipeline.py`) |
| 판정 로직과 모델의 분리 | 모델은 확률맵만 출력, NG/OK는 편집 가능한 룰 엔진(`cellseg/inference/rules.py`, `configs/rules/`) — 재학습 없이 기준 변경 |
| 모든 추론 결과는 자산 | 미검/과검 태깅 → 라벨링 큐 환류(`InspectionDB.review_queue`) |
| 모델은 플러그인 | `BaseSegModel` + `@MODEL_REGISTRY.register` (`cellseg/models/base.py`) — 모델 클래스 1개 등록 + config로 전체 파이프라인 재사용 |
| 재현성 | git hash + config + 데이터셋 버전 + 시드 스냅샷(`ExperimentTracker`) |

## 패키지 구조

```
cellseg/
├─ config/     # 3계층 YAML 상속(시스템→프리셋→실험) + 유효성검사 + diff, 결함 클래스 스키마
├─ data/       # 이미지 IO(PNG/BMP/TIFF/RAW/16bit LUT), ImageSource(폴더감시/그래버 확장점),
│              # 데이터셋 버저닝(lot 단위 split), 결함 중심 샘플러, 증강, copy-paste/파라메트릭 합성,
│              # 합성 셀 시뮬레이터(SYS-09), 라벨 워크플로/린트/pre-label(LBL-04/06/09/10),
│              # 딥줌 피라미드(IMG-08), pHash 중복 탐지(DST-05), COCO 변환(DST-06)
├─ models/     # BaseSegModel 플러그인 + M1(roi_parser_fastscnn) + M2(unet_slim_d8: stride-1 스템,
│              # ≤1/8 다운샘플, dilated bottleneck, ROI별 멀티헤드, head 확장 warm-start)
│              # + M3(anomaly_st: student-teacher 미지 결함 채널, 양품 캘리브레이션)
├─ training/   # 손실 조합기(CE+Dice/Tversky+Boundary+OHEM), 공통 Trainer(AMP/체크포인트/재개/
│              # early-stop/파인튜닝), 경량 실험 추적
├─ inference/  # 실시간 파이프라인(전처리→Stage1→구조판정→동적타일링→Stage2→스티칭→Blob→룰),
│              # fail-safe(무판정 금지), 무중단 모델 교체, 레이턴시 프로파일러, 배치 추론+threshold 스윕,
│              # Shadow 슬롯+A/B 리포트(INF-11/MDL-07), 룰 프로파일(INF-07), 재현 추론(INF-12)
├─ evaluate/   # 인스턴스 매칭(IoU≥0.1 또는 중심점), 크기구간별 recall/FA·이미지, Golden Set 게이트,
│              # 부하 시험 모드+레이턴시 회귀 감시(EVL-11/12)
├─ registry/   # 모델 버전 상태머신(draft→…→production→archived), 원클릭 롤백, 모델 카드
├─ export/     # ONNX export(동적 배치) + PyTorch↔ONNX 정합성 검증, TRT 빌드 명령/메타, 벤치마크 하니스
├─ service/    # SQLite 결과 DB(14.2 스키마) + FastAPI REST API, 엔진 프로세스 분리+워치독(3.2/SYS-01),
│              # 운영 알람(RES-03), 실시간 모니터 대시보드(/dashboard, WebSocket 헬스비트 INF-10)
├─ demo.py     # E2E 시뮬레이션 데모
└─ cli.py      # cellseg demo | benchmark | batch | serve
```

## 빠른 시작

```bash
pip install -e ".[dev,export]"

# E2E 시뮬레이션 데모 (SYS-09): 합성 데이터 생성 → M1/M2 학습 →
# Golden Set 게이트 → 레지스트리 승격 → 배치 검사 → 리포트
cellseg demo --out ./runs/demo

# 모델 벤치마크 (정확도 vs 레이턴시 비교표, MDL-04)
cellseg benchmark --tile 256 --batch 4

# 폴더 배치 추론 (demo가 학습한 체크포인트 사용)
cellseg batch --folder ./my_images --demo-dir ./runs/demo

# API 서버 (운영/엔지니어/관리자 UI 백엔드)
cellseg serve --port 8000    # /docs 에서 OpenAPI 확인

# 테스트
python -m pytest tests/
```

## 신규 모델 추가 (기획서 9.1 워크플로)

파이프라인 코드 수정 없이 모델 클래스 1개 + config로 배포까지 도달한다:

```python
from cellseg.models.base import MODEL_REGISTRY, BaseSegModel

@MODEL_REGISTRY.register("my_net_v1")
class MyNet(BaseSegModel):
    def forward(self, x) -> dict:  # {"logits": {roi: BxCxHxW}}
        ...
    # get_loss / export_onnx / latency_profile 은 기본 구현 상속
```

```yaml
# configs/experiments/exp_0002_my_net.yaml
inherit: presets/electrode_default.yaml
model: {name: my_net_v1}
```

이후: 공통 Trainer 학습 → `benchmark_models`로 기존 모델과 동일 지표/레이턴시
비교 → `export_model` + `parity_check` → `GoldenSetGate.run` 통과 →
`ModelVersionRegistry.transition(..., "staged")`(shadow) → `"production"` 승격.
문제 시 `registry.rollback()` 원클릭 복귀.

## GPU 장비(검사기/학습 서버) 실측 가이드

파이프라인의 모델 호출부는 백엔드 인터페이스(`cellseg/inference/backends.py`)로
추상화되어 있어 PyTorch ↔ ONNX Runtime ↔ TensorRT를 코드 수정 없이 교체한다.
GPU 장비에서의 30ms KPI 실측 절차:

```bash
# 0) 장비 준비: NVIDIA 드라이버 + CUDA 12.x + pip install tensorrt pycuda

# 1) 학습 모델 → ONNX 마스터 (개발 환경에서도 가능)
python -c "from cellseg.export import export_model; ..."   # 또는 demo 산출물 사용

# 2) TRT 엔진 빌드 (FP16 기본, 장비별 빌드 — 엔진 메타 자동 기록)
cellseg trt-build --onnx m2.onnx --engine m2_fp16.engine --precision fp16 \
    --tile 1024 --min-batch 1 --opt-batch 8 --max-batch 16

# 3) INT8 (선택): 대표 양품/결함 이미지 500장+ 폴더로 캘리브레이션
cellseg trt-build --onnx m2.onnx --engine m2_int8.engine --precision int8 \
    --calib-folder ./calib_images
#    → INT8 채택 여부는 quantization_gate(클래스별 recall 하락 ≤0.2%p)로 결정

# 4) 엔진 단독 레이턴시 실측 (CUDA event 기반)
cellseg trt-bench --engine m2_fp16.engine --batch 8 --tile 1024

# 5) 실측 스케일 E2E 벤치 (16384×1000, KPI-01 판정 포함)
cellseg realtime-bench --stage2-engine m2_fp16.engine        # TRT 경로
cellseg realtime-bench --stage2-onnx m2.onnx                 # ORT 교차 검증
cellseg realtime-bench                                        # PyTorch(CUDA) 기준선
```

미충족 시 대응 카드(기획서 6.1): INT8 양자화 → 타일 확대 → 채널 슬리밍 →
듀얼 GPU → C++ 포팅. 개발 컨테이너(CPU)에서는 OrtBackend로 이식성/정합성을
검증하고(`backend_parity_check`), TRT 실측은 GPU 장비에서 수행한다.

이 저장소의 데모/테스트는 CPU만으로 전체 수명주기가 검증되도록 데모
스케일(1024×128, tile 256)을 기본으로 하며, 실측 스케일은 config만 교체한다
(`configs/system_default.yaml`: 16384×1000, tile 1024, overlap 64, downscale 4).

## 기획서 요구사항 커버리지

| 기획서 | 상태 |
|---|---|
| 4.1 이미지 로드 (IMG-01/02/06/07/10) | 구현 — PNG/BMP/TIFF/RAW, 폴더 감시, 메타 파싱, 무결성 격리, 16bit LUT |
| 4.2 데이터셋 (DST-01/02/03) | 구현 — 불변 스냅샷 버저닝, lot 단위 split, 클래스 통계 |
| 5.2 데이터 공급 (TRN-01~05) | 구현 — 결함 중심 샘플러, hard negative 풀, 증강, copy-paste, 파라메트릭 생성기 |
| 5.3 학습 실행 (TRN-10~18) | 구현 — 손실 조합기, AMP, 체크포인트/재개, early stop, 파인튜닝, 재현성 |
| 6.1/6.2 실시간 추론 (INF-01~09) | 구현 — 워밍업, 무중단 교체, 동적 타일링/배치, 룰 엔진, fail-safe (TRT 백엔드는 Phase 2) |
| 6.3 배치 추론 (BAT-01~05) | 구현 — 폴더/데이터셋 대상, threshold 스윕, 요약 리포트 |
| 8.1/8.2/8.3 평가 (EVL-01~04, 10) | 구현 — 인스턴스 매칭, 크기구간 recall, Golden Set 게이트, ONNX 정합성, 레이턴시 프로파일러 |
| 9.2 신규 모델 개발 (MDL-01~08, 11) | 구현 — 플러그인, 공통 Trainer, 실험 추적, 벤치마크 하니스, 레지스트리/롤백, head 확장, 모델 카드 |
| INF-07/11/12, MDL-07 | 구현 — 룰 프로파일 전환, Shadow 슬롯(레이턴시 가드)+A/B 불일치 리포트, 재현 추론(당시 모델+당시 룰) |
| EVL-11/12 | 구현 — 지정 fps replay 부하 시험(드롭/p99 판정), 레이턴시 회귀 감시(배포 차단) |
| 3.2 프로세스 분리, SYS-01/02 | 구현 — 엔진 독립 프로세스(제어 채널) + 워치독 자동 재기동(<10s 실측) + fail-safe (ZeroMQ 교체는 확장점) |
| 7.1 운영 화면 (RES-01/02/03) | 구현 — `/dashboard` 자립형 모니터(판정 배지/Pareto/레이턴시 게이지/알람), WebSocket 1s 헬스비트 |
| 7.2 리뷰 뷰어 (RES-10/11/12/15/17) | 구현 — `/viewer/{image_id}` 자립형 딥줌 캔버스: 전체↔1:1 왕복, 오버레이 토글, 결함 내비게이터(점프·확대), GT 비교 TP/FP/FN 채색, 판정 근거 |
| 4.3 라벨링 (LBL-04/06/09/10) | 구현 — 검수 상태머신(미라벨→라벨중→검수대기→승인/반려·사유 필수), pre-label 초안 저장, 리뷰 태깅→큐 상단 유입, 라벨 린트(ROI 밖/고립 노이즈/클래스 불일치). 라벨 편집 GUI는 후속 트랙 |
| 5.1 M3 + MDL-10a | 구현 — student-teacher anomaly 플러그인(양품만으로 학습·분위수 캘리브레이션), anomaly map을 룰 엔진에 융합해 미지 결함을 '재검' 등급 안전망 처리 |
| DST-05/06 | 구현 — pHash near-duplicate 그룹핑, COCO ↔ 마스크 상호 변환 |
| 3.3 추론 백엔드 | 구현 — PyTorch/ONNX Runtime/TensorRT 10 백엔드 인터페이스, 파이프라인 무수정 교체, 백엔드 간 정합성 검증. TRT 엔진 빌드(`cellseg trt-build`, FP16/INT8+엔트로피 캘리브레이션)·실측(`trt-bench`/`realtime-bench`)은 GPU 장비 실행 |
| MDL-05 INT8 | 구현 — ORT 정적 양자화(QDQ, 엔트로피) + TRT INT8 캘리브레이터, recall 하락 ≤0.2%p 게이트(미달 시 FP16 유지) |
| LBL-02/03 라벨 에디터 | 구현 — `/editor/{image_id}` 자립형 캔버스: 브러시/지우개/1px 연필, 클래스 팔레트, 밝기·대비·감마, 딥줌 위 편집, 스트로크 실행취소, 저장 시 린트 자동 실행 |
| MDL-08/09 워크플로 | 구현 — 신규 클래스 추가 6단계 체크리스트(순서 강제·검증기), 온보딩 위저드(클래스×크기구간 목표 매트릭스·진행률·부족 셀 하이라이트) |
| SYS-07 권한, RES-19, SYS-03 | 구현 — API key RBAC(운영자/엔지니어/관리자, 키 해시 저장), 수동 재판정 override(사유 필수·원 판정 보존·이력), JSON 구조화 감사 로그(판정/룰변경/모델전환/라벨수정/override) |
| RES-16 모델 비교 뷰 | 구현 — `/compare/{image_id}?left=..&right=..` 좌우 동기화 팬/줌, 판정 배지, 한쪽에만 있는 검출 목록 |
| RES-18 리포트 | 구현 — HTML(결함 crop 썸네일 인라인·override 표기)/CSV(Excel 호환), `cellseg report` CLI |
| INF-05, IMG-05 | 구현 — 3-스레드 러너(수신/추론/출력 중첩, 버스트 큐, drop 시에도 fail-safe 판정 100% 출력), CUDA 시 pinned memory + 비동기 H2D |
