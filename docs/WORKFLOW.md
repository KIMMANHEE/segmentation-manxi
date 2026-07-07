# E2E 워크플로 가이드 (UI 기반)

내 이미지로 **이미지 작업 → 데이터셋 구성 → 모델 학습 → 추론 → 결과 확인**의
전체 흐름을 UI에서 직접 수행하는 방법. (Phase B에서 구현 중 — 완료 시 이 문서를
단계별 화면과 함께 갱신한다.)

## 서버 실행

```bash
pip install -e ".[dev,export]"
cellseg serve --port 8000
# 브라우저에서 http://127.0.0.1:8000/  (워크플로 홈)
```

## 5단계 흐름

| 단계 | 화면 | 하는 일 | 백엔드 |
|---|---|---|---|
| 1. 이미지 작업 | `/` 갤러리 | 내 이미지 업로드/폴더 등록, 썸네일·딥줌 생성 | `POST /api/images/ingest` |
| 2. 라벨링 | `/editor/{id}` | ROI/결함 라벨(브러시·연필), pre-label 보조, 검수 | `PUT /api/labels/...` |
| 3. 데이터셋 | `/datasets` | 승인 라벨 이미지 선택 → 버전 데이터셋(불변 스냅샷) | `POST /api/datasets` |
| 4. 학습 | `/train` 콘솔 | 데이터셋+config로 학습 잡 시작, 손실·지표 라이브 | `POST /api/train` |
| 5. 추론·확인 | `/viewer/{id}` | 학습 모델로 검사, 결함 내비게이터·GT 비교·태깅 | `POST /api/inspect` |

각 단계의 산출물(라벨/데이터셋/모델/검사 결과)은 DB와 파일 스토리지에 버전으로
남으며, 5단계의 리뷰 태깅(미검/과검)이 2단계 라벨링 큐로 환류된다(data flywheel).

## 규모 조정

내 이미지가 16K 라인스캔이 아니라 일반 크기여도 동작한다. `configs/system_default.yaml`의
`image`/`stage2.tile_size`/`stage1.downscale`를 이미지에 맞게 조정하거나, 학습 시
crop 크기를 이미지보다 작게 설정한다. GPU가 없으면 자동으로 CPU로 동작(느리지만 동일 흐름).

> 상세 화면과 조작법은 Phase B 구현 완료 시 채운다.
