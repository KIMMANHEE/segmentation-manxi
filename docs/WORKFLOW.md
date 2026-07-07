# E2E 워크플로 가이드 (UI 기반)

내 이미지로 **이미지 작업 → 데이터셋 구성 → 모델 학습 → 추론 → 결과 확인**의
전체 흐름을 UI에서 직접 수행하는 방법. Phase B에서 구현 완료되었다.

## 0. 설치 & 서버 실행

GPU 장비(예: RTX 3090)에서 venv 사용을 권장한다. 시스템 파이썬은
`externally-managed-environment` 오류가 날 수 있다.

```bash
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -e ".[dev,export]"       # GPU 추론엔 onnxruntime-gpu / TRT는 별도

cellseg serve --port 8000            # 영속 DB(./data/inspections.db)로 기동
#   → 브라우저에서 http://127.0.0.1:8000/   (워크플로 홈)
```

- `serve`는 기본적으로 **영속 DB**(`./data/inspections.db`)와 레지스트리
  (`./data/registry.json`)로 뜬다. 재시작해도 인제스트한 이미지·라벨·검사 결과가
  유지된다. 휘발성으로 쓰려면 `--db :memory:`.
- 원격/무헤드 장비면 `--host 0.0.0.0`으로 띄우고 SSH 포트포워딩으로 접속한다.
- GPU가 없으면 자동으로 CPU 경로로 동작한다(느리지만 동일 흐름).

## 5단계 흐름

| 단계 | 화면 | 하는 일 | 백엔드 |
|---|---|---|---|
| 1. 이미지 작업 | `/` 갤러리 | 내 이미지 업로드/폴더 등록, 썸네일·딥줌 생성 | `POST /api/images/ingest`, `/api/images/ingest_folder` |
| 2. 라벨링 | `/editor/{id}` | 결함 라벨(브러시·연필), 검수 | `PUT /api/labels/{id}/defect/{roi}` |
| 3. 데이터셋 | `/datasets` | 라벨된 이미지 선택 → 버전 데이터셋(불변 스냅샷) | `POST /api/datasets` |
| 4. 학습 | `/train` 콘솔 | 데이터셋+config로 학습 잡 시작, 손실·지표 라이브 | `POST /api/train`, `/api/train/jobs/{id}` |
| 5. 추론·확인 | `/` 추론 패널 + `/viewer/{id}` | 학습 모델 로드→전체 검사, 결함 내비게이터·GT 비교 | `POST /api/inference/load`, `/api/inference/run_all` |

각 단계의 산출물(라벨/데이터셋/모델/검사 결과)은 DB와 파일 스토리지에 버전으로
남으며, 5단계의 리뷰 태깅(미검/과검)이 2단계 라벨링 큐로 환류된다(data flywheel).

## 단계별 조작

### 1) 이미지 작업 — 홈 `/`
- **업로드**: 홈 상단 업로드 패널에 PNG/TIF 등을 끌어 넣으면 그레이스케일로
  정규화되어 `./data/raw/{id}.png`로 저장되고, 썸네일·딥줌 피라미드가 생성된다.
- **폴더 일괄 등록**: 장비 로컬 경로를 넣고 `ingest_folder`를 호출하면 하위
  이미지를 재귀 등록한다(대량 초기 적재용).
- 갤러리 카드에 라벨 여부·검사 판정 배지가 표시된다.

### 2) 라벨링 — 에디터 `/editor/{id}`
- 갤러리 카드의 **편집** 링크로 진입. 브러시/연필로 결함 영역을 칠하고 클래스
  인덱스를 지정해 저장한다. 저장 규약은 PNG **R채널 = 클래스 인덱스**.
- 저장 시 ROI 라벨이 함께 있으면 라벨 린트(LBL-10)가 자동 실행되어 경계·클래스
  충돌을 경고한다.
- **중요**: M1(ROI 파서)이 아직 미학습이므로, 추론 단계에서 전체 이미지를 하나의
  ROI(기본 `electrode`)로 간주한다. 그래서 **라벨도 그 ROI 헤드로 저장**하면 M2
  단독으로 학습→추론이 성립한다. 다른 ROI를 쓰려면 5단계 로드에서 `roi`를 맞춘다.

### 3) 데이터셋 — `/datasets`
- 라벨된 이미지들을 선택하고 `dataset_id`, val/test 비율을 정해 **버전 스냅샷**을
  만든다. 로트(lot) 단위로 train/val/test를 분할해 데이터 누수를 막는다.
- 같은 `dataset_id`로 다시 만들면 version이 증가한다(불변 이력).

### 4) 학습 — 콘솔 `/train`
- 데이터셋+버전을 고르고 `max_iters`, `crop_size`, `width`(모델 채널폭) 등을 정해
  **학습 잡**을 제출한다. 단일 GPU 순차 실행(동시 1개).
- 진행률 바와 손실/지표 로그가 라이브로 갱신되고, 필요 시 **취소**할 수 있다.
- 완료되면 체크포인트가 `./data/runs/{job}/ckpt_best.pt`로 저장되고 모델
  레지스트리에 `mv_{job}`으로 자동 등록된다.
- 소량 이미지로 감을 잡을 땐 `max_iters` 30~200, `crop_size`를 이미지보다 작게,
  `width` 8~16으로 시작하면 빠르다.

### 5) 추론 & 확인 — 홈 추론 패널 + 뷰어 `/viewer/{id}`
- 홈 추론 패널에서 **모델 선택 → 로드**(`/api/inference/load`, `roi`는 2단계에서
  라벨한 ROI와 일치) 후 **전체 검사**(`run_all`)를 실행하면 갤러리 카드에
  OK/NG/RECHECK 판정 배지가 채워진다.
- 카드의 **뷰어** 링크에서 딥줌으로 결함 인스턴스를 확대 확인하고, 승인 라벨(GT)이
  있으면 TP/FP/FN 색상 비교와 미검(FN) 표시를 볼 수 있다.
- 미검/과검을 태깅하면 라벨링 큐로 환류되어 다음 학습 라운드의 데이터가 된다.

## 규모 조정

내 이미지가 16K 라인스캔이 아니라 일반 크기여도 동작한다. 모델 로드 시 타일 크기를
작은 이미지에 맞춰 축소(`stage2.tile_size=256`, `overlap=32`)하도록 되어 있고, 학습
crop을 이미지보다 작게 잡으면 된다. 더 큰 스케일은 `configs/system_default.yaml`의
`image`/`stage2.tile_size`/`stage1.downscale`를 조정한다.

## 자주 막히는 지점

- **`cellseg: command not found`** → venv 미활성화. `source .venv/bin/activate`.
- **`externally-managed-environment`** → 시스템 파이썬 직접 설치 시도. venv를 쓴다.
- **재시작 후 이미지 목록이 빔** → `--db :memory:`로 떴을 때. 기본(영속 DB)으로 뜬다.
- **추론이 503** → 5단계에서 모델을 아직 로드하지 않음. `/api/inference/load` 먼저.
- **학습이 "이미 실행 중"** → 단일 GPU 순차 실행이라 동시 1개. 앞 잡 완료/취소 후 제출.
