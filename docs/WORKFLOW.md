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
| 2·템플릿. ROI 반자동 | `/roi-templates` | 공정·모델별 ROI 영역을 그려 이미지들에 일괄 적용 | `POST /api/roi-templates`, `.../apply` |
| 2a. ROI 라벨(Layer A) | `/editor/{id}` | 예외 이미지 ROI 손보정 | `PUT /api/labels/{id}/roi` |
| 2b. 결함 라벨(Layer B) | `/editor/{id}` | ROI별 결함 라벨(브러시·연필), 검수 | `PUT /api/labels/{id}/defect/{roi}` |
| 3. 데이터셋 | `/datasets` | 라벨된 이미지 선택 → 버전 데이터셋(불변 스냅샷) | `POST /api/datasets` |
| 4a. M1 학습(ROI) | `/train` 콘솔 (대상=ROI) | 영역 분할기(M1) 학습·등록 | `POST /api/train` `target=roi` |
| 4b. M2 학습(결함) | `/train` 콘솔 (대상=결함) | 영역별 결함 검사기(M2) 학습·등록 | `POST /api/train` `target=defect` |
| 5. 추론·확인 | `/` 추론 패널 + `/viewer/{id}` | M1+M2 로드→2-스테이지 검사, 결함 내비게이터·GT 비교 | `POST /api/inference/load`, `/api/inference/run_all` |

각 단계의 산출물(라벨/데이터셋/모델/검사 결과)은 DB와 파일 스토리지에 버전으로
남으며, 5단계의 리뷰 태깅(미검/과검)이 2단계 라벨링 큐로 환류된다(data flywheel).

## 단계별 조작

### 1) 이미지 작업 — 홈 `/`
- **업로드**: 홈 상단 업로드 패널에 PNG/TIF 등을 끌어 넣으면 그레이스케일로
  정규화되어 `./data/raw/{id}.png`로 저장되고, 썸네일·딥줌 피라미드가 생성된다.
- **폴더 일괄 등록**: 장비 로컬 경로를 넣고 `ingest_folder`를 호출하면 하위
  이미지를 재귀 등록한다(대량 초기 적재용).
- 갤러리 카드에 라벨 여부·검사 판정 배지가 표시된다.

### 2·템플릿) ROI 반자동 라벨 — `/roi-templates`
2차전지 라인은 **공정(process)** 과 **제품 모델(model)** 로 나뉜다.
- 한 공정 안의 여러 제품 모델은 ROI 경계가 규칙적이고 **상하좌우·크기 차이만** 있다
  (예외 존재 가능).
- 공정(노칭/라미네이션/스태킹/셀조립/폴딩/리드/패키징/버스바)별로는 이미지 형태가
  다르다.

그래서 ROI 정답을 알고 있다면, (공정, 모델)마다 ROI 영역을 **한 번만 그려** 템플릿으로
저장하고 같은 모델 이미지들에 일괄 적용한다:
1. 공정 선택 + 제품 모델명 입력 + 참조 이미지 선택.
2. ROI 클래스(electrode/insulation/tab)를 고르고 이미지 위를 드래그해 사각형 영역 추가
   (좌표는 정규화 0..1 → 이미지 크기가 달라도 스케일됨).
3. **템플릿 저장**. (또는 어노테이션 툴의 **절대 픽셀 좌표**를 그대로 붙여넣기 —
   참조 이미지의 실제 크기로 자동 정규화된다. 예: electrode `[1700,0,13794,1430]`.)
4. 모델 간 미세 오프셋/크기 차이는 **dx/dy/배율** 슬라이더로 조정(미리보기 즉시 반영).
   조정값은 개별 이미지 또는 **일괄** 적용 가능하며, "템플릿 기본으로 저장" 체크 시
   다음 적용의 기본값이 된다.
5. **ROI 라벨 일괄 생성** → 대상 이미지들의 `roi.png`가 자동 생성된다.
6. 규칙에서 벗어나는 **예외 이미지**만 아래 에디터 Layer A에서 손보정한다. 손보정
   결과와 자동 라벨이 함께 M1 학습 데이터가 된다.

> 규칙적 공정은 이 기하 템플릿만으로도 ROI가 충분할 수 있고, M1은 예외·변형이 많은
> 공정에서 자동 분할을 학습하는 용도로 병행한다.

### 2) 라벨링 — 에디터 `/editor/{id}`
에디터 좌측 **레이어** 선택으로 두 계층을 각각 편집한다. 저장 규약은 둘 다
PNG **R채널 = 인덱스**.

- **Layer A · ROI 영역 (M1용)**: 한 장 안의 electrode(1)/insulation(2)/tab(3)
  영역을 브러시로 칠한다(배경=0=지우개). 셀 전체가 한 프레임에 들어오는
  (A) 방향에서는 이 레이어가 **필수** — M1이 이 라벨로 영역 분할을 배운다.
- **Layer B · 결함 (M2용)**: ROI를 고른 뒤 그 영역의 결함(pin_hole/scratch/…)을
  칠한다. 저장 시 ROI 라벨이 함께 있으면 라벨 린트(LBL-10)가 경계·클래스 충돌을
  경고한다.
- 권장 순서: 먼저 Layer A로 영역을 나누고 → Layer B로 각 영역 결함을 라벨.

### 3) 데이터셋 — `/datasets`
- 라벨된 이미지들을 선택하고 `dataset_id`, val/test 비율을 정해 **버전 스냅샷**을
  만든다. 로트(lot) 단위로 train/val/test를 분할해 데이터 누수를 막는다.
- 같은 `dataset_id`로 다시 만들면 version이 증가한다(불변 이력).

### 4) 학습 — 콘솔 `/train`
- 데이터셋+버전, **대상**(ROI(M1) / 결함(M2)), `max_iters`, `crop_size`,
  `width`(모델 채널폭)을 정해 **학습 잡**을 제출한다. 단일 GPU 순차 실행(동시 1개).
  - **대상=ROI(M1)**: `roi.png`(Layer A)로 영역 분할기를 학습. 이미지·라벨을
    M1 추론 스케일(1/`downscale`, 기본 1/4)로 축소해 크롭 학습한다.
  - **대상=결함(M2)**: `defect_{roi}.png`(Layer B)로 영역별 결함 검사기를 학습.
- 진행률 바와 손실/지표 로그가 라이브로 갱신되고, 필요 시 **취소**할 수 있다.
- 완료되면 체크포인트가 `./data/runs/{job}/ckpt_best.pt`로 저장되고 모델
  레지스트리에 `mv_{job}`으로 자동 등록된다(M1은 `roi_parser_fastscnn`,
  M2는 `unet_slim_d8`로 구분).
- 소량 이미지로 감을 잡을 땐 `max_iters` 30~200, `crop_size`를 이미지보다 작게,
  `width` 8~16으로 시작하면 빠르다. (A) 방향은 **M1과 M2를 각각 한 번씩** 학습.

### 5) 추론 & 확인 — 홈 추론 패널 + 뷰어 `/viewer/{id}`
- 홈 추론 패널에서 **M2(결함) 모델**과 **M1(ROI) 모델**을 각각 골라 **로드**한다.
  - M1을 선택하면 **2-스테이지**: 학습된 M1이 이미지를 영역 분할 → 영역별로 M2가
    검사(`mode: 2-stage`). (A) 방향의 정식 경로.
  - M1을 `없음`으로 두면 전체를 단일 ROI로 간주하는 폴백(`mode: single-roi`).
- **전체 검사**(`run_all`)를 실행하면 갤러리 카드에 OK/NG/RECHECK 판정 배지가
  채워진다.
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
