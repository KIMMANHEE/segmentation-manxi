# CellSeg Inspector — 학습·추론 기술 설명서 (포트폴리오·면접용)

2차전지 셀 외관 결함을 검사하는 딥러닝 세그멘테이션 프로그램 **CellSeg Inspector**가
**어떻게 학습(Training)하고 추론(Inference)하는지**를 설명하는 문서다. 각 기술 요소마다

- **How — 어떻게 구현했는가**
- **What — 그 기술이 의미하는 것**
- **Why — 왜 그렇게 구현했는가**

의 세 축으로 정리했다. 면접에서 "이 부분을 왜 이렇게 만들었는가"라는 질문에
근거를 대며 답할 수 있도록 설계 의도를 함께 담았다.

> 한 줄 요약: **16K 라인스캔 이미지에서 미세 결함을 실시간(수십~수백 ms)으로 찾기 위해,
> "영역을 먼저 좁히고(ROI) → 영역 안만 정밀 검사(결함)"하는 2-스테이지 캐스케이드**를
> 학습·추론 양쪽에서 일관되게 구현했다.

---

## 0. 문제 정의 — 왜 일반 세그멘테이션으로는 안 되는가

- **입력이 극단적으로 크고 비대칭**하다: 라인스캔 원본이 최대 16384×1000급, 실측은
  15552×1431처럼 **가로:세로 ≈ 10:1**. 결함은 그 안의 **수~수십 px**짜리 미세 영역.
- **결함은 희소**하다: 정상 픽셀이 절대다수, 결함은 국소·희소. 그대로 학습하면 모델이
  전부 "정상"이라고 답해도 정확도가 높아지는 **극단적 클래스 불균형**.
- **실시간 제약**: 인라인 검사라 장당 수십 ms 예산. 16K 이미지 전체를 고해상도로
  한 번에 세그멘테이션하는 것은 메모리·속도 모두 비현실적.

이 세 제약이 이후 모든 설계 결정(캐스케이드, 타일링, GPU 후처리, 결함 중심 샘플링,
손실 설계)의 **근본 이유**다.

---

## 1. 시스템 아키텍처 — 2-스테이지 캐스케이드

```
원본 이미지
   │
   ▼
[M1] ROI Parser (Fast-SCNN)        1/4~1/8 축소 입력
   │   배경 / electrode / insulation / tab 로 영역 분할
   ▼
[구조 판정]  tab 기하(면적·세장비·solidity)로 변형/결손 판정
   │
   ▼
[M2] Defect Segmenter (U-Net slim) ROI bbox 타일만 정밀 추론, ROI별 멀티헤드
   │   영역별 결함 클래스 세그멘테이션
   ▼
[M3] Anomaly (선택)  학습되지 않은 이상 패턴 보조 검출
   │
   ▼
[룰 엔진]  결함 인스턴스 + 구조 판정 → OK / NG / RECHECK
```

**How**: 서로 다른 역할의 두 모델을 직렬로 연결했다. M1은 저해상도로 **어디가
무슨 영역인지**만 빠르게 답하고, M2는 그 영역의 bbox에 해당하는 타일만 고해상도로
받아 **결함이 있는지**를 정밀 세그멘테이션한다.

**What**: 캐스케이드(cascade)는 "값싼 필터로 후보를 좁히고 → 비싼 정밀 검사를
후보에만 적용"하는 고전적 연산 절약 패턴이다. 얼굴 검출의 Viola-Jones,
2-stage detector(RPN→head)와 같은 계열의 사고방식을 세그멘테이션에 적용했다.

**Why** — M1을 앞에 둔 5가지 이유:
1. **영역 라우팅**: 결함은 electrode/insulation/tab에서 의미가 다르다(같은 스크래치도
   electrode에선 치명적, 배경에선 무의미). M1이 영역을 나눠줘야 M2가 영역별 head로
   맥락에 맞게 판단한다.
2. **연산 가지치기**: 16K 전체를 M2로 보지 않고 **ROI bbox 타일만** 추론 → 배경 연산
   제거. 성능표에서 학습된 M1 투입이 total 1138→503ms에 크게 기여.
3. **배경 억제**: ROI 밖(장비 프레임·여백)에서의 오검출을 **구조적으로 0**으로 만든다
   (아래 3.4 ROI 게이팅).
4. **구조 판정 근거**: M1의 tab 영역 자체가 tab 변형/결손을 기하로 판정하는 입력이 된다.
5. **무라벨 자동화**: 규칙적 공정은 ROI 템플릿으로, 변형이 많은 공정은 M1 학습으로
   ROI를 자동 산출 → 매 이미지 수동 ROI 지정 불필요.

> 트레이드오프도 정직하게: 실측에서 10:1 초광폭 이미지에 정사각 랜덤 크롭을 주면 M1이
> 대부분 electrode만 보게 되어 학습이 어렵다. 그래서 **ROI 출처를 `라벨 ROI`(템플릿+자동
> 정렬로 만든 정확한 roi.png)로 대체**할 수 있게 해, M1 품질과 무관하게 배경 억제가
> 동작하도록 이중화했다. (개선 항목은 `docs/BACKLOG.md`에 pending으로 관리.)

---

## 2. 학습 (Training)

### 2.1 M1(ROI Parser) 학습 — 저해상도 영역 분할

**How** (`cellseg/service/workflow.py::_make_roi_batch_fn`):
- 이미지와 ROI 마스크(`roi.png`, R채널=클래스 인덱스)를 **M1 추론 스케일과 동일하게
  1/`downscale`(기본 1/4)로 축소**한 뒤 랜덤 크롭으로 배치를 만든다.
- 클래스 가중치를 `[1.0] + [5.0]*(n-1)`로 줘 **전경 ROI를 배경보다 5배** 가중.
- 학습 콘솔의 **경계무시(px)** 값(`roi_boundary_ignore`)을 주면 ROI 라벨 경계
  ±N px를 손실에서 `ignore_index`로 제외한다.

**What**: M1은 픽셀을 4클래스(bg/electrode/insulation/tab)로 분류하는 시맨틱
세그멘테이션 학습이다. **"학습 입력 해상도 = 추론 입력 해상도"**를 맞춘 것이 핵심.

**Why**:
- *축소해서 학습*: M1은 추론 때 1/4로 축소된 입력을 받는다. 학습도 같은 스케일로 해야
  train/inference **도메인 갭이 없다**. 또 저해상도라 넓은 문맥을 싸게 본다.
- *전경 5배 가중*: 배경 픽셀이 압도적이라 무가중이면 "전부 배경"으로 수렴. 전경을
  가중해 영역 경계를 배우게 한다.
- *경계무시*: 사람이 그린 ROI 경계는 ±수 px 오차가 불가피하다. 그 애매한 경계를 손실에서
  빼야 **라벨 노이즈가 학습을 오염시키지 않는다**. 위치가 장마다 흔들리는 라인스캔에서
  특히 중요.

### 2.2 M2(Defect Segmenter) 학습 — 결함 중심 샘플링 + 멀티헤드

**How** (`_make_batch_fn` + `cellseg/data/sampler.py::DefectCropSampler`):
- `defect_{roi}.png`(Layer B 결함 라벨)로 학습한다.
- **DefectCropSampler**가 배치의 대부분(약 90%)을 **결함 인스턴스를 중심으로 지터를 준
  크롭**으로 채운다(`defect_crop_ratio`, `jitter_px`).
- **GOOD(정상) 이미지도 학습에 넣는다**: 결함이 없는 크롭은 `roi.png`로 어떤 ROI인지
  판별해 **해당 ROI head의 배경(negative) 타깃**으로 라우팅한다. 빈 타깃만 남는 배치는
  안전 가드로 스킵.
- ROI별 **멀티헤드**: `class_weights`를 `{roi: tensor([1.0]+[w]*(n-1))}`로 head마다
  구성.

**What**: 극단적 클래스 불균형에서 **"보고 싶은 것을 의도적으로 많이 보여주는"** 샘플링
전략(hard/positive mining의 데이터 버전)과, 영역별로 결정 경계를 분리하는 멀티헤드 구조.

**Why**:
- *결함 중심 크롭*: 랜덤 크롭이면 결함이 든 크롭이 거의 안 뽑혀 학습 신호가 희박하다.
  결함 좌표를 중심으로 뽑되 지터를 줘 **위치 편향은 막고 결함 노출은 늘린다**.
- *GOOD을 negative로*: 정상만 넣지 않으면 모델이 "무늬만 보이면 결함"이라 답하는
  **과검(false positive)** 을 하게 된다. 정상 크롭을 배경 타깃으로 명시적으로 학습시켜
  과검을 억제한다. 현장에서 과검은 곧 라인 정지·재검 비용이라 실효가 크다.
- *멀티헤드*: electrode의 정상 무늬가 insulation에선 이상일 수 있다. head를 나눠
  영역별 문맥을 분리 학습한다.

### 2.3 손실 함수 설계 — 다항 결합

**How** (`cellseg/training/losses.py::LossCombiner`):
`CE + Tversky/Dice + Boundary + OHEM`을 가중 결합. 전부 `ignore_index`(기본 -100)를
존중하고, CE는 `ce.sum()/valid.sum().clamp(min=1)`로 유효 픽셀만 평균낸다.
- **CE**: 픽셀 분류 기본항.
- **Tversky/Dice**: 영역 겹침(IoU 계열) 최적화, `alpha/beta`로 FP/FN 균형 조절.
- **Boundary**: 경계 정밀도 항.
- **OHEM**(`ohem_topk`): 손실 상위 k%(어려운 픽셀)만 역전파.

**What**: 단일 손실의 약점을 서로 보완하는 **멀티-term 손실**. 픽셀 정확도(CE)·영역
정합(Dice)·경계(Boundary)·난이도(OHEM)를 동시에 겨냥.

**Why**:
- CE만 쓰면 불균형에 약하고 경계가 뭉갠다. Dice/Tversky는 작은 결함의 영역 정합에 강하고,
  Tversky의 `beta`를 올리면 **미검(FN) 억제**로 튜닝된다(검사기에서 미검이 과검보다 치명적).
- Boundary는 수 px 결함의 **경계**를 살린다.
- OHEM은 쉬운 배경이 손실을 지배하지 않게 **어려운 픽셀에 집중**시킨다.
- `ignore_index` 일관 처리: 애매 경계·미라벨 영역을 손실에서 빼기 위해 모든 항이
  같은 규약을 지켜야 한다.

### 2.4 학습 인프라 — 잡 매니저 + AMP

**How**:
- **TrainingJobManager**(`cellseg/service/jobs.py`): 학습을 백그라운드 스레드로 실행,
  단일 GPU 순차(동시 1개), 진행률·손실 라이브 로그, 취소 지원. 완료 시 체크포인트를
  `./data/runs/{job}/ckpt_best.pt`로 저장하고 모델 레지스트리에 `mv_{job}`로 자동 등록.
- **AMP**(`cellseg/training/trainer.py`): CUDA에서 `torch.amp.autocast` + `GradScaler`로
  FP16 혼합정밀 학습, `unscale_` 후 grad clipping, poly/cosine 스케줄러 + warmup.

**What**: 웹 UI에서 학습을 제출·모니터·취소하는 **MLOps 미니 파이프라인**과, 메모리·속도를
아끼는 표준 혼합정밀 학습 루프.

**Why**:
- 학습을 API 요청 스레드에서 떼어내야 UI가 블로킹되지 않고 진행률을 스트리밍할 수 있다.
  단일 GPU라 순차 실행으로 자원 경합을 원천 차단.
- AMP는 3090 같은 단일 GPU에서 **메모리 절감·속도 향상**을 공짜에 가깝게 얻는다. GradScaler로
  FP16 언더플로를 막고, clipping으로 발산을 막는다. 학습 FP16은 추론 FP16 운용점과도 결이 맞다.
- 자동 레지스트리 등록으로 **학습 산출물이 곧바로 추론 패널에서 선택 가능** → data flywheel의
  마찰을 없앤다.

---

## 3. 추론 (Inference)

파이프라인 핵심은 `cellseg/inference/pipeline.py::_inspect_inner`.

### 3.1 ROI 출처(roi_source) — 세 가지 선택지

**How** (`workflow.py::_apply_stage1_for`): `라벨 ROI` / `자동` / `M1 모델` 중 선택.
`라벨 ROI`면 저장된 `roi.png`를 그대로 `_stage1` 결과로 쓰고, `M1`이면 학습된 M1 출력을,
`자동`이면 roi.png가 있으면 그것·없으면 M1/폴백을 쓴다.

**What**: "결함을 어느 영역 안으로 한정할지" 정하는 마스크의 **출처를 런타임에 교체**하는
전략 패턴.

**Why**: M1 학습 품질이 아직 낮아도 **정확한 라벨 ROI로 배경 억제를 보장**하기 위해서다.
실측에서 M1 품질과 배경 오검출 억제를 **분리**한 실용적 이중화. 배경 오검출이 보이면
`라벨 ROI`로 바꾸면 즉시 사라진다.

### 3.2 타일링(plan_tiles) — 큰 이미지를 조각으로

**How**: M1이 준 ROI bbox를 기준으로 `tile_size`(기본 1024)·`tile_overlap`(64)로 타일을
계획(`plan_tiles`)하고, 각 타일만 M2로 추론한다. overlap은 최대 결함 폭 이상으로 잡는다.

**What**: 메모리에 안 올라가는 초대형 이미지를 겹치는 조각으로 나눠 추론하고 다시
스티칭하는 표준 기법.

**Why**: 16K 이미지를 통째로 GPU에 못 올린다. overlap을 결함 폭 이상 줘야 **타일 경계에
걸친 결함이 잘리지 않는다**. ROI bbox 밖은 애초에 타일을 만들지 않아 배경 연산을 뗀다.

### 3.3 GPU 후처리 압축 — 병목 제거의 핵심

**How**: softmax·argmax를 **GPU에서** 수행하고, 채널 수만큼의 확률맵 대신 `(score, cls)`
2장만 GPU→CPU로 전송한다. CPU는 `extract_instances_from_labelmap`로 argmax 라벨맵에서
인스턴스를 뽑는다.

**What**: GPU→CPU **전송량 최소화**. 타일 × ~17채널 × 1024² 확률맵을 통째 옮기는 대신,
승자 클래스와 그 확률 2장만 옮긴다.

**Why**: 프로파일링으로 **병목이 M2 모델이 아니라 후처리(전송+CCL)** 임을 특정했기 때문.
백엔드(torch/ort/trt)를 바꿔도 stage2가 348~411ms로 비슷했던 것이 "후처리가 공통 바닥"이라는
결정적 단서였다. 압축 전송으로 stage2 348→98ms. **추측이 아니라 계측으로 병목을 찾아
그 지점을 친** 사례.

### 3.4 ROI 게이팅 — 배경 오검출 구조적 제거

**How**: 스티칭한 클래스 캔버스에 `cls_canvas[~gate] = 0`. `gate`는 ROI 마스크로,
ROI 밖 픽셀의 클래스를 강제로 배경(0)으로 만든다.

**What**: 후처리 단계에서 **관심 영역 밖의 모든 검출을 마스크로 지워버리는** 게이팅.

**Why**: 사용자가 실제로 겪은 문제 — 배경/무관 영역에 결함이 오버레이됨 — 를 **모델 재학습
없이 구조적으로** 없앤다. 폴백(단일 ROI)에선 전체가 한 ROI라 배경까지 찍히므로, 이때는
`라벨 ROI`로 게이트를 공급해 해결한다.

### 3.5 Blob 분석 + 인스턴스 병합(merge_instances)

**How** (`cellseg/inference/blob.py`):
- `extract_instances_from_labelmap`: argmax 라벨맵을 연결요소분석(CCL, `ndimage.label`)해
  인스턴스별 {클래스, 면적, bbox, 중심, score, 세장비} 추출. 전역 foreground bbox를
  한 번 구해 크롭한 뒤 CCL을 돌려 16K 전체 스캔을 상각.
- `merge_instances(instances, gap_px)`: 비구조 인스턴스에 대해 **union-find**로 bbox가
  `gap_px` 이내로 인접한 조각을 하나로 병합. 대표는 최대 면적 조각, bbox는 합집합,
  area는 합, score는 최대.

**What**: 픽셀 마스크를 **셀 수 있는 결함 인스턴스**로 바꾸는 단계와, 경계에서 쪼개진
조각을 물리적 하나로 되붙이는 후처리.

**Why**: 사용자가 겪은 문제 — 결함 1개가 Rect 2개로 쪼개져 보임 — 의 원인은 결함이
**ROI 경계/타일/임계값 경계에서 조각남**이었다. `merge_gap_px`(기본 2) 이내 조각을 병합해
"1 결함 = 1 인스턴스"를 회복한다. 구조 판정 인스턴스는 성격이 달라 병합에서 제외.
크롭-후-CCL은 **희소 결함에서 CCL 영역을 크게 줄여** merge_blob 레이턴시를 낮춘다.

### 3.6 구조 판정(Structural Judgment)

**How** (`cellseg/inference/structure.py::analyze_tab_structure`): M1의 tab 영역에서
면적비(`min_tab_area_ratio`)·세장비(`aspect_ratio_range`)·컨투어 solidity(`solidity_min`)를
계산해 no_tab / deformation을 판정하고, tab bbox를 `StructuralJudgment.tab_bbox`에 담는다.

**What**: 학습이 아닌 **기하(geometry) 규칙**으로 tab 결손·변형·접힘을 잡는 결정론적 판정.

**Why**: tab 결손/변형은 "패턴"이 아니라 **형상 이상**이라 기하 규칙이 더 정확·안정적이고
설명 가능하다(면접에서 "왜 여긴 딥러닝을 안 썼나"의 답: 결정론적으로 충분하고 검증이 쉬움).
tab이 없으면 bbox를 전체 프레임으로, 있으면 tab 실제 bbox로 잡아 **구조 판정에도 빈 bbox가
남지 않게** 했다(빈 bbox 이슈의 수정).

### 3.7 룰 엔진 + 레이턴시 프로파일러

**How**:
- **룰 엔진**: 결함 인스턴스 + 구조 판정을 종합해 최종 판정 `OK / NG / RECHECK`. 무판정은
  금지하고 애매하면 기본 `RECHECK`(fail-safe).
- **LatencyProfiler**: preprocess/stage1_roi/structure/tile_plan/stage2_defect/merge_blob/
  anomaly/rule_judge/total 단계별로 계측. `run_all`이 이미지별·요약(mean/max) 레이턴시를 반환.

**What**: 규칙 기반 최종 의사결정과, **단계별로 시간을 쪼개 보여주는** 관측성(observability)
계층.

**Why**:
- 검사기는 **무판정이 있으면 안 된다** — 놓치느니 재검(RECHECK)이 안전하다(fail-safe).
- 프로파일러가 있어야 3.3의 "병목이 후처리"라는 결론을 **데이터로** 낼 수 있다. 사용자가
  "이미지별·전체 추론 시간을 보고 싶다"고 요청 → `run_all`이 per-image + summary를 반환하게
  구현. **측정 없이는 최적화도 없다**는 원칙의 구현체.

---

## 4. ROI 템플릿 + 자동 정렬 — 라벨링 자동화

**How** (`cellseg/service/roi_template.py`):
- (공정, 제품모델)마다 ROI 영역을 **한 번만** 그려 템플릿으로 저장(정규화 0..1 좌표 또는
  절대 픽셀 붙여넣기 → 참조 이미지 크기로 자동 정규화). 같은 모델 이미지들에 일괄 적용.
- **자동 정렬**(`estimate_offset`): 각 이미지의 열/행 **밝기 그래디언트 프로파일**과 템플릿을
  정규화 상호상관으로 맞춰 `dx/dy`를 산출. `min_corr`(0.35) 신뢰도 게이트와 `max_shift`(120)로
  제한. 이미지에 스냅된 `roi.png`를 생성.

**What**: 규칙적 공정에서 **기하 템플릿 + 이미지별 자동 정렬**로 ROI 라벨을 반자동 생성하는
데이터 파이프라인. 예외만 에디터 Layer A로 손보정.

**Why**:
- 같은 제품모델은 ROI가 규칙적이고 상하좌우·크기 차이만 있다. 매 장 손라벨은 낭비 →
  한 번 그려 일괄 적용.
- 그런데 같은 모델도 장마다 수~수십 px 흔들린다. **그래디언트 기반 상관**을 쓴 이유: 평평한
  electrode의 raw 밝기로 상관을 재면 탐색 경계로 드리프트(실측 dx=-300 버그)한다. 밝기의
  **변화(경계)** 를 정렬 신호로 삼고 신뢰도 게이트·최대 이동 제한을 둬 오정렬을 막았다.
- 이 자동 라벨이 곧 M1 학습 데이터이자, 추론 `라벨 ROI`의 출처가 된다 — **한 자산이
  라벨→학습→추론에 재사용**된다.

---

## 5. 성능 최적화 여정 — 1362ms → 137ms (약 9.9배)

RTX 3090, 실측 스케일(16384×1000, 1024 타일), `cellseg realtime-bench` 계측.

| 단계 | total | 핵심 변경 | 원리 |
|---|---|---|---|
| FP32 eager 기준선 | 1362 | 최적화 전 | — |
| FP16 autocast | 1138 | CUDA autocast | 혼합정밀 |
| + 채널 슬리밍 + 학습 M1 | 503 | width 32→16, 학습 M1로 ROI 축소 | 연산량↓·배경 타일 제거 |
| + TensorRT FP16 엔진 | 440 | ONNX→TRT FP16 | 커널 퓨전 |
| + GPU 후처리 압축 | 159 | GPU argmax, (score,cls)만 전송 | 전송량↓ (병목 제거) |
| + 배치패딩 제거·TRT 스트림·bbox 상각 | **137** | 패딩 낭비 제거·전용 스트림·CCL 크롭 | 낭비 제거 |

**면접 핵심 서사**: "9.9배 단축의 최대 기여는 모델 경량화가 아니라 **후처리 병목의 발견과
제거**였다. `trt-bench`(엔진 단독)와 `realtime-bench`(E2E)를 **분리 측정**해, 엔진은
타일당 1.9ms인데 E2E stage2가 88ms인 격차로 병목이 softmax·전송·CCL임을 특정했고, GPU
argmax 압축 전송으로 stage2를 348→98ms로 줄였다. **아키텍처(캐스케이드)로 배경 연산을
없애고, 계측으로 병목을 찾아 그 지점만 친 것**이 요지다." (상세 `docs/PERFORMANCE.md`.)

---

## 6. 면접 대비 — 예상 질문과 답변 요지

- **Q. 왜 2-스테이지인가? 단일 모델로 하면?**
  16K를 통째로 고해상도 세그멘테이션하는 것은 메모리·속도 모두 비현실적이다. M1로
  영역을 좁혀 M2를 ROI 타일에만 적용하면 배경 연산이 사라지고, 영역별 멀티헤드로 문맥에
  맞는 판단도 가능하다. 속도를 하이퍼파라미터가 아니라 **아키텍처로** 얻었다.

- **Q. 극단적 클래스 불균형은 어떻게 다뤘나?**
  세 겹으로: (1) **데이터** — DefectCropSampler로 결함 중심 크롭을 90% 공급, (2) **손실** —
  Dice/Tversky/OHEM으로 작은 전경·어려운 픽셀에 집중, `beta`로 미검 억제, (3) **negative** —
  GOOD 이미지를 배경 타깃으로 학습해 과검 억제.

- **Q. 과검(false positive)을 어떻게 줄였나?**
  GOOD 네거티브 학습 + **ROI 게이팅**(ROI 밖 검출을 마스크로 0) + `라벨 ROI` 출처로 배경
  억제를 M1 품질과 분리. 검사기에서 과검은 라인 정지 비용이라 우선순위가 높다.

- **Q. 미검(false negative)은?**
  Tversky `beta` 상향으로 FN을 벌하고, 애매하면 룰 엔진이 **RECHECK**로 보낸다(무판정 금지).
  검사기는 놓치느니 재검이 안전하다는 원칙.

- **Q. 결함이 여러 조각으로 쪼개지던 문제는?**
  ROI/타일/임계값 경계에서의 분절이 원인. `merge_instances`(union-find, gap 병합)로
  "1 결함 = 1 인스턴스"를 회복했다. 근본 원인을 blob 버그로 오인하지 않고 **경계 분절**로
  진단한 것이 포인트.

- **Q. 왜 어떤 판정은 딥러닝, 어떤 건 규칙인가?**
  결함 유무는 패턴 인식이라 세그멘테이션 모델, tab 결손/변형은 **형상 이상**이라 기하 규칙
  (면적·세장비·solidity)이 더 정확·안정·설명가능. 문제 성격에 맞는 도구를 골랐다.

- **Q. 성능은 어떻게 최적화했나?**
  단계별 프로파일러로 병목을 계측 → 후처리(전송·CCL)로 특정 → GPU argmax 압축 전송, TRT
  FP16, 패딩 제거로 1362→137ms. **측정 → 병목 특정 → 타격**의 반복.

---

## 부록: 관련 코드·문서 맵

| 주제 | 위치 |
|---|---|
| 2-스테이지 추론 파이프라인 | `cellseg/inference/pipeline.py` |
| Blob·인스턴스 병합 | `cellseg/inference/blob.py` |
| 구조 판정 | `cellseg/inference/structure.py` |
| 손실 결합 | `cellseg/training/losses.py` |
| 학습 루프(AMP) | `cellseg/training/trainer.py` |
| 결함 중심 샘플러 | `cellseg/data/sampler.py` |
| 학습 배치 빌더(M1/M2)·E2E 라우트 | `cellseg/service/workflow.py` |
| 학습 잡 매니저 | `cellseg/service/jobs.py` |
| ROI 템플릿·자동 정렬 | `cellseg/service/roi_template.py` |
| 파라미터 기본값 | `configs/system_default.yaml` |
| UI 워크플로 가이드 | `docs/WORKFLOW.md` |
| 성능 최적화 상세 | `docs/PERFORMANCE.md` |
| 개선 백로그(pending) | `docs/BACKLOG.md` |
