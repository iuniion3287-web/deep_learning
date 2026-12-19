# ALK 비소세포폐암 가상 스크리닝 — 딥러닝 기말 프로젝트

ChEMBL 37 전체(2,897,819개)에서 출발해 **ALK 재배열 비소세포폐암**의 치료 후보를
딥러닝 모델과 도킹으로 좁혀 나간 과정과 그 계산 증거를 담았다.
최종 보고서는 **Solar Pro 4** 가 `skill/screening-report/SKILL.md` 를 읽고 작성한다.

```
experiment/   계산 증거 — 단계별 수, ID별 입력·예측·판정, 그림 원자료, 실패 기록
skill/        재생 지침 — SKILL.md(검산 규칙·중단 조건·분량 예산·문체 규칙), DATA_MAP.md(자료 사전)
report/       최종 보고서 final.pdf (바탕화면에 딥러닝_보고서.pdf 로도 복사) 와 생성·조판 코드
code/         00~27 단계 계산 코드
data/         입력 데이터와 원응답 캐시
```

## 타겟

| 항목 | 내용 |
|---|---|
| 질병 | 비소세포폐암(MONDO_0005233), ALK 유전자 재배열 하위유형 |
| 타겟 | ALK 수용체 티로신 키나아제 (UniProt Q9UM73, ChEMBL4247) |
| 구조 | PDB 2XP2 — crizotinib 공결정, wild type. 도킹 상자를 실제 결합부에 맞추고 같은 리간드를 재도킹해 설정을 검증한다 |

근거 수집: `code/00_target_evidence.py` → `experiment/target_evidence.json`

## 후보가 줄어든 과정

**290만 개 전부를 파싱해 규칙을 적용했다(표본이 아니다).**
정확한 수와 기준은 `experiment/key_numbers.json` 과 각 단계의 `*_meta.json` 이 기준이다.

| 단계 | 방법 | 남은 후보 |
|---|---|---|
| ChEMBL 37 배포 파일 전체 행 | — | 2,897,819 |
| RDKit 파싱 성공 | RDKit | 2,897,804 |
| Lipinski 위반 ≤ 1 | RDKit 기술자 | 2,502,041 |
| 예측 logS ≥ −4.0 | 용해도 MLP | 851,531 |
| 예측 pIC50 ≥ 7.0 | D-MPNN 3-seed 앙상블 | 145,730 |
| 신뢰도 관문 + 골격별 대표 | seed 표준편차·학습 범위 | 92,816 |
| 두 활성 모델 합의 | D-MPNN + ECFP4·부스팅 | 22,487 |
| ADMET 9개 관문 전부 통과 | ADMET-AI (세 출처 합) | 23,194 |
| 도킹 전 화학 관문 | hERG·DILI·QED·골격·3D 형태 | 251 |
| 도킹 관문 통과 | GNINA | 59 |
| 최종 보고 후보 | | 10 |

탐색 범위는 출처 셋을 같은 관문에 태워 넓혔다(합쳐 약 596만 개):
ChEMBL 37(논문 보고 분자) · ZINC20(구매 가능한 카탈로그, 3,009,025개) · REINVENT4 생성(전이학습·강화학습).

### 강의 배포본 재현 검산

같은 규칙(`sha256("w13:"+chembl_id)` 상위 512개, 골격당 1개)으로 돌리면 배포본의
**512 → 453 → 442** 와 대표 ID 3개(`CHEMBL496737`, `CHEMBL5289226`, `CHEMBL1989550`)가
그대로 나온다. 결과는 `experiment/screen_meta.json > 재현_런 > 일치` 에 기록된다.

## 쓴 모델 8종과 선정 이유

싼 계산을 앞에, 비싼 계산을 뒤에 둔다. 근거는 실측 처리량(`experiment/throughput.json`)이다.

| 모델 | 역할 | 왜 이 자리인가 |
|---|---|---|
| RDKit 규칙 (Ro5, Bemis–Murcko) | 거르개 | 가장 싸다(초당 약 1,300분자). 290만 개 전체에 적용 |
| 용해도 MLP (PyTorch, ESOL 학습) | 거르개 | 행렬 연산이라 수백만 개를 수 분에 처리 |
| D-MPNN 앙상블 (Chemprop 2.3.1, 3 seed) | 판정자 | 활성 예측. seed 간 표준편차를 신뢰도 관문에 쓴다 |
| ECFP4 + HistGradientBoosting | 판정자(두 번째 의견) | 입력 표현이 달라 틀리는 분자가 다르다. 둘의 합의를 요구 |
| ADMET-AI 2.0.1 (TDC 41 엔드포인트) | 거르개 | 직접 학습하면 데이터·시간이 모자란다. 후보 전부에 적용 |
| Open3DAlign 3D 형태 겹침 | 거르개 | crizotinib 과의 형태 유사도. 도킹 전 대상을 화학 기준으로 줄인다 |
| REINVENT4 4.9.34 | 탐색 확장 | 전이학습(모방)과 강화학습(점수 함수로 탐색)으로 ChEMBL 밖 구조 생성 |
| GNINA v1.0.1 (Vina 점수 + 3D CNN) | 판정자 | 결합 강도. 분자당 17~24초라 앞에서 대상을 줄인 뒤 적용 |

### 계산 환경과 제약

CPU 전용(논리 코어 4개, torch 2스레드), **GPU 없음**, RAM 7.7 GB. 모델 선택은 이 제약을 전제로 했다.

- ADMET-AI 는 후보 92,816개를 전부 돌려도 약 37분이라 자르지 않고 전부 적용했다.
- GNINA 는 분자당 17~24초라 ADMET 통과분을 전부 돌리면 하루를 넘는다. 그래서 개수로 자르지 않고
  화학 기준(hERG·DILI·QED·골격당 1개·3D 형태 문턱)으로 251개까지 줄였다.
  3D 형태 문턱은 실제 ALK 저해제(pIC50 ≥ 8.0) 399개 분포의 95분위수다.
- GNINA 는 Docker 이미지(`gnina/gnina` v1.0.1)로 실행하고, CNN 은 단일 모델(`crossdock_default2018`)로 바꿔 시간을 약 5배 줄였다.
- 긴 계산은 메모리가 작아 `--minutes` 로 쪼개 이어서 돌린다.

## 다시 돌리는 법

```bash
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
# REINVENT4 는 별도 설치: https://github.com/MolecularAI/REINVENT4
# GNINA: docker pull gnina/gnina:v1.0.1

.\.venv\Scripts\python run_all.py          # 00~27 계산 전부 (수 시간, 도킹은 Docker 필요)
copy .env.example .env                      # UPSTAGE_API_KEY 를 채운다
.\.venv\Scripts\python report\build_report.py   # Solar Pro 4 가 보고서 작성 → report/final.pdf (+ 바탕화면 딥러닝_보고서.pdf)
```

보고서만 다시 만들려면 `experiment/` 결과와 `UPSTAGE_API_KEY` 만 있으면 된다(`report/build_report.py`).
`code/02_screen_chembl.py` 와 `02b` 는 ChEMBL 37 배포 파일(약 293 MB)을 `data/raw/` 에서 찾는다.
없으면 아래에서 받아 같은 경로에 둔다.

```
https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_chemreps.txt.gz
```

용량이 커서 저장소에 넣지 않은 중간 파일(`experiment/full_screen/`, `solubility_full.csv` 등)은
`run_all.py` 가 다시 만든다.

## 보고서 문장을 고치고 싶을 때

본문을 직접 고치지 않는다. `skill/screening-report/SKILL.md` 의 규칙을 고치고
새 세션에서 다시 생성한다. 그래야 다음 재생성에서도 같은 문장 규칙이 유지된다.
OpenCode 에서는 `/skills` 에서 `screening-report` 가 보이는지 확인한 뒤 Solar Pro 4 로 실행한다.

## 주의

이 저장소의 모든 활성·용해도·독성·도킹 값은 **모델 예측값**이며 실험 측정값이 아니다.
후보 목록은 "실험으로 확인해 볼 만한 순서"이지 약효의 증거가 아니다.
최종 후보 10개 중 9개는 REINVENT 강화학습으로 생성한 분자이고, 후보끼리의 평균 Tanimoto(ECFP4)는 0.38이다
(`experiment/docking_by_source.json`). 알려진 ALK 저해제와의 구조 유사도는 계산하지 않았다.
