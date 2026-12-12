# ALK 비소세포폐암 가상 스크리닝 — 딥러닝 기말 프로젝트

ChEMBL 37 전체(2,897,819개)에서 출발해 **ALK 재배열 비소세포폐암**의 치료 후보를
딥러닝 모델로 좁혀 나간 과정과 그 계산 증거를 담았다.
최종 보고서는 **Solar Pro 4** 가 `skill/screening-report/SKILL.md` 를 읽고 작성한다.

```
experiment/   계산 증거 — 단계별 수, ID별 입력·예측·판정, 그림 원자료, 실패 기록
skill/        재생 지침 — SKILL.md (검산 규칙·중단 조건·분량 예산·문체 규칙)
report/       최종 보고서 final.docx 와 조판 코드
code/         00~11 단계 계산 코드
data/         입력 데이터와 원응답 캐시
```

## 한눈에 보는 결과

| 단계 | 방법 | 남은 후보 |
|---|---|---|
| ChEMBL 37 배포 파일 | — | 2,897,819 |
| 고정 해시 표본 | `sha256("w13:"+id)` 오름차순 | 20,000 |
| Ro5 위반 ≤ 1 | RDKit 기술자 | 17,278 |
| 골격별 대표 (≤ 3) | Bemis–Murcko | 15,980 |
| 예측 logS ≥ −4 | MLP 회귀 | 5,049 |
| 예측 pIC50 ≥ 7.0 | D-MPNN 앙상블 | `experiment/key_numbers.json` 참조 |
| ADMET 관문 9개 통과 | ADMET-AI | 〃 |

정확한 수는 항상 `experiment/key_numbers.json` 이 기준이다.

### 강의 배포본 재현 검산

같은 규칙(`sha256("w13:"+chembl_id)` 상위 512개, 골격당 1개)으로 돌리면
배포본의 **512 → 453 → 442** 와 대표 ID 3개
(`CHEMBL496737`, `CHEMBL5289226`, `CHEMBL1989550`)가 그대로 나온다.
결과는 `experiment/screen_meta.json > 재현_런 > 일치` 에 기록된다.

## 쓴 모델과 선정 이유

| 모델 | 종류 | 역할 | 왜 이걸 썼나 |
|---|---|---|---|
| RDKit 규칙 (Ro5, Bemis–Murcko) | 규칙 | 290만 → 2만 축소 | 가장 싸다. 딥러닝을 돌릴 만큼만 남긴다 |
| MLP 회귀 (scikit-learn) | 얕은 신경망 | 용해도 거르기 | 수만 건을 수 초에 처리해야 하는 단계 |
| D-MPNN 앙상블 (Chemprop) | 그래프 신경망 | ALK 활성 예측 | 정밀도가 필요한 단계. seed 3개 평균 |
| ADMET-AI | 사전학습 다중작업 | 안전 관문 41개 | 직접 학습하면 데이터·시간이 모자란다 |
| Open3DAlign (RDKit) | 3D 정렬 | 도킹 대체 | GNINA 는 Docker(22 GB)+GPU 필요, 환경에 없음 |
| REINVENT4 생성 RNN | 생성 모델 | 탐색 공간 확장 | ChEMBL 밖의 새 구조를 만들어 같은 관문에 넣는다 |

계산 환경은 **GPU 없는 CPU 2스레드**다. 모델 선택은 모두 이 제약을 전제로 했고,
그 이유를 각 단계의 `*_meta.json` 에 적어 두었다.

## 다시 돌리는 법

```bash
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
# REINVENT4 는 별도 설치: https://github.com/MolecularAI/REINVENT4

.\.venv\Scripts\python run_all.py          # 00~11 계산 전부
copy .env.example .env                      # UPSTAGE_API_KEY 를 채운다
.\.venv\Scripts\python report\build_report.py   # Solar Pro 4 가 보고서 작성 → report/final.docx
```

`code/02_screen_chembl.py` 는 ChEMBL 37 배포 파일(약 293 MB)을 `data/raw/` 에서 찾는다.
없으면 아래에서 받아 같은 경로에 둔다.

```
https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/chembl_37_chemreps.txt.gz
```

## 보고서 문장을 고치고 싶을 때

본문을 직접 고치지 않는다. `skill/screening-report/SKILL.md` 의 규칙을 고치고
새 세션에서 다시 생성한다. 그래야 다음 재생성에서도 같은 문장 규칙이 유지된다.

## 주의

이 저장소의 모든 활성·용해도·독성 값은 **모델 예측값**이며 실험 측정값이 아니다.
후보 목록은 "실험으로 확인해 볼 만한 순서"이지 약효의 증거가 아니다.
