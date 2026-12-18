# 자료 지도 — 어떤 파일에 무슨 수가 들어 있나

SKILL.md 가 보고서를 쓸 때 참조하는 파일 목록이다. **여기 없는 값은 보고서에 쓰지 않는다.**
모든 경로는 저장소 루트 기준이다.

---

## 1. 계산 코드 (`code/`)

| 파일 | 하는 일 | 주요 산출물 |
|---|---|---|
| `00_target_evidence.py` | Open Targets·UniProt·RCSB PDB·ChEMBL 에서 근거 수집 | `experiment/target_evidence.json` |
| `01_fetch_alk_activity.py` | ChEMBL ALK(CHEMBL4247) IC50 수집·정제 | `experiment/alk_activity_dataset.csv`, `alk_activity_summary.json` |
| `02_screen_chembl.py` | ChEMBL 37 전체 → 해시 표본 → Ro5 → 골격별 대표 | `experiment/audit.csv`, `counts.csv`, `screen_meta.json` |
| `03_alk_gnn_train.py` | D-MPNN 앙상블 학습, 골격/무작위 분할 비교 | `experiment/alk_gnn_metrics.json`, `models/*.ckpt` |
| `04_solubility_mlp.py` | ESOL 로 MLP 학습 → 후보 logS 예측 | `experiment/solubility.csv`, `solubility_metrics.json` |
| `05_predict_candidates.py` | 용해도 통과 후보에 활성 앙상블 적용 | `experiment/alk_pred_candidates.csv`, `alk_pred_meta.json` |
| `06_admet.py` | ADMET-AI 로 안전 관문 통과 판정 | `experiment/admet_gate.csv`, `admet_meta.json` |
| `07_reinvent_expand.py` | REINVENT4 사전학습 샘플링 + ALK 전이학습 | `experiment/reinvent/*_novel.csv`, `reinvent_generation_meta.json` |
| `08_generated_screen.py` | 생성 분자에 동일 관문 적용 | `experiment/generated_screen.csv`, `generated_screen_meta.json` |
| `09_shape_similarity.py` | crizotinib 과 3D 형태 겹침 (도킹 전 거르개·보조 지표) | `experiment/shape_similarity.csv`, `shape_meta.json` |
| `10_final_selection.py` | 최종 후보 선정 + 검산표 | `experiment/final_candidates.csv`, `key_numbers.json` |
| `11_figures.py` | 그림 생성 | `experiment/figures/*.png`, `figure_index.json` |
| `12_prepare_docking.py`, `13_docking_gnina.py` | 수용체·리간드 준비, GNINA 도킹(Docker) | `experiment/docking/`, `docking_meta.json` |
| `14_ranking_metrics.py`, `15_generated_admet_dock.py` | 활성 모델 순위 성능, 생성 분자의 ADMET·도킹 | `alk_gnn_ranking_metrics.json`, `generated_admet_dock_meta.json` |
| `02b`·`04b`·`05b`·`06` | 전체 290만 개 파싱·용해도·활성 예측·ADMET | `full_screen_meta.json`, `solubility_full_meta.json`, `alk_pred_meta.json` |
| `16_structure_features.py`, `17`·`18` | 부분구조 검증, 신뢰도 표본, 실측 처리량 | `structure_features.json`, `confidence_sample.csv`, `throughput.json` |
| `19`·`20` | 두 번째 활성 모델(ECFP4+부스팅)과 합의 관문 | `second_model_metrics.json`, `consensus_meta.json` |
| `21`·`22` | ChEMBL 밖 ZINC20 라이브러리 수집·스크리닝 | `zinc_screen_meta.json`, `zinc_activity_meta.json` |
| `23`·`24`·`25` | REINVENT 강화학습, 생성 분자 스크리닝, 세 출처 통합 | `reinvent_rl_meta.json`, `rl_screen_meta.json`, `merged_sources_meta.json` |
| `26_docking_by_source.py` | 도킹 결과·최종 후보를 출처별로 요약 | `experiment/docking_by_source.json` |

전 과정 재실행: `python run_all.py`

---

## 2. 계산 증거 (`experiment/`)

### 검산용 — 보고서를 쓰기 전에 먼저 읽는다
- **`key_numbers.json`** — 단계별 후보 수, 최종 후보 ID, 강의 배포본 재현 검산 결과, 모델 성능 요약.
  `최종_선정_규칙` 에 최종 후보를 고른 규칙이 적혀 있다.

### 표 원자료 (CSV)
| 파일 | 행의 뜻 | 주요 열 |
|---|---|---|
| `audit.csv` | ChEMBL 표본 후보 1개 | `id, smiles, MW, cLogP, HBD, HBA, violations, scaffold, scaffold_rank, status` |
| `counts.csv` | 단계 1개 | `stage, n` |
| `alk_activity_dataset.csv` | 학습용 ALK 분자 1개 | `chembl_id, smiles, pIC50, n_measurements, spread_log` |
| `alk_gnn_test_predictions.csv` | 테스트셋 분자 1개 | `chembl_id, smiles, pIC50_true, pIC50_pred_ensemble` |
| `solubility_test_predictions.csv` | ESOL 평가셋 분자 1개 | `compound_id, logS_true, logS_pred` |
| `solubility.csv` | 골격별 대표 후보 1개 | `id, smiles, pred_logS, keep_logS_ge_neg4` |
| `alk_pred_candidates.csv` | 용해도 통과 후보 1개 | `id, smiles, pred_logS, pIC50_pred, pIC50_sd, keep_pIC50_ge_7` |
| `admet_predictions.csv` | ADMET 대상 후보 1개 | ADMET-AI 41개 엔드포인트 전체 |
| `admet_gate.csv` | ADMET 대상 후보 1개 | 관문 항목 + `pass_*`, `admet_pass_count`, `admet_all_pass` |
| `shape_similarity.csv` | 3D 계산 성공 후보 1개 | `O3A_score, shape_tanimoto_3d, morgan_tanimoto_2d` |
| `generated_screen.csv` | 생성 분자 1개 | `source(prior/focused), pass_ro5, pass_logS, pIC50_pred, pass_pIC50` |
| `final_candidates.csv` | 최종 후보 1개 | `rank, id, smiles, pIC50_pred, pred_logS, scaffold, admet_all_pass` |
| `final_candidates_generated.csv` | 생성 분자 최종 후보 1개 | `rank, source, smiles, pIC50_pred, pred_logS` |

### 설정·성능 (JSON) — 모델 이름, 버전, 임계값, 한계 문장이 들어 있다
`target_evidence.json` · `screen_meta.json` · `alk_activity_summary.json` ·
`alk_gnn_metrics.json` · `solubility_metrics.json` · `alk_pred_meta.json` ·
`admet_meta.json` · `shape_meta.json` · `reinvent_generation_meta.json` ·
`generated_screen_meta.json`

각 JSON 에는 `한계` 항목이 있다. 보고서 8절의 한계는 이 문장들을 근거로 쓴다.

### 그림 (`experiment/figures/`)
`figure_index.json` 에 그림별 `파일 / 제목 / 설명 / 원자료` 가 들어 있다.
보고서는 이 목록에 있는 그림만 쓴다.

---

## 3. 값을 읽는 법 (헷갈리기 쉬운 것)

- **pIC50** = −log₁₀(IC50[M]). **클수록** 낮은 농도에서 억제 → 활성이 높은 방향.
  7.0 = IC50 100 nM, 8.0 = 10 nM.
- **logS** = log₁₀(mol/L). **클수록** 잘 녹는다. −4 보다 작으면 거의 녹지 않는다고 본다.
- **ADMET 엔드포인트의 '양성'은 항목마다 뜻이 다르다.**
  - 해로움(값↑ = 나쁨): `hERG`, `DILI`, `AMES`, `ClinTox`, `Carcinogens_Lagunin`
  - 이로움(값↑ = 좋음): `HIA_Hou`, `Bioavailability_Ma`
  - 경보(1 = 문제 구조 있음): `PAINS_alert`, `BRENK_alert`
  - 참고값: `QED` (0~1, 약물유사성, 클수록 유리)
- **`pIC50_sd`** 는 앙상블 seed 3개의 표준편차다. 크면 모델이 확신하지 못한다는 뜻이다.
- **`admet_all_pass = 0`** 인 최종 후보는 관문을 전부 통과하지 못했지만 수를 채우려고
  보충된 후보다. `key_numbers.json > 최종_선정_규칙` 을 함께 읽는다.

## 4. 쓰면 안 되는 표현

- "결합한다 / 효과가 있다 / 안전하다" → 전부 예측값이다. "예측 pIC50이 높다",
  "이 모델들이 위험 신호를 내지 않았다" 로 쓴다.
- 실험으로 검증했다는 뜻의 문장. 이 저장소에는 실험 데이터가 없다.
- 돌리지 않은 모델 이름(GNINA, AutoDock 등). 도킹은 수행하지 않았고 그 이유는
  `shape_meta.json > 도킹을_쓰지_않은_이유` 에 있다.

## 뒤늦게 추가된 파일 (반드시 읽을 것)

| 파일 | 무엇이 들어 있나 |
|---|---|
| `experiment/alk_gnn_ranking_metrics.json` | 활성 모델의 **순위 성능** — Spearman, ROC-AUC, 농축도. `농축도_최대_가능값`이 있다: 테스트 세트에 활성이 많으면 농축도에 천장이 생기므로, 이 값과 비교해야 한다. 1.46 배가 최대일 때 1.46 배는 완벽한 값이지 낮은 값이 아니다. 같은 파일의 `활성예측과_도킹의_일치도`는 활성 모델과 도킹이 같은 방향을 가리키는지를 담는다. |
| `experiment/docking_meta.json` | GNINA 도킹 설정과 **재도킹 검증 결과**. `재도킹_검증.최저_RMSD_A` 가 2.0 이하여야 도킹 점수를 해석할 수 있다. `crizotinib_affinity` 는 후보 점수를 비교할 기준선이다. |
| `experiment/generated_admet_dock_meta.json` | 생성 분자에 ChEMBL 후보와 **같은 관문**(ADMET 9개 + 도킹)을 적용한 결과. `도킹.일부만_도킹한_이유` 가 비어 있지 않으면 일부만 계산했다는 뜻이므로 그 사실을 적어야 한다. |
| `experiment/docking/docking_results_generated.csv` | 생성 분자 도킹 점수. ChEMBL 경로의 `docking_results.csv` 와 같은 수용체·상자·설정으로 계산했다. |

### 도킹 점수 읽는 법
- `affinity_kcal_per_mol` : **낮을수록** 결합이 강하다. 음수다.
- `CNNscore` : 0~1. 자세가 그럴듯한지에 대한 신경망 점수. **높을수록** 선호.
- `CNNaffinity` : 신경망이 예측한 결합 세기. **높을수록** 선호.
- affinity 와 CNN 점수는 **척도가 다르다. 더하거나 평균 내지 말 것.**

## 전체 데이터베이스 스크리닝 (후보를 줄인 실제 경로)

| 파일 | 무엇이 들어 있나 |
|---|---|
| `experiment/counts_full.csv` | ChEMBL 37 배포 파일 **전체**를 출발점으로 한 단계별 개수. 그림 1의 원자료다. |
| `experiment/full_screen_meta.json` | 전체 파싱과 Lipinski 적용 결과. 표본이 아니라 2,897,819개 전부를 파싱했다. |
| `experiment/solubility_full_meta.json` | Ro5 통과 분자 전체에 용해도 MLP 를 적용한 결과. 04단계에서 학습한 모델을 재학습 없이 그대로 썼다. |
| `experiment/alk_pred_meta.json` | 활성 예측 적용 결과와 **신뢰도 관문**. `신뢰도_관문` 안에 학습 범위 상한, seed 표준편차 상한, 각 기준으로 떨어뜨린 수, 그리고 그 기준을 정한 측정 근거가 있다. |

### 두 가지를 섞지 말 것
- **전체 스크리닝**(`counts_full.csv`, `full_screen_meta.json`)은 후보를 실제로 줄인 경로다.
- **재현 런**(`screen_meta.json > 재현_런`, 512 → 453 → 442)은 강의 배포본과 숫자가 맞는지
  확인한 **검증 절차**다. 후보를 고른 경로가 아니다. 보고서에서 둘의 역할을 구분해 쓴다.

### 신뢰도 관문을 읽는 법
학습 데이터의 pIC50 최대값은 10.0 이다. 모델이 그보다 큰 값을 내면 학습한 적 없는 영역을
추측한 것이다. pIC50 는 -log10(IC50[M]) 이라 14.9 는 IC50 10 fM 을 뜻하며 물리적으로 성립하지
않는다. 표본에서 재보니 이런 분자는 seed 3개의 표준편차 중앙값이 5.08 이었고 나머지는 0.33
이었다. 그래서 학습 범위 상한과 표준편차 상한을 함께 요구한다. 관문 통과는 "활성이 있다"가
아니라 "모델이 아는 영역 안에서 높게 보았다"는 뜻이다.

## 출처별 도킹 결과 (`experiment/docking_by_source.json`)

`docking_meta.json > 최저_affinity` 는 출처를 구분하지 않은 전체 최저값이다. ChEMBL·ZINC·REINVENT_RL 각각의 최고 affinity,
crizotinib 기준선보다 강한 분자의 수, 최종 후보 10개의 출처 구성은 이 파일에 있다. **'출처별 최고' 는 이 파일에서만 읽는다.**
`docking_meta.json > 결과 > 그동안_도킹한_분자_총수` 는 이전 관문의 분자를 포함한 누적 수이므로 보고서에 쓰지 않는다.

## 도킹 대상을 고른 근거

`experiment/docking_prefilter_meta.json` 에 기준 네 가지와 각각의 이유, 단계별 생존 수가 있다.

- `왜_좁히는가` : GNINA 실측 17~24초/분자. ADMET 통과분 23,194개를 전부 도킹하면 약 110~155시간.
- `왜_개수로_자르지_않는가` : 순서를 매기는 활성 모델의 골격 분할 R2 가 0.264 라
  상위 몇 개만 남길 만큼 정밀하지 않다.
- `기준` : hERG/DILI 강화, QED, 골격당 1개, crizotinib 과의 3D 형태 겹침.
  마지막 문턱은 **실제 ALK 저해제(pIC50 >= 8.0) 399개를 같은 방법으로 겹쳐 본 분포**에서
  가져왔다. `분위수를_올린_이유` 에 중앙값 대신 95분위를 쓴 이유(계산 시간)가 적혀 있다.
  이 사실을 숨기고 "데이터에서 정한 값" 이라고만 쓰면 안 된다.

### 각 모델의 실측 처리량 (자원 제약 서술에 쓸 것)

| 계산 | 처리량 | 후보 전체 환산 |
|---|---|---|
| RDKit 파싱 + 기술자 | 790 mol/s (1코어) | 290만 개 24분 (3프로세스) |
| 용해도 MLP | 행렬 연산 | 250만 개 2분 |
| D-MPNN 3-seed 앙상블 | 232 mol/s | 85만 개 61분 |
| ADMET-AI | 42 mol/s | 9.3만 개 약 37분 |
| 3D 형태 겹침 | 6.5 mol/s | 1,595개 75분 |
| **GNINA 도킹** | **0.04~0.06 mol/s (17~24초/개)** | **ADMET 통과 23,194개 110~155시간** |

싼 것을 앞에, 비싼 것을 뒤에 둔 근거가 이 표다. 보고서에서 "자원 제약" 을 말할 때는
막연히 쓰지 말고 이 숫자를 인용한다.

## 최종 후보의 구조를 설명할 때

`experiment/structure_features.json` 만 쓴다. SMILES 를 보고 고리 이름을 추측하면 틀린다.
실제로 1위 후보에 없는 '피라졸', 3위 후보에 없는 '피페라진·푸란' 을 쓴 적이 있다.

- `확인된_부분구조` : RDKit SMARTS 로 실제로 맞춰 본 결과다. 여기 있는 이름만 쓴다.
  목록에 없다는 것은 "확인하지 않았다" 는 뜻이지 "없다" 는 뜻이 아니므로, 없다고 단정하지도 않는다.
- `반응성_경고` : 관문을 통과했더라도 반드시 짚어야 하는 작용기다. 각 항목의 `뜻` 을 함께 쓴다.
  ADMET 모델이 걸러내지 못했다는 사실 자체가 모델의 한계를 보여 주는 결과이기도 하다.
- `골격(Bemis-Murcko)`, `고리_수`, `방향족_고리_수`, `회전가능결합`, `무거운_원자_수` 는
  후보끼리 구조를 비교할 때 쓴다.
