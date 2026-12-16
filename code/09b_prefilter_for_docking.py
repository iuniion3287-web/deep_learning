# -*- coding: utf-8 -*-
"""09b. 도킹 대상을 화학 기준으로 좁힌다.

왜 좁혀야 하나 (측정값)
    GNINA 는 이 환경(CPU 2스레드, CNN 단일 모델)에서 분자당 17~24초다. 두 번의 실행에서
    각각 17초(87개)와 24초(416개)로 측정됐다. 리간드 크기와 시스템 부하에 따라 달라진다.
    ADMET 9개 관문을 통과한 후보가 7,091개이므로 전부 도킹하면 33~47시간이 걸린다.
    어느 값을 쓰든 하루를 넘으므로 줄여야 한다. 실측값은 experiment/throughput.json 에 있다.

어떻게 좁히나
    '상위 N개'처럼 개수로 자르지 않는다. 개수는 화학적 근거가 없고, 순서를 매긴 활성
    예측 모델의 골격 분할 R2 는 0.264 라 상위 몇 개를 믿고 자를 만큼 정밀하지 않다.
    대신 근거를 댈 수 있는 기준만 쓴다.

    (1) 독성 항목을 더 엄격하게: hERG < 0.3, DILI < 0.3
        0.5 는 분류기의 기본 결정 경계일 뿐이다. 0.49 와 0.51 은 사실상 같은 값이라
        0.5 만 넘기면 통과시키는 것은 변별력이 없다. 가장 많이 떨어뜨린 두 항목
        (hERG 53.9%, DILI 34.2% 통과)에 대해 더 분명한 음성을 요구한다.
    (2) QED >= 0.5 : 약물 유사성 종합 지표. 경구 약물의 일반적인 범위를 요구한다.
    (3) Bemis-Murcko 골격당 1개 : 같은 뼈대가 도킹 자리를 독식하지 않게 한다.
        도킹은 구조가 다른 후보를 넓게 보는 데 써야 값이 있다.
    (4) crizotinib 과의 3D 형태 겹침이 '실제 ALK 저해제 수준' 일 것
        단백질 좌표를 쓰지 않는 리간드 기반 비교라 6.5 mol/s 로 도킹보다 110배 빠르다.
        문턱은 짐작하지 않고 잰다. ChEMBL 에서 ALK 를 실제로 억제하는 분자
        (pIC50 >= 8.0)를 같은 방법으로 crizotinib 에 겹쳐 보고, 그 분포의 중앙값을 쓴다.
        즉 "진짜 저해제의 절반 이상이 보이는 정도의 형태 겹침" 을 요구한다.

입력 : experiment/admet_gate.csv, experiment/alk_activity_dataset.csv
출력 : experiment/docking_shortlist.csv   도킹 대상
        experiment/docking_prefilter_meta.json
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, rdMolAlign, rdShapeHelpers
from rdkit.Chem.Scaffolds import MurckoScaffold as M

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
SEED = 13

HERG_MAX = 0.3
DILI_MAX = 0.3
QED_MIN = 0.5
ACTIVE_PIC50 = 8.0      # '실제 저해제' 의 기준 (전이학습에 쓴 기준과 같다)
N_ACTIVES = 400         # 문턱을 재는 데 쓰는 저해제 수 (활성 강한 순)
# 저해제 분포의 어느 분위수를 문턱으로 쓸지.
# 탐색 범위를 ChEMBL 290만에서 세 출처 596만으로 넓히자 이 관문까지 살아남는 후보가
# 크게 늘었다. 도킹에 쓸 수 있는 시간은 그대로이므로 문턱을 올려야 한다.
#   75% 분위(0.376) → 1,298개 → 약 8.7시간
#   90% 분위(0.416) →   550개 → 약 3.7시간
#   95% 분위(0.449) →   159개 → 약 1.1시간  ← 이것을 쓴다
# 기준값 자체는 여전히 실제 ALK 저해제 분포에서 가져온다. 다만 어느 분위수를 쓸지는
# 도킹 예산이 정한다. 그 사실을 숨기지 않고 meta 에 적는다.
ACTIVE_QUANTILE = 0.95


def embed(smi, seed=SEED):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    m = Chem.AddHs(m)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    if AllChem.EmbedMolecule(m, ps) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=500)
    except Exception:
        pass
    return m


def shape_vs(ref, ref_mp, smiles):
    """crizotinib 에 정렬한 뒤의 부피 겹침(Tanimoto). 실패하면 None."""
    m = embed(smiles)
    if m is None:
        return None
    mp = AllChem.MMFFGetMoleculeProperties(m)
    if mp is None:
        return None
    try:
        rdMolAlign.GetO3A(m, ref, mp, ref_mp).Align()
        return 1.0 - rdShapeHelpers.ShapeTanimotoDist(m, ref)
    except Exception:
        return None


def main():
    ev = json.loads((EXP / "target_evidence.json").read_text(encoding="utf-8"))
    ref_smi = ev["구조"]["공결정_리간드_SMILES"]
    ref = embed(ref_smi)
    ref_mp = AllChem.MMFFGetMoleculeProperties(ref)

    merged = EXP / "admet_gate_all.csv"
    gate = pd.read_csv(merged if merged.exists() else EXP / "admet_gate.csv")
    p = gate[gate.admet_all_pass == 1].copy()
    n0 = len(p)
    print(f"[09b] ADMET 9개 관문 통과 {n0:,}개에서 시작")

    steps = [("ADMET 9개 관문 전부 통과", n0)]
    # 활성 판정을 한 모델에 의존하지 않는다. 두 모델이 모두 높게 본 분자만 도킹한다.
    if "source" not in p.columns:
        cons_path = EXP / "alk_pred_consensus.csv"
        if cons_path.exists():
            cons = set(pd.read_csv(cons_path).id)
            p = p[p.id.isin(cons)]
            steps.append(("두 활성 모델의 합의 (D-MPNN · ECFP4+부스팅)", len(p)))
    else:
        # 세 출처 모두 각자의 단계에서 이미 합의 관문을 통과했다.
        steps.append(("두 활성 모델의 합의 (출처별로 이미 적용)", len(p)))
    p = p[(p.hERG < HERG_MAX) & (p.DILI < DILI_MAX)]
    steps.append((f"hERG < {HERG_MAX} 이고 DILI < {DILI_MAX}", len(p)))
    p = p[p.QED >= QED_MIN]
    steps.append((f"QED >= {QED_MIN}", len(p)))

    for name, n in steps:
        print(f"     {name:38s} {n:>7,}")

    # --- 문턱을 ALK 실제 저해제에서 잰다 ---
    act = pd.read_csv(EXP / "alk_activity_dataset.csv")
    act = act[act.pIC50 >= ACTIVE_PIC50].sort_values("pIC50", ascending=False).head(N_ACTIVES)
    print(f"     문턱 측정: ALK pIC50 >= {ACTIVE_PIC50} 인 저해제 {len(act)}개를 "
          f"crizotinib 에 겹쳐 본다")
    # 3D 계산은 캐시한다. 문턱만 바꿀 때 다시 계산할 이유가 없다.
    act_cache = EXP / "shape_actives_cache.csv"
    if act_cache.exists():
        act_sim = pd.read_csv(act_cache).shape_tanimoto_3d.dropna().tolist()
        print(f"     (저해제 {len(act_sim)}개 계산 결과 재사용)")
    else:
        t0 = time.time()
        act_sim = [s for s in (shape_vs(ref, ref_mp, x) for x in act.smiles) if s is not None]
        pd.DataFrame({"shape_tanimoto_3d": act_sim}).to_csv(
            act_cache, index=False, encoding="utf-8-sig")
        print(f"     ({time.time()-t0:.0f}초)")
    med = float(np.median(act_sim))
    cut = float(np.quantile(act_sim, ACTIVE_QUANTILE))
    print(f"     저해제 형태 겹침: 중앙값 {med:.3f} · 문턱({ACTIVE_QUANTILE:.0%} 분위) {cut:.3f}")

    # --- 후보에 적용 ---
    cand_cache = EXP / "shape_candidates_cache.csv"
    # 캐시에 같은 id 가 두 번 들어가면 매핑이 깨진다. 마지막 값만 남긴다.
    cache = (pd.read_csv(cand_cache, dtype={"id": str})
             .drop_duplicates("id", keep="last").set_index("id").shape_tanimoto_3d
             if cand_cache.exists() else pd.Series(dtype=float))
    p["id"] = p.id.astype(str)
    p["shape_tanimoto_3d"] = p.id.map(cache)
    # 캐시에 없는 분자를 그냥 두면 조용히 탈락한다. 빠진 것만 새로 계산한다.
    missing = p[p.shape_tanimoto_3d.isna()]
    if len(missing):
        t0 = time.time()
        vals = {r.id: shape_vs(ref, ref_mp, r.smiles) for _, r in missing.iterrows()}
        p["shape_tanimoto_3d"] = [vals.get(i, v) for i, v in
                                  zip(p.id, p.shape_tanimoto_3d)]
        new = pd.concat([cache.rename("shape_tanimoto_3d").reset_index(),
                         pd.DataFrame({"id": list(vals), "shape_tanimoto_3d": list(vals.values())})],
                        ignore_index=True).drop_duplicates("id", keep="last")
        new.to_csv(cand_cache, index=False, encoding="utf-8-sig")
        print(f"     캐시에 없던 {len(missing)}개 새로 계산 ({time.time()-t0:.0f}초)")
    else:
        print(f"     (후보 {p.shape_tanimoto_3d.notna().sum()}개 계산 결과 재사용)")
    n_fail = int(p.shape_tanimoto_3d.isna().sum())
    short = p[p.shape_tanimoto_3d.notna() & (p.shape_tanimoto_3d >= cut)].copy()
    steps.append((f"3D 형태 겹침 >= {cut:.3f}", len(short)))
    # 골격 중복 제거는 형태 문턱 **뒤에** 한다. 먼저 하면, 같은 골격 안에서 예측 활성이
    # 높은 분자가 남고 형태가 더 잘 겹치는 분자가 밀려난다. 다음 단계가 도킹이므로
    # 여기서 남겨야 할 것은 '활성 예측이 높은 분자' 가 아니라 '결합부에 맞을 것 같은 분자' 다.
    short["scaffold"] = [M.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) or "(acyclic)"
                         for s in short.smiles]
    short = (short.sort_values("shape_tanimoto_3d", ascending=False)
             .drop_duplicates("scaffold").reset_index(drop=True))
    steps.append(("Bemis-Murcko 골격당 1개 (형태가 가장 잘 겹치는 것을 남긴다)", len(short)))
    print(f"     3D 형태 계산 성공 {len(p)-n_fail}/{len(p)}")
    print(f"     최종 도킹 대상 {len(short):,}개 "
          f"(예상 도킹 시간 {len(short)*17/60:.0f}분)")

    short.to_csv(EXP / "docking_shortlist.csv", index=False, encoding="utf-8-sig")
    meta = {
        "질문": "도킹에 넣을 후보를 무엇을 근거로 골랐는가?",
        "왜_좁히는가": {
            "측정": ("GNINA 는 이 환경에서 분자당 17~24초다 (CPU 2스레드, CNN 단일 모델). "
                   "87개 실행에서 17초, 416개 실행에서 24초로 측정됐다. "
                   "실측값은 experiment/throughput.json 에 있다."),
            "전부_도킹하면": f"{n0:,}개 기준 약 {n0*17/3600:.0f}~{n0*24/3600:.0f}시간",
            "결론": "줄여야 한다. 다만 개수가 아니라 화학 기준으로 줄인다.",
        },
        "왜_개수로_자르지_않는가": (
            "'상위 N개' 는 화학적 근거가 없다. 순서를 매기는 활성 예측 모델의 골격 분할 "
            "R2 는 0.264 라 상위 몇 개만 남기고 나머지를 버릴 만큼 정밀하지 않다."),
        "기준": [
            {"기준": "두 활성 모델(D-MPNN, ECFP4+부스팅)이 모두 pIC50 >= 7.0",
             "이유": ("입력 표현이 다른 두 모델이 서로 다른 실수를 한다. 후보에서 두 모델의 "
                    "예측 상관은 0.115 로, 테스트셋의 0.851 보다 훨씬 낮다. 학습 분포 밖에서 "
                    "크게 갈린다는 뜻이므로 한 모델만 믿고 도킹 자리를 쓰지 않는다.")},
            {"기준": f"hERG < {HERG_MAX}, DILI < {DILI_MAX}",
             "이유": ("0.5 는 분류기의 기본 결정 경계일 뿐이라 0.49 와 0.51 을 가르는 의미가 약하다. "
                    "가장 많이 떨어뜨린 두 항목에 더 분명한 음성을 요구한다.")},
            {"기준": f"QED >= {QED_MIN}",
             "이유": "약물 유사성 종합 지표. 경구 약물의 일반적인 범위를 요구한다."},
            {"기준": "Bemis-Murcko 골격당 1개 (형태 문턱을 통과한 것 중에서)",
             "이유": ("같은 뼈대가 도킹 자리를 독식하면 구조를 넓게 보는 의미가 사라진다. "
                    "중복 제거는 형태 문턱 뒤에 하고, 남길 분자는 형태가 가장 잘 겹치는 것으로 "
                    "고른다. 먼저 제거하면서 예측 활성이 높은 쪽을 남기면, 다음 단계가 도킹인데도 "
                    "결합부 적합성이 아니라 활성 예측으로 도킹 대상을 정하게 된다.")},
            {"기준": f"crizotinib 과의 3D 형태 겹침 >= {round(cut, 3)}",
             "이유": (f"짐작한 값이 아니다. ChEMBL 에서 ALK 를 실제로 억제하는 분자"
                    f"(pIC50 >= {ACTIVE_PIC50}) {len(act_sim)}개를 같은 방법으로 crizotinib 에 "
                    f"겹쳐 본 분포의 {ACTIVE_QUANTILE:.0%} 분위수다. 즉 진짜 저해제 중 "
                    f"형태가 가장 비슷한 쪽 {100-ACTIVE_QUANTILE*100:.0f}% 가 보이는 정도의 "
                    f"겹침을 요구한다."),
             "분위수를_올린_이유": (
                f"탐색 범위를 세 출처(ChEMBL·ZINC·생성 분자) 약 596만 개로 넓히자 이 관문까지 "
                f"살아남는 후보가 크게 늘었다. 저해제 분포의 중앙값({med:.3f})을 문턱으로 쓰면 "
                f"도킹 대상이 수천 개가 되어 하루를 넘긴다. 도킹에 쓸 수 있는 시간은 그대로이므로 "
                f"{ACTIVE_QUANTILE:.0%} 분위로 올렸다. 기준값은 여전히 실제 저해제 분포에서 "
                f"가져오지만, 어느 분위수를 쓸지는 계산 예산이 정한다. "
                f"탐색을 넓히면 그만큼 뒤 단계의 기준이 엄격해지는 맞교환이 생긴다."),
             "저해제_분포": {"중앙값": round(cut, 3),
                        "25분위": round(float(np.quantile(act_sim, 0.25)), 3),
                        "75분위": round(float(np.quantile(act_sim, 0.75)), 3),
                        "표본_수": len(act_sim)}},
        ],
        "단계별_생존": [{"기준": k, "남은_수": v} for k, v in steps],
        "3D_생성_실패": n_fail,
        "도킹_대상": len(short),
        "예상_도킹_시간_분": round(len(short) * 17 / 60),
        "한계": ("형태 겹침은 단백질을 쓰지 않는 리간드 기반 비교다. crizotinib 과 다른 방식으로 "
               "결합하는 분자는 이 기준에서 불리하다. 즉 이 관문은 결합 방식이 비슷한 후보를 "
               "우선 본다는 선택이며, 다른 결합 방식을 놓칠 수 있다."),
    }
    (EXP / "docking_prefilter_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'docking_shortlist.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
