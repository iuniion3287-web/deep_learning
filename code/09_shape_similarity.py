"""
09_shape_similarity.py — 공결정 리간드(crizotinib)와의 3D 중첩도로 결합 가능성을 보조 판정한다.

입력 : experiment/target_evidence.json   PDB 2XP2 공결정 리간드 SMILES
        experiment/admet_gate.csv         06단계 ADMET 관문 통과 후보
출력 : experiment/shape_similarity.csv    후보별 중첩 점수
        experiment/shape_meta.json        방법·기준·한계

왜 도킹과 따로 이 방법도 쓰는가
        결합 근거의 본류는 13단계 GNINA 도킹이다(이 환경에서 실행했고 재도킹 검증도 통과했다).
        여기서 계산하는 3D 중첩은 도킹의 대체가 아니라 성격이 다른 두 번째 잣대다.
        도킹은 수용체 주머니에 넣어 점수를 매기는 반면, 이 방법은 단백질을 전혀 쓰지 않고
        2XP2 의 공결정 리간드 crizotinib 의 3D 형태와 얼마나 겹치는지만 본다.
        수용체 구조를 쓰지 않으므로 도킹과 오차의 원인이 겹치지 않는다. 두 지표가 함께
        높은 후보는 한쪽만 높은 후보보다 근거가 두텁다.

방법 : RDKit ETKDGv3 로 3D 좌표 생성 → MMFF94 최적화 → Open3DAlign(O3A)으로
        crizotinib 에 정렬 → (1) O3A 정렬 점수, (2) 정렬 후 부피 겹침(Tanimoto),
        (3) 2D Morgan(ECFP4) Tanimoto 를 함께 기록한다.

한계 : 단백질을 전혀 쓰지 않는 리간드 기반 비교다. 결합 자유에너지를 계산하지 않으며,
        crizotinib 과 다른 방식으로 결합하는 분자는 과소평가된다. 도킹과 함께 보는
        우선순위 보조 지표로 쓴다.
"""

import json
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pathlib import Path

import pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdMolAlign, rdShapeHelpers
from rdkit.Chem import rdFingerprintGenerator as rfg

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
SEED = 13
MAX_CANDIDATES = 120


def embed(mol, seed=SEED):
    """3D 좌표를 만들고 MMFF94 로 최적화한다. 실패하면 None."""
    m = Chem.AddHs(mol)
    ps = AllChem.ETKDGv3()
    ps.randomSeed = seed
    if AllChem.EmbedMolecule(m, ps) != 0:
        return None
    try:
        AllChem.MMFFOptimizeMolecule(m, maxIters=500)
    except Exception:
        return None
    return m


def main():
    ev = json.loads((EXP / "target_evidence.json").read_text(encoding="utf-8"))
    ref_smi = ev["구조"]["공결정_리간드_SMILES"]
    ref_name = ev["구조"]["공결정_리간드_이름"]
    print(f"[09] 기준 리간드: PDB {ev['구조']['PDB_ID']} / {ev['구조']['공결정_리간드_ID']}")
    print(f"     {ref_smi}")

    ref = embed(Chem.MolFromSmiles(ref_smi))
    if ref is None:
        sys.exit("기준 리간드 3D 좌표 생성 실패")
    ref_mp = AllChem.MMFFGetMoleculeProperties(ref)
    gen = rfg.GetMorganGenerator(radius=2, fpSize=2048)
    ref_fp = gen.GetFingerprint(Chem.RemoveHs(ref))

    gate = pd.read_csv(EXP / "admet_gate.csv")
    pool = gate[gate.admet_all_pass == 1].sort_values("pIC50_pred", ascending=False)
    if len(pool) == 0:
        pool = gate.sort_values(["admet_pass_count", "pIC50_pred"], ascending=False)
        print("  주의: ADMET 전 항목 통과 후보가 없어 통과 항목 수 기준 상위로 대체한다.")
    pool = pool.head(MAX_CANDIDATES).reset_index(drop=True)
    print(f"  대상 후보 {len(pool)}개")

    rows, fail = [], 0
    for _, r in pool.iterrows():
        m = Chem.MolFromSmiles(r.smiles)
        probe = embed(m)
        if probe is None:
            fail += 1
            continue
        try:
            mp = AllChem.MMFFGetMoleculeProperties(probe)
            o3a = rdMolAlign.GetO3A(probe, ref, mp, ref_mp)
            score = o3a.Align()  # 정렬 후 RMSD 가 아니라 O3A 점수를 쓰기 위해 Score() 사용
            o3a_score = o3a.Score()
            # 정렬된 상태에서 부피 겹침 (0에 가까울수록 많이 겹친다 → 1-값으로 뒤집는다)
            protrude = rdShapeHelpers.ShapeProtrudeDist(probe, ref)
            tanimoto3d = 1.0 - rdShapeHelpers.ShapeTanimotoDist(probe, ref)
        except Exception:
            fail += 1
            continue
        fp2d = gen.GetFingerprint(Chem.RemoveHs(probe))
        rows.append({
            "id": r.id, "smiles": r.smiles,
            "pIC50_pred": r.pIC50_pred, "pred_logS": r.pred_logS,
            "O3A_score": round(float(o3a_score), 2),
            "shape_tanimoto_3d": round(float(tanimoto3d), 4),
            "protrude_dist": round(float(protrude), 4),
            "morgan_tanimoto_2d": round(float(DataStructs.TanimotoSimilarity(ref_fp, fp2d)), 4),
            "align_rmsd": round(float(score), 3),
        })

    df = pd.DataFrame(rows).sort_values("shape_tanimoto_3d", ascending=False)
    df.to_csv(EXP / "shape_similarity.csv", index=False, encoding="utf-8-sig")
    print(f"  성공 {len(df)} · 실패 {fail}")
    if len(df):
        print(f"  3D shape Tanimoto 최대 {df.shape_tanimoto_3d.max():.3f} / "
              f"중앙 {df.shape_tanimoto_3d.median():.3f}")

    meta = {
        "방법": "RDKit ETKDGv3 3D 생성 → MMFF94 최적화 → Open3DAlign(O3A) 정렬 → 부피 겹침",
        "기준_리간드": {
            "PDB": ev["구조"]["PDB_ID"], "리간드_ID": ev["구조"]["공결정_리간드_ID"],
            "이름": ref_name, "SMILES": ref_smi,
        },
        "지표": {
            "O3A_score": "O3A 정렬 점수. 클수록 물성·형태가 잘 겹친다.",
            "shape_tanimoto_3d": "정렬 후 부피 겹침 Tanimoto (1 = 완전 일치)",
            "morgan_tanimoto_2d": "ECFP4 2D 구조 유사도 (참고용)",
        },
        "대상": f"06단계 ADMET 관문 통과 후보 상위 {MAX_CANDIDATES}개",
        "결과": {"계산_성공": int(len(df)), "3D_생성_실패": fail},
        "도킹과의_관계": (
            "도킹을 대신하는 지표가 아니다. GNINA 도킹은 13단계에서 실제로 실행했고 재도킹 검증도 "
            "통과했다. 이 3D 중첩은 단백질 좌표를 쓰지 않는 리간드 기반 비교라서 도킹과 오차의 원인이 "
            "겹치지 않는다. 서로 독립적인 두 번째 잣대로 쓴다."
        ),
        "한계": (
            "단백질을 사용하지 않으므로 결합 자유에너지를 계산하지 않는다. crizotinib 과 다른 결합 방식을 "
            "가지는 분자는 과소평가된다. 이 점수는 순위 보조 지표이며 결합의 증거가 아니다."
        ),
    }
    (EXP / "shape_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'shape_similarity.csv'}")


if __name__ == "__main__":
    sys.exit(main())
