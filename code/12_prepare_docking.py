"""
12_prepare_docking.py — GNINA 도킹에 넣을 수용체와 리간드를 준비한다.

입력 : data/structures/2xp2.pdb        RCSB 에서 받은 ALK + crizotinib 공결정 구조
        experiment/final_candidates.csv  최종 후보 (없으면 admet_gate.csv 상위)
출력 : experiment/docking/receptor.pdb        수용체 (물·리간드 제거)
        experiment/docking/crystal_ligand.sdf  공결정 리간드 crizotinib (재도킹 검증용 기준)
        experiment/docking/ligands.sdf         후보 리간드 3D 구조 묶음
        experiment/docking/prepare_meta.json   무엇을 지웠고 무엇을 남겼는지

강의 W13 17장의 순서를 그대로 따른다.
  1 수용체 : 타겟·도메인·사슬·변이를 확인하고, 공결정 리간드는 따로 저장한 뒤 수용체에서 제거한다.
             물은 결합에 관여한다는 근거가 없으므로 제거한다(제거 사실을 기록한다).
  2 자리와 후보 : 공결정 리간드의 실제 좌표가 탐색 상자의 기준이 된다(GNINA --autobox_ligand).
             후보 SMILES 는 3D 좌표를 만들어 SDF 로 저장한다.
  3 작은 검증 : 원래 리간드를 먼저 재도킹해 결정 구조의 자세와 겹치는지 본다 (13단계에서 수행).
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
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
DOCK = EXP / "docking"
PDB = ROOT / "data" / "structures" / "2xp2.pdb"
DOCK.mkdir(parents=True, exist_ok=True)

LIGAND_CODE = "VGH"      # crizotinib
KEEP_CHAIN = "A"
N_LIGANDS = None         # None 이면 ADMET 관문을 통과한 후보 전부를 도킹한다
SEED = 13


def split_pdb():
    """수용체 / 공결정 리간드 / 물을 나눈다."""
    rec, lig, water, hetero_other = [], [], [], {}
    for line in PDB.read_text(encoding="utf-8").splitlines():
        tag = line[:6].strip()
        if tag == "ATOM":
            if line[21] == KEEP_CHAIN:
                rec.append(line)
        elif tag == "HETATM":
            resn = line[17:20].strip()
            if resn == LIGAND_CODE and line[21] == KEEP_CHAIN:
                lig.append(line)
            elif resn == "HOH":
                water.append(line)
            else:
                hetero_other.setdefault(resn, 0)
                hetero_other[resn] += 1
    return rec, lig, water, hetero_other


def main():
    if not PDB.exists():
        sys.exit(f"구조 파일이 없다: {PDB}\n"
                 "https://files.rcsb.org/download/2XP2.pdb 를 받아 같은 경로에 둔다.")

    rec, lig, water, other = split_pdb()
    print(f"[12] PDB 2XP2 분리 — 수용체 {len(rec)}원자 · {LIGAND_CODE} {len(lig)}원자 · "
          f"물 {len(water)}개 · 기타 헤테로 {other or '없음'}")
    if not lig:
        sys.exit(f"공결정 리간드 {LIGAND_CODE} 를 찾지 못했다.")

    (DOCK / "receptor.pdb").write_text(
        "\n".join(rec) + "\nEND\n", encoding="utf-8")
    lig_pdb = DOCK / "crystal_ligand.pdb"
    lig_pdb.write_text("\n".join(lig) + "\nEND\n", encoding="utf-8")

    # --- 공결정 리간드를 SDF 로 (결합 차수는 알려진 SMILES 로 바로잡는다) ---
    ev = json.loads((EXP / "target_evidence.json").read_text(encoding="utf-8"))
    ref_smiles = ev["구조"]["공결정_리간드_SMILES"]
    raw = Chem.MolFromPDBFile(str(lig_pdb), removeHs=False, sanitize=False)
    template = Chem.MolFromSmiles(ref_smiles)
    try:
        fixed = AllChem.AssignBondOrdersFromTemplate(template, raw)
    except Exception as e:  # noqa: BLE001
        print(f"  ! 결합 차수 보정 실패({type(e).__name__}) — 원본 좌표 그대로 쓴다")
        fixed = raw
    fixed = Chem.AddHs(fixed, addCoords=True)
    w = Chem.SDWriter(str(DOCK / "crystal_ligand.sdf"))
    fixed.SetProp("_Name", f"{LIGAND_CODE}_crystal")
    w.write(fixed)
    w.close()
    conf = fixed.GetConformer()
    center = [round(sum(conf.GetAtomPosition(i).__getattribute__(ax)
                        for i in range(fixed.GetNumAtoms())) / fixed.GetNumAtoms(), 3)
              for ax in ("x", "y", "z")]
    print(f"  공결정 리간드 중심 좌표 (탐색 상자 기준): {center}")

    # --- 후보 리간드 3D ---
    # 도킹은 최종 선정(10단계)보다 먼저 돌린다. 도킹 결과가 마지막 관문이기 때문이다.
    # 따라서 ADMET 관문을 통과한 후보를 활성 예측 순으로 가져온다.
    # 09b 가 화학 기준으로 추린 목록이 있으면 그것을 쓴다. 도킹은 분자당 약 17초라
    # ADMET 통과분 전부(7,091개)를 돌리면 33시간이 걸리기 때문이다.
    short = EXP / "docking_shortlist.csv"
    if short.exists():
        cand = pd.read_csv(short).reset_index(drop=True)
        origin = ("docking_shortlist.csv — 독성 기준 강화·QED·골격 1개·crizotinib 과의 "
                  "3D 형태 겹침으로 추린 목록 (09b)")
    else:
        cand = pd.read_csv(EXP / "admet_gate.csv").sort_values(
            ["admet_all_pass", "pIC50_pred"], ascending=False)
        origin = "admet_gate.csv — ADMET 관문 9개 전부 통과한 후보 전원"
        cand = cand[cand.admet_all_pass == 1].reset_index(drop=True)
    if N_LIGANDS is not None:
        cand = cand.head(N_LIGANDS).reset_index(drop=True)

    w = Chem.SDWriter(str(DOCK / "ligands.sdf"))
    ok, fail = 0, []
    for _, r in cand.iterrows():
        m = Chem.MolFromSmiles(r.smiles)
        if m is None:
            fail.append(r.id)
            continue
        mh = Chem.AddHs(m)
        ps = AllChem.ETKDGv3()
        ps.randomSeed = SEED
        if AllChem.EmbedMolecule(mh, ps) != 0:
            fail.append(r.id)
            continue
        try:
            AllChem.MMFFOptimizeMolecule(mh, maxIters=500)
        except Exception:
            pass
        mh.SetProp("_Name", str(r.id))
        mh.SetProp("pIC50_pred", str(r.pIC50_pred))
        w.write(mh)
        ok += 1
    w.close()
    print(f"  후보 리간드 3D 생성: 성공 {ok} · 실패 {len(fail)} {fail if fail else ''}")

    meta = {
        "구조": {
            "PDB": "2XP2", "출처": "https://files.rcsb.org/download/2XP2.pdb",
            "제목": ev["구조"]["제목"], "분해능_A": ev["구조"]["분해능_A"],
            "사용_사슬": KEEP_CHAIN, "변이_개수": ev["구조"]["변이_개수"],
        },
        "수용체_준비": {
            "남긴_원자": len(rec),
            "제거": {
                "공결정_리간드": f"{LIGAND_CODE} {len(lig)}원자 (별도 저장, 재도킹 검증 기준)",
                "물": f"{len(water)}개 — 결합 매개 역할의 근거가 없어 제거",
                "기타_헤테로": other or "없음",
            },
        },
        "탐색_상자": {
            "방식": "GNINA --autobox_ligand 로 공결정 리간드 좌표를 기준으로 자동 설정",
            "기준_리간드_중심": center,
            "주의": "임의 좌표를 찍지 않는다. 공결정 리간드의 실제 결합 위치만 쓴다.",
        },
        "후보_리간드": {
            "출처": origin, "요청": N_LIGANDS or len(cand), "3D_생성_성공": ok,
            "실패_ID": fail,
            "생성_방법": "RDKit ETKDGv3 → MMFF94 최적화 → 수소 포함 SDF",
            "선정_범위": ("ADMET 관문 9개를 전부 통과한 후보 전원을 도킹한다. 일부만 도킹하면 "
                     "활성 예측 순위가 높은 분자에만 결합 근거가 생겨 비교가 공정하지 않다."),
        },
    }
    (DOCK / "prepare_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {DOCK}")


if __name__ == "__main__":
    sys.exit(main())
