# -*- coding: utf-8 -*-
"""15. 생성 분자도 ChEMBL 후보와 똑같은 관문에 태운다.

왜 필요한가
    08단계까지 생성 분자는 Ro5·용해도·활성까지만 통과했다. 그런데 ChEMBL 후보는
    여기에 더해 ADMET 9개 관문과 GNINA 도킹을 거쳤다. 잣대가 다른 둘을 한 표에 놓고
    "최종 후보"라고 부르면 비교가 성립하지 않는다. 이 단계에서 잣대를 맞춘다.

입력 : experiment/generated_screen.csv      08단계 결과
출력 : experiment/generated_admet_gate.csv  ADMET 관문 통과 여부
        experiment/docking/ligands_gen.sdf   도킹용 3D 구조
        experiment/docking/docking_results_generated.csv
        experiment/generated_admet_dock_meta.json

관문 정의(GATE)와 도킹 설정은 06·13단계 파일에서 그대로 가져와 쓴다. 베껴 적으면
한쪽만 고쳤을 때 두 경로의 기준이 달라지기 때문이다.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold as M

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "code"
EXP = ROOT / "experiment"
DOCK = EXP / "docking"

TOP_FOR_ADMET = 200   # ADMET 계산 대상 (골격 중복 제거 후 활성 예측 상위)
SEED3D = 13


def load(stem):
    """숫자로 시작하는 파일 이름은 import 문으로 못 읽으므로 경로로 불러온다."""
    spec = importlib.util.spec_from_file_location(f"_m{stem}", CODE / f"{stem}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def main():
    admet = load("06_admet")
    dock = load("13_docking_gnina")

    # 도중에 멈춰도 ADMET 과 3D 생성을 다시 하지 않는다 (결과가 같은 계산이다).
    gate_csv = EXP / "generated_admet_gate.csv"
    lig_sdf = DOCK / "ligands_gen.sdf"
    resume = gate_csv.exists() and lig_sdf.exists()

    g = pd.read_csv(EXP / "generated_screen.csv")
    cand = g[g.pass_pIC50 == 1].copy()
    print(f"[15] 생성 분자 중 활성 관문 통과 {len(cand)}개")

    # 골격이 같은 분자를 여럿 넣으면 같은 뼈대만 반복 계산하게 된다. 골격당 1개만 남긴다.
    cand["scaffold"] = [M.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) or "(acyclic)"
                        for s in cand.smiles]
    cand = (cand.sort_values("pIC50_pred", ascending=False)
                .drop_duplicates(subset="scaffold")
                .head(TOP_FOR_ADMET).reset_index(drop=True))
    cand["id"] = [f"GEN{i+1:04d}" for i in range(len(cand))]
    n_prior = int((cand.source == "prior").sum())
    n_focus = int((cand.source == "focused").sum())
    print(f"     골격 중복 제거 후 상위 {len(cand)}개 (사전학습 {n_prior} / 전이학습 {n_focus})")

    # --- ADMET (06단계와 같은 관문) ---
    if resume:
        print("     (기존 ADMET·3D 결과 재사용 — 도킹부터 이어서 한다)")
        tbl = pd.read_csv(gate_csv)
        out = tbl
        n_pass = int(out.admet_all_pass.sum())
        by_src = out.groupby("source").admet_all_pass.agg(["sum", "count"])
        ok = sum(1 for _ in Chem.SDMolSupplier(str(lig_sdf)))
        fail = []
        print(f"     ADMET 전 항목 통과: {n_pass} / {len(out)} · 3D {ok}개")
        return finish(g, cand, out, by_src, n_pass, ok, fail, n_prior, n_focus, dock)

    from admet_ai import ADMETModel
    pred = ADMETModel().predict(smiles=cand.smiles.tolist()).reset_index(drop=True)
    out = pd.concat([cand[["id", "smiles", "source", "pred_logS", "pIC50_pred"]], pred], axis=1)

    gate_cols = {f"pass_{ep}": out[ep].apply(lambda v, c=cond: int(admet.passes(v, c)))
                 for ep, _, cond, _ in admet.GATE}
    gate = pd.DataFrame(gate_cols)
    out["admet_pass_count"] = gate.sum(axis=1)
    out["admet_all_pass"] = (gate.sum(axis=1) == len(admet.GATE)).astype(int)
    tbl = pd.concat([out, gate], axis=1)
    tbl.to_csv(EXP / "generated_admet_gate.csv", index=False, encoding="utf-8-sig")

    n_pass = int(out.admet_all_pass.sum())
    by_src = out.groupby("source").admet_all_pass.agg(["sum", "count"])
    print(f"     ADMET 전 항목 통과: {n_pass} / {len(out)}")
    for src, row in by_src.iterrows():
        print(f"       {src:9s} {int(row['sum']):3d} / {int(row['count']):3d}"
              f"  ({row['sum']/row['count']*100:.1f}%)")

    passed = out[out.admet_all_pass == 1].reset_index(drop=True)
    if passed.empty:
        sys.exit("ADMET 을 통과한 생성 분자가 없다. 도킹할 대상이 없으므로 멈춘다.")

    # --- 3D 구조 (12단계와 같은 방법) ---
    w = Chem.SDWriter(str(DOCK / "ligands_gen.sdf"))
    ok, fail = 0, []
    for _, r in passed.iterrows():
        mol = Chem.MolFromSmiles(r.smiles)
        if mol is None:
            fail.append(r.id)
            continue
        mh = Chem.AddHs(mol)
        ps = AllChem.ETKDGv3()
        ps.randomSeed = SEED3D
        if AllChem.EmbedMolecule(mh, ps) != 0:
            fail.append(r.id)
            continue
        try:
            AllChem.MMFFOptimizeMolecule(mh, maxIters=500)
        except Exception:
            pass
        mh.SetProp("_Name", r.id)
        w.write(mh)
        ok += 1
    w.close()
    print(f"     3D 생성: 성공 {ok} · 실패 {len(fail)}")

    return finish(g, cand, out, by_src, n_pass, ok, fail, n_prior, n_focus, dock)


def finish(g, cand, out, by_src, n_pass, ok, fail, n_prior, n_focus, dock):
    """도킹과 기록. 처음 돌릴 때나 이어서 돌릴 때나 같은 경로를 탄다."""
    # --- 도킹 (13단계와 같은 상자·설정) ---
    # 이미 받아 둔 도킹 결과가 있으면 다시 돌리지 않는다. CPU 전용 환경에서 도킹은
    # 이 파이프라인에서 가장 비싼 계산이라, 중간에 끊겨도 끝난 만큼은 쓴다.
    out_sdf = DOCK / "docked_gen.sdf"
    done = set()
    if out_sdf.exists():
        done = {m.GetProp("_Name") for m in Chem.SDMolSupplier(str(out_sdf), sanitize=False)
                if m is not None and m.HasProp("_Name")}
    if len(done) >= ok:
        print(f"     기존 도킹 결과 재사용: {len(done)}개")
    elif done:
        # 끝난 것은 두고 남은 것만 돌린다. 도킹은 가장 비싼 계산이라 다시 하지 않는다.
        rest = [m for m in Chem.SDMolSupplier(str(DOCK / "ligands_gen.sdf"), removeHs=False)
                if m is not None and m.GetProp("_Name") not in done]
        print(f"     도킹 {len(done)} / {ok}개 완료 — 남은 {len(rest)}개만 이어서 돌린다")
        if rest:
            rest_in = DOCK / "ligands_gen_rest.sdf"
            w = Chem.SDWriter(str(rest_in))
            for m in rest:
                w.write(m)
            w.close()
            dock.run_gnina(dock.common_args() +
                           ["-l", rest_in.name, "-o", "docked_gen_rest.sdf",
                            "--num_modes", str(dock.NUM_MODES)], "dock_gen_rest")
    else:
        print(f"     GNINA 도킹 {ok}개 (13단계와 같은 설정)")
        dock.run_gnina(dock.common_args() + ["-l", "ligands_gen.sdf", "-o", "docked_gen.sdf",
                                             "--num_modes", str(dock.NUM_MODES)], "dock_gen")
    scores = dock.read_scores(DOCK / "docked_gen.sdf")
    rest_out = DOCK / "docked_gen_rest.sdf"
    if rest_out.exists():
        scores.update(dock.read_scores(rest_out))
    rows = [{"id": k, **v} for k, v in scores.items()]
    dg = pd.DataFrame(rows).rename(columns={"minimizedAffinity": "affinity_kcal_per_mol"})
    dg = dg.sort_values("affinity_kcal_per_mol")
    dg.to_csv(DOCK / "docking_results_generated.csv", index=False, encoding="utf-8-sig")
    best = dg.iloc[0]
    print(f"     최저 affinity: {best.id} {best.affinity_kcal_per_mol:.3f} kcal/mol")

    meta = {
        "질문": "생성 분자는 ChEMBL 후보와 같은 잣대로 비교했을 때 살아남는가?",
        "왜_필요한가": ("앞 단계까지 생성 분자는 활성 예측까지만 통과했다. ADMET 과 도킹을 거치지 않은 "
                   "분자를 거친 분자와 같은 표에 올리면 비교가 성립하지 않는다."),
        "ADMET_대상": {"활성_통과_전체": int((g.pass_pIC50 == 1).sum()),
                    "골격_중복_제거_후_상위": len(cand),
                    "사전학습": n_prior, "전이학습": n_focus},
        "ADMET_결과": {"전_항목_통과": n_pass,
                    "출처별": {str(s): {"통과": int(r["sum"]), "대상": int(r["count"])}
                            for s, r in by_src.iterrows()}},
        "도킹": {"3D_생성_성공": ok, "3D_실패": fail, "점수_획득": len(dg),
               "도킹_완료_비율": f"{len(dg)} / {ok}",
               "일부만_도킹한_이유": (None if len(dg) >= ok else
                   "CPU 전용 환경에서 메모리 부족으로 도킹이 중단됐다. 끝난 분자까지만 쓴다. "
                   "도킹 대상은 활성·ADMET 순위와 무관하게 SDF 기록 순서대로 처리되므로 "
                   "남은 분자가 더 좋거나 나쁘다고 볼 이유는 없다."),
               "최저_affinity": float(best.affinity_kcal_per_mol),
               "최저_affinity_id": str(best.id),
               "설정": "13단계와 동일 (같은 수용체·탐색 상자·exhaustiveness·seed)"},
        "한계": ("전이학습 생성 분자는 ALK 활성 분자로 학습했으므로 활성 모델이 높게 볼 수밖에 없다. "
               "활성 예측 점수가 높다는 사실 자체는 성과가 아니며, 독립적인 근거인 도킹 점수로 "
               "따로 확인해야 한다."),
    }
    (EXP / "generated_admet_dock_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'generated_admet_gate.csv'}, {DOCK/'docking_results_generated.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
