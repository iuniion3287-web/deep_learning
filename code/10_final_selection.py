"""
10_final_selection.py — 모든 관문을 통과한 후보를 모아 최종 목록과 검산표를 만든다.

입력 : experiment/admet_gate.csv        ChEMBL 경로의 ADMET 관문 결과
        experiment/shape_similarity.csv  3D 중첩 보조 점수 (있으면)
        experiment/generated_screen.csv  REINVENT 경로 결과 (있으면)
출력 : experiment/final_candidates.csv          ChEMBL 경로 최종 후보
        experiment/final_candidates_generated.csv  생성 분자 경로 최종 후보
        experiment/key_numbers.json             보고서 검산용 핵심 수치

순위 규칙 (보고서에 그대로 인용된다)
        1) ADMET 관문 9개를 모두 통과한 후보만 남긴다.
        2) 예측 pIC50 내림차순.
        3) 동점이면 crizotinib 과의 3D 부피 겹침이 큰 쪽.
        예측값으로만 매긴 순위이며 실험 활성 순위가 아니다.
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
from rdkit.Chem.Scaffolds import MurckoScaffold as M

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
TOP_FINAL = 10
TOP_GENERATED = 5
# 도킹 관문: 공결정 리간드 재도킹 점수보다 이만큼까지 나빠도 통과로 본다 (kcal/mol)
DOCK_MARGIN = 1.5
DOCK_ABS_CUTOFF = -8.0


def main():
    merged = EXP / "admet_gate_all.csv"
    gate = pd.read_csv(merged if merged.exists() else EXP / "admet_gate.csv")
    n_all = int(gate.admet_all_pass.sum())
    rule = "ADMET 관문 9개 전부 통과"
    passed = gate[gate.admet_all_pass == 1].copy()
    # 활성 판정은 두 모델의 합의를 요구한다. 도킹 결과에는 관문이 바뀌기 전에 돌린
    # 분자도 남아 있으므로, 여기서 합의를 통과한 분자만 남겨야 기준이 일관된다.
    cons_path = EXP / "alk_pred_consensus.csv"
    if cons_path.exists() and "source" not in gate.columns:
        cons = set(pd.read_csv(cons_path).id)
        before = len(passed)
        passed = passed[passed.id.isin(cons)]
        print(f"     두 활성 모델 합의: {before:,} → {len(passed):,}")
    if len(passed) < TOP_FINAL:
        # 전 항목 통과가 적으면 통과 항목 수 기준으로 보충한다. 규칙을 기록한다.
        need = TOP_FINAL - len(passed)
        rest = gate[gate.admet_all_pass == 0].sort_values(
            ["admet_pass_count", "pIC50_pred"], ascending=False).head(need)
        if len(rest):
            rule = (f"ADMET 전 항목 통과 {n_all}개가 {TOP_FINAL}개에 못 미쳐, "
                    f"통과 항목 수 상위 {len(rest)}개를 보충했다 (보충분은 admet_all_pass=0 으로 구분).")
            passed = pd.concat([passed, rest], ignore_index=True)
    print(f"[10] ADMET 전 항목 통과 {n_all}개 · 최종 목록 대상 {len(passed)}개")
    print(f"     선정 규칙: {rule}")

    # --- 도킹 관문 (13단계 결과가 있으면 적용한다) ---
    dock_path = EXP / "docking" / "docking_results.csv"
    dock_meta_path = EXP / "docking_meta.json"
    dock_rule = None
    if dock_path.exists() and dock_meta_path.exists():
        dm = json.loads(dock_meta_path.read_text(encoding="utf-8"))
        dock = pd.read_csv(dock_path)
        ref_aff = dm["재도킹_검증"].get("crizotinib_affinity")
        passed_ids = set()
        if ref_aff is not None:
            cutoff = ref_aff + DOCK_MARGIN
            passed_ids = set(dock.loc[dock.affinity_kcal_per_mol <= cutoff, "id"].astype(str))
            dock_rule = (
                f"도킹 affinity ≤ {cutoff:.2f} kcal/mol. "
                f"affinity 는 음수이고 낮을수록 결합이 강하다. 기준선은 공결정 리간드 "
                f"crizotinib 을 같은 조건으로 다시 도킹한 {ref_aff:.2f} kcal/mol 이며, "
                f"여기서 {DOCK_MARGIN} kcal/mol 까지 **더 약해도** 통과시킨다. "
                f"즉 'crizotinib 보다 강할 것' 을 요구하는 관문이 아니라 "
                f"'crizotinib 수준에서 크게 벗어나지 않을 것' 을 요구하는 관문이다.")
        else:
            cutoff = DOCK_ABS_CUTOFF
            passed_ids = set(dock.loc[dock.affinity_kcal_per_mol <= cutoff, "id"].astype(str))
            dock_rule = f"도킹 affinity ≤ {cutoff} kcal/mol (기준 리간드 점수 없음)"
        passed = passed.merge(
            dock[["id", "affinity_kcal_per_mol", "CNNscore", "CNNaffinity"]],
            on="id", how="left")
        passed["docked"] = passed.affinity_kcal_per_mol.notna().astype(int)
        passed["pass_docking"] = passed.id.astype(str).isin(passed_ids).astype(int)
        n_docked = int(passed.docked.sum())
        n_dock_pass = int(passed.pass_docking.sum())
        print(f"     도킹: 계산 {n_docked}개 · 통과 {n_dock_pass}개 ({dock_rule})")
        if n_dock_pass >= TOP_FINAL:
            # 관문을 통과한 후보만으로 목록이 채워질 때만 잘라낸다.
            passed = passed[passed.pass_docking == 1].copy()
            rule = f"{rule} → {dock_rule}"
        else:
            # 통과분이 보고할 수보다 적다. 여기서 잘라내면 남는 후보가 거의 없어
            # 구조를 비교할 수 없으므로, 자르는 대신 도킹 점수를 1순위 정렬 기준으로 쓴다.
            # 기준을 넘긴 후보가 몇 개인지는 그대로 기록해 둔다.
            rule = (f"{rule} → 도킹 점수 낮은 순 정렬 "
                    f"(기준 '{dock_rule}' 을 넘긴 후보는 {n_dock_pass}개뿐이라 관문으로 자르지 않았다)")
            print(f"     ! 관문 통과 {n_dock_pass}개 < 보고 수 {TOP_FINAL} — "
                  "자르지 않고 도킹 점수 순으로 정렬한다.")
        dock_available = True
    else:
        dock_available = False
        print("     도킹 결과 없음 — 도킹 관문을 적용하지 않는다.")

    # 09b 가 도킹 전 관문에서 후보 전부의 3D 형태 겹침을 이미 계산해 캐시해 두었다.
    # 그 값을 쓰면 09단계를 다시 돌릴 필요가 없다 (같은 방법·같은 기준 리간드).
    cache = EXP / "shape_candidates_cache.csv"
    shape_path = EXP / "shape_similarity.csv"
    if cache.exists():
        sh = pd.read_csv(cache)[["id", "shape_tanimoto_3d"]]
        passed = passed.merge(sh, on="id", how="left")
    elif shape_path.exists():
        sh = pd.read_csv(shape_path)[
            ["id", "O3A_score", "shape_tanimoto_3d", "morgan_tanimoto_2d"]]
        passed = passed.merge(sh, on="id", how="left")
    else:
        passed["shape_tanimoto_3d"] = float("nan")

    if dock_available:
        # affinity 는 낮을수록 좋다. 계산된 결합 근거를 활성 예측보다 앞세운다.
        passed = passed.sort_values(
            ["admet_all_pass", "affinity_kcal_per_mol", "pIC50_pred"],
            ascending=[False, True, False])
    else:
        passed = passed.sort_values(["admet_all_pass", "pIC50_pred", "shape_tanimoto_3d"],
                                    ascending=False)
    passed["scaffold"] = [
        M.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) or "(acyclic)" for s in passed.smiles
    ]
    final = passed.head(TOP_FINAL).reset_index(drop=True)
    final.insert(0, "rank", range(1, len(final) + 1))
    final.to_csv(EXP / "final_candidates.csv", index=False, encoding="utf-8-sig")
    print(f"  최종 후보 {len(final)}개 · 고유 골격 {final.scaffold.nunique()}개")
    for _, r in final.head(5).iterrows():
        print(f"    {r['rank']}. {r.id}  pIC50 {r.pIC50_pred:.2f}  logS {r.pred_logS:.2f}")

    # --- 생성 분자 경로 ---
    # 15단계를 돌렸으면 생성 분자도 ADMET·도킹을 거쳤다. 그 경우에만 ChEMBL 후보와
    # 같은 표에 올린다. 거치지 않은 분자를 섞으면 잣대가 다른 것을 비교하게 된다.
    gen_final = None
    gen_gate = EXP / "generated_admet_gate.csv"
    gen_dock = EXP / "docking" / "docking_results_generated.csv"
    gen_same_gates = gen_gate.exists() and gen_dock.exists()

    if gen_same_gates:
        gg = pd.read_csv(gen_gate)
        gd = pd.read_csv(gen_dock)
        gd.columns = [c.strip().lstrip("\ufeff") for c in gd.columns]
        gf = gg[gg.admet_all_pass == 1].merge(
            gd[["id", "affinity_kcal_per_mol", "CNNscore", "CNNaffinity"]], on="id", how="left")
        gf = gf[gf.affinity_kcal_per_mol.notna()]
        gf = gf.sort_values("affinity_kcal_per_mol")          # 결합 강한 순
        gen_final = gf.head(TOP_GENERATED).reset_index(drop=True)
        gen_rule = ("ChEMBL 후보와 같은 관문(ADMET 9개 + GNINA 도킹)을 통과한 생성 분자를 "
                    "도킹 점수 낮은 순으로 고른다.")
    else:
        gp = EXP / "generated_screen.csv"
        if gp.exists():
            g = pd.read_csv(gp)
            gf = g[(g.pass_ro5 == 1) & (g.pass_logS == 1) & (g.pass_pIC50 == 1)].copy()
            gf = gf.sort_values("pIC50_pred", ascending=False)
            gen_final = gf.head(TOP_GENERATED).reset_index(drop=True)
            gen_rule = ("ADMET·도킹을 거치지 않았다. 활성 예측 순으로만 고른 목록이므로 "
                        "ChEMBL 후보와 같은 잣대가 아니다 (15단계 미실행).")

    if gen_final is not None and len(gen_final):
        gen_final.insert(0, "rank", range(1, len(gen_final) + 1))
        gen_final.to_csv(EXP / "final_candidates_generated.csv",
                         index=False, encoding="utf-8-sig")
        print(f"  생성 분자 경로 최종 후보 {len(gen_final)}개 "
              f"(전이학습 {int((gen_final.source=='focused').sum())} / "
              f"사전학습 {int((gen_final.source=='prior').sum())})")
        print(f"     선정 규칙: {gen_rule}")
        if gen_same_gates:
            print(f"     최고 결합: {gen_final.iloc[0].id} "
                  f"{gen_final.iloc[0].affinity_kcal_per_mol:.3f} kcal/mol")

    # --- 데이터 누출 점검 ---
    # 후보가 활성 모델의 학습 데이터에 들어 있으면 예측값이 '외운 값'이 된다. 반드시 센다.
    train = pd.read_csv(EXP / "alk_activity_dataset.csv")
    train_smiles = set(train.smiles)
    train_ids = set(train.chembl_id)

    def canon(s):
        m = Chem.MolFromSmiles(s)
        return Chem.MolToSmiles(m) if m else None

    pred_pool = pd.read_csv(EXP / "alk_pred_candidates.csv")
    pool_overlap = sum(1 for s in pred_pool.smiles if canon(s) in train_smiles)
    final_overlap = [r.id for _, r in final.iterrows()
                     if canon(r.smiles) in train_smiles or r.id in train_ids]
    leak = {
        "확인_내용": "활성 예측을 적용한 후보가 D-MPNN 학습 데이터(ChEMBL ALK IC50)에 들어 있는지",
        "활성예측_대상": int(len(pred_pool)),
        "학습셋과_겹친_후보": int(pool_overlap),
        "최종후보_중_겹침": final_overlap,
        "해석": ("겹침이 0이면 최종 후보의 예측값은 모델이 학습 때 본 적 없는 구조에 대한 값이다. "
               "0이 아니면 그 후보의 예측값은 외운 값일 수 있으므로 따로 표시해야 한다."),
    }
    print(f"     데이터 누출 점검: 후보 {len(pred_pool)}개 중 학습셋과 겹침 {pool_overlap}개")

    # --- 검산표 ---
    # 전체 스크리닝(02b)을 돌렸으면 그 수를 쓴다. 02단계의 해시 표본은 강의 배포본
    # 재현 증거로만 남기고, 후보를 줄인 실제 경로는 전체 스크리닝이다.
    full_path = EXP / "counts_full.csv"
    full_screen = full_path.exists()
    counts = pd.read_csv(full_path if full_screen else EXP / "counts.csv",
                         encoding="utf-8-sig")
    sol_path = EXP / ("solubility_full_meta.json" if full_screen
                      else "solubility_metrics.json")
    sol = json.loads(sol_path.read_text(encoding="utf-8"))
    # 모델 성능 수치는 학습·평가를 기록한 04단계 파일에만 있다.
    sol_fit = json.loads((EXP / "solubility_metrics.json").read_text(encoding="utf-8"))
    pre_path = EXP / "docking_prefilter_meta.json"
    pre = json.loads(pre_path.read_text(encoding="utf-8")) if pre_path.exists() else None
    act = json.loads((EXP / "alk_pred_meta.json").read_text(encoding="utf-8"))
    adm = json.loads((EXP / "admet_meta.json").read_text(encoding="utf-8"))
    scr = json.loads((EXP / "screen_meta.json").read_text(encoding="utf-8"))

    key = {
        "설명": "보고서를 쓰기 전에 이 표의 수와 ID 를 먼저 확인한다. 하나라도 어긋나면 보고서를 쓰지 않는다.",
        "최종_선정_규칙": rule,
        "ADMET_전항목_통과_수": n_all,
        "도킹_관문": dock_rule or "적용 안 함 (도킹 결과 없음)",
        "데이터_누출_점검": leak,
        "탐색_범위": ("ChEMBL 37 배포 파일 전체를 파싱해 규칙·용해도·활성으로 줄였다 (표본이 아니다)"
                 if full_screen else "고정 해시 표본 20,000개"),
        **({"신뢰도_관문": act["신뢰도_관문"]} if "신뢰도_관문" in act else {}),
        **({"도킹_전_화학_관문": pre["기준"]} if pre else {}),
        "단계별_후보_수": {
            **{r.stage: int(r.n) for _, r in counts.iterrows()},
            f"용해도 logS >= {sol['판정_기준'].split('>= ')[-1]}": sol["적용_결과"]["통과"],
            f"ALK 예측 pIC50 >= {act['임계값']}": act["통과"],
            **({"신뢰도 관문 통과 후 골격 중복 제거": act["골격_중복_제거_후"]}
               if "골격_중복_제거_후" in act else {}),
            f"ADMET 9개 관문 전부 통과 (후보 {adm['결과']['입력']:,}개 대상)":
                adm["결과"]["전_항목_통과"],
            **({f"도킹 전 화학 관문": pre["도킹_대상"]} if pre else {}),
            "최종 보고 후보": len(final),
        },
        "최종_후보_ID": final.id.tolist(),
        "최종_후보_상위3": [
            {"rank": int(r["rank"]), "id": r.id, "pIC50_pred": float(r.pIC50_pred),
             "pred_logS": float(r.pred_logS)}
            for _, r in final.head(3).iterrows()
        ],
        "재현_검산_강의배포본": scr["재현_런"],
        "모델_성능_요약": {
            "ALK_D-MPNN_골격분할_앙상블": json.loads(
                (EXP / "alk_gnn_metrics.json").read_text(encoding="utf-8")
            )["분할별_성능"]["scaffold_balanced"]["D-MPNN_앙상블_3seed"],
            "용해도_MLP": {"MAE": sol_fit["평가"]["MAE_log단위"], "R2": sol_fit["평가"]["R2"]},
        },
    }
    if gen_final is not None and len(gen_final):
        key["생성분자_최종후보_수"] = len(gen_final)
        key["생성분자_최고_pIC50"] = float(gen_final.pIC50_pred.max())
        key["생성분자_선정_규칙"] = gen_rule
        key["생성분자_같은_관문_적용"] = bool(gen_same_gates)
        if gen_same_gates:
            key["생성분자_최고_결합_kcal_per_mol"] = float(
                gen_final.affinity_kcal_per_mol.min())
    (EXP / "key_numbers.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'final_candidates.csv'}, {EXP/'key_numbers.json'}")


if __name__ == "__main__":
    sys.exit(main())
