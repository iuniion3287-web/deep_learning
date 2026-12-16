# -*- coding: utf-8 -*-
"""24. 강화학습이 만든 분자를 다른 출처와 같은 관문에 태운다.

출처가 달라도 기준은 같아야 한다. 강화학습 분자만 느슨하게 보면 비교가 성립하지 않는다.
특히 이 분자들은 ECFP 모델을 점수로 삼아 만들어졌으므로, 그 모델이 높게 보는 것은
당연하다. 그래서 **독립적인 D-MPNN 의 동의를 반드시 요구한다**. 이것이 합의 관문을
여기에 적용하는 핵심 이유다.

입력 : experiment/reinvent/rl_results_*.csv
출력 : experiment/rl_candidates.csv, experiment/rl_screen_meta.json
"""
import glob
import json
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen
from rdkit.Chem import Descriptors as D
from rdkit.Chem import Lipinski as L
from rdkit.Chem.Scaffolds import MurckoScaffold as M

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
RDLogger.DisableLog("rdApp.*")
torch.set_num_threads(2)
import lightning.pytorch as pl
from chemprop import data, models

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
THRESHOLD = 7.0
TRAIN_MAX = 10.0
MAX_SD = 1.0
FEATURES = ["MolWt", "MolLogP", "NumHDonors", "NumHAcceptors", "TPSA",
            "NumRotatableBonds", "NumAromaticRings", "FractionCSP3"]


def main():
    files = sorted(glob.glob(str(EXP / "reinvent" / "rl_results_*.csv")))
    d = pd.concat([pd.read_csv(f, encoding="cp949") for f in files], ignore_index=True)
    n_all = len(d)
    d = d.drop_duplicates("SMILES").reset_index(drop=True)
    print(f"[24] 강화학습 생성 {n_all:,}개 · 고유 {len(d):,}개")

    # --- 신규성: 다른 출처에 없는 구조인가 ---
    known = set()
    for f, col in [("alk_activity_dataset.csv", "smiles"),
                   ("generated_screen.csv", "smiles")]:
        p = EXP / f
        if p.exists():
            known |= set(pd.read_csv(p)[col])
    canon = []
    for s in d.SMILES:
        m = Chem.MolFromSmiles(s)
        canon.append(Chem.MolToSmiles(m) if m else None)
    d["smiles"] = canon
    d = d[d.smiles.notna()]
    d["novel"] = ~d.smiles.isin(known)
    n_novel = int(d.novel.sum())
    d = d[d.novel].reset_index(drop=True)
    print(f"     기존 데이터에 없는 구조 {n_novel:,}개")

    # --- 규칙 + 기술자 ---
    rows = []
    for _, r in d.iterrows():
        m = Chem.MolFromSmiles(r.smiles)
        mw, logp = D.MolWt(m), Crippen.MolLogP(m)
        hbd, hba = L.NumHDonors(m), L.NumHAcceptors(m)
        if (mw > 500) + (logp > 5) + (hbd > 5) + (hba > 10) > 1:
            continue
        rows.append({"id": f"RL{len(rows)+1:05d}", "smiles": r.smiles, "MolWt": mw,
                     "MolLogP": logp, "NumHDonors": hbd, "NumHAcceptors": hba,
                     "TPSA": D.TPSA(m), "NumRotatableBonds": D.NumRotatableBonds(m),
                     "NumAromaticRings": L.NumAromaticRings(m),
                     "FractionCSP3": D.FractionCSP3(m)})
    g = pd.DataFrame(rows)
    print(f"     Ro5 위반 <= 1: {len(g):,}개")

    sol = joblib.load(EXP / "models" / "solubility_mlp.joblib")
    g["pred_logS"] = sol["model"].predict(g[FEATURES].to_numpy(dtype=np.float32))
    g = g[g.pred_logS >= sol["keep_logS"]].reset_index(drop=True)
    print(f"     용해도 통과: {len(g):,}개")

    gb = joblib.load(EXP / "models" / "alk_ecfp_gb.joblib")
    from rdkit.Chem import rdFingerprintGenerator as fpg
    gen = fpg.GetMorganGenerator(radius=gb["radius"], fpSize=gb["n_bits"])
    X = np.zeros((len(g), gb["n_bits"]), dtype=np.uint8)
    for i, s in enumerate(g.smiles):
        X[i] = np.frombuffer(gen.GetFingerprintAsNumPy(Chem.MolFromSmiles(s)).tobytes(),
                             dtype=np.uint8)
    g["pIC50_ecfp"] = gb["model"].predict(X)
    n_ecfp = int((g.pIC50_ecfp >= THRESHOLD).sum())

    cks = sorted((EXP / "models").glob("alk_dmpnn_scaffold_balanced_seed*.ckpt"))
    preds = []
    for ck in cks:
        pts = [data.MoleculeDatapoint.from_smi(s) for s in g.smiles]
        dl = data.build_dataloader(data.MoleculeDataset(pts), shuffle=False,
                                   batch_size=64, num_workers=0)
        tr = pl.Trainer(accelerator="cpu", devices=1, logger=False,
                        enable_progress_bar=False, enable_model_summary=False)
        preds.append(torch.cat(tr.predict(models.MPNN.load_from_checkpoint(ck), dl))
                     .squeeze(-1).numpy())
    P = np.stack(preds)
    g["pIC50_pred"], g["pIC50_sd"] = P.mean(axis=0), P.std(axis=0)

    keep = g[(g.pIC50_ecfp >= THRESHOLD) & (g.pIC50_pred >= THRESHOLD)
             & (g.pIC50_pred <= TRAIN_MAX) & (g.pIC50_sd <= MAX_SD)].copy()
    keep["scaffold"] = [M.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) or "(acyclic)"
                        for s in keep.smiles]
    keep = keep.sort_values("pIC50_pred", ascending=False).reset_index(drop=True)
    keep.to_csv(EXP / "rl_candidates.csv", index=False, encoding="utf-8-sig")

    meta = {
        "질문": "점수 함수를 보고 만든 분자가 독립적인 모델의 동의도 받는가?",
        "왜_D-MPNN_동의가_중요한가": (
            "이 분자들은 ECFP 모델을 점수로 삼아 만들어졌다. 그 모델이 높게 보는 것은 "
            "당연하므로 성과가 아니다. 점수 함수에 쓰지 않은 D-MPNN 이 독립적으로 동의해야 "
            "'점수 함수를 속인 것' 이 아니라고 말할 수 있다."),
        "단계별": {"생성_전체": n_all, "고유": int(len(canon)), "기존에_없는_구조": n_novel,
                "Ro5_통과": int(len(rows)), "용해도_통과": int(len(g)),
                "ECFP_통과": n_ecfp, "D-MPNN 까지 합의": int(len(keep))},
        "점수_함수를_속였는가": {
            "ECFP_통과율_%": round(n_ecfp / max(len(g), 1) * 100, 1),
            "그중_D-MPNN_동의_%": round(len(keep) / max(n_ecfp, 1) * 100, 1),
            "해석": ("ECFP 통과율이 높은 것은 그 모델로 학습했으니 당연하다. "
                   "D-MPNN 동의 비율이 낮다면 점수 함수에만 맞춘 분자가 많다는 뜻이다."),
        },
        "고유_골격_수": int(keep.scaffold.nunique()) if len(keep) else 0,
    }
    (EXP / "rl_screen_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"     ECFP 통과 {n_ecfp:,} → D-MPNN 동의 {len(keep):,} "
          f"({len(keep)/max(n_ecfp,1)*100:.1f}%)")
    print(f"     고유 골격 {meta['고유_골격_수']:,}")
    print(f"  -> {EXP/'rl_candidates.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
