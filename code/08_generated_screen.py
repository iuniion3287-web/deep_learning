"""
08_generated_screen.py — REINVENT 가 만든 분자를 ChEMBL 후보와 '똑같은' 관문에 통과시킨다.

입력 : experiment/reinvent/prior_novel.csv     사전학습 모델 생성 분자 (대조군)
        experiment/reinvent/focused_novel.csv   ALK 전이학습 모델 생성 분자
        experiment/models/solubility_mlp.joblib 04단계 용해도 모델
        experiment/models/alk_dmpnn_scaffold_balanced_seed*.ckpt  03단계 활성 앙상블
출력 : experiment/generated_screen.csv       생성 분자별 전 단계 계산값
        experiment/generated_screen_meta.json 출처별 단계별 통과 수 비교

공정 비교의 원칙
        ChEMBL 후보와 생성 분자에 같은 규칙·같은 모델·같은 임계값을 적용한다.
        그래야 "생성 모델이 탐색 공간을 넓혔는가"를 통과율로 비교할 수 있다.
        단계: Ro5 위반 <= 1  →  예측 logS >= -4  →  예측 pIC50 >= 7.0
"""

import json
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from lightning import pytorch as pl
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen
from rdkit.Chem import Descriptors as D
from rdkit.Chem import Lipinski as L
from rdkit.Chem.Scaffolds import MurckoScaffold as M

from chemprop import data, featurizers, models

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
RUN = EXP / "reinvent"
KEEP_LOGS = -4.0
PIC50_CUT = 7.0


def feat(m):
    return [D.MolWt(m), Crippen.MolLogP(m), L.NumHDonors(m), L.NumHAcceptors(m),
            D.TPSA(m), L.NumRotatableBonds(m), L.NumAromaticRings(m), D.FractionCSP3(m)]


def main():
    bundle = joblib.load(EXP / "models" / "solubility_mlp.joblib")
    sol_model = bundle["model"]
    ckpts = sorted((EXP / "models").glob("alk_dmpnn_scaffold_balanced_seed*.ckpt"))
    if not ckpts:
        sys.exit("03단계 체크포인트가 없다.")
    print(f"[08] 생성 분자 스크리닝 (활성 앙상블 {len(ckpts)}개)")

    frames = []
    for tag, path in [("prior", RUN / "prior_novel.csv"), ("focused", RUN / "focused_novel.csv")]:
        if not path.exists():
            sys.exit(f"{path} 가 없다. code/07_reinvent_expand.py 를 먼저 돌린다.")
        d = pd.read_csv(path)
        d["source"] = tag
        frames.append(d)
    df = pd.concat(frames, ignore_index=True)
    print(f"  입력 신규 분자: {len(df)}개 "
          f"({dict(df.source.value_counts())})")

    # --- Ro5 + 골격 ---
    rec = []
    for smi, src in zip(df.smiles, df.source):
        m = Chem.MolFromSmiles(smi)
        if m is None:
            continue
        mw, lp, hbd, hba = D.MolWt(m), Crippen.MolLogP(m), L.NumHDonors(m), L.NumHAcceptors(m)
        v = int(sum([mw > 500, lp > 5, hbd > 5, hba > 10]))
        rec.append({
            "source": src, "smiles": Chem.MolToSmiles(m),
            "MW": round(mw, 2), "cLogP": round(lp, 2), "HBD": hbd, "HBA": hba,
            "violations": v, "scaffold": M.MurckoScaffoldSmiles(mol=m) or "(acyclic)",
            "pass_ro5": int(v <= 1), "_mol": m,
        })
    g = pd.DataFrame(rec)
    g["row_key"] = range(len(g))   # 같은 구조가 두 출처에서 나올 수 있으므로 행마다 고유 키

    # --- 용해도 ---
    X = np.array([feat(m) for m in g["_mol"]])
    g["pred_logS"] = np.round(sol_model.predict(X), 4)
    g["pass_logS"] = (g.pred_logS >= KEEP_LOGS).astype(int)

    # --- 활성 (Ro5·용해도 통과분만 계산: 자원 절약) ---
    sub = g[(g.pass_ro5 == 1) & (g.pass_logS == 1)].reset_index(drop=True)
    cache = EXP / "generated_screen.csv"
    if cache.exists():
        # 이미 계산한 예측이 있으면 다시 돌리지 않는다 (모델·입력이 같으면 결과도 같다).
        old = (pd.read_csv(cache)[["smiles", "pIC50_pred", "pIC50_sd"]]
               .dropna().drop_duplicates(subset="smiles"))
        if set(sub.smiles) <= set(old.smiles):
            print(f"  (기존 예측 재사용: {len(old)}건)")
            sub = sub.merge(old, on="smiles", how="left")
            sub["pass_pIC50"] = (sub.pIC50_pred >= PIC50_CUT).astype(int)
            return finish(g, sub, EXP, PIC50_CUT, KEEP_LOGS)
    print(f"  Ro5·용해도 통과 {len(sub)}개에 D-MPNN 적용")
    fz = featurizers.SimpleMoleculeMolGraphFeaturizer()
    dset = data.MoleculeDataset(
        [data.MoleculeDatapoint.from_smi(s) for s in sub.smiles], fz)
    dl = data.build_dataloader(dset, batch_size=128, shuffle=False)
    trainer = pl.Trainer(accelerator="cpu", devices=1, logger=False,
                         enable_progress_bar=False, enable_model_summary=False)
    P = np.vstack([torch.cat(trainer.predict(models.MPNN.load_from_checkpoint(c), dl))
                   .squeeze(-1).numpy() for c in ckpts])
    sub["pIC50_pred"] = np.round(P.mean(axis=0), 4)
    sub["pIC50_sd"] = np.round(P.std(axis=0), 4)
    sub["pass_pIC50"] = (sub.pIC50_pred >= PIC50_CUT).astype(int)
    return finish(g, sub, EXP, PIC50_CUT, KEEP_LOGS)


def finish(g, sub, EXP, PIC50_CUT, KEEP_LOGS):
    """출처별 집계와 파일 저장. 예측을 새로 했든 재사용했든 같은 경로를 탄다."""
    out = g.drop(columns=["_mol"]).merge(
        sub[["row_key", "pIC50_pred", "pIC50_sd", "pass_pIC50"]], on="row_key", how="left")
    out = out.sort_values("pIC50_pred", ascending=False)
    out.to_csv(EXP / "generated_screen.csv", index=False, encoding="utf-8-sig")

    # --- 출처별 집계 ---
    summary = {}
    for tag in ["prior", "focused"]:
        s = out[out.source == tag]
        n = len(s)
        n_ro5 = int(s.pass_ro5.sum())
        n_sol = int(((s.pass_ro5 == 1) & (s.pass_logS == 1)).sum())
        n_act = int((s.pass_pIC50 == 1).sum())
        summary[tag] = {
            "신규_분자": n,
            "Ro5_통과": n_ro5, "Ro5_통과율_%": round(n_ro5 / max(n, 1) * 100, 2),
            "용해도_통과": n_sol, "용해도_통과율_%": round(n_sol / max(n, 1) * 100, 2),
            f"pIC50_{PIC50_CUT}_이상": n_act,
            "최종_통과율_%": round(n_act / max(n, 1) * 100, 2),
            "활성통과율_용해도통과분대비_%": round(n_act / max(n_sol, 1) * 100, 2),
            "고유_골격_수": int(s.scaffold.nunique()),
            "pIC50_중앙값": round(float(s.pIC50_pred.median()), 3) if n_sol else None,
            "pIC50_최대": round(float(s.pIC50_pred.max()), 3) if n_sol else None,
        }
        print(f"  {tag:8s} {n:6d} → Ro5 {n_ro5} → logS {n_sol} → pIC50>={PIC50_CUT} {n_act}"
              f"  (골격 {s.scaffold.nunique()}종)")

    # --- ChEMBL 쪽 통과율 (같은 임계값) ---
    chembl_pred = pd.read_csv(EXP / "alk_pred_candidates.csv")
    counts = pd.read_csv(EXP / "counts.csv", encoding="utf-8-sig")
    n_chembl_sample = int(counts.loc[counts.stage == "고정 해시 표본", "n"].iloc[0])
    n_chembl_act = int((chembl_pred.pIC50_pred >= PIC50_CUT).sum())
    summary["chembl_표본"] = {
        "표본_분자": n_chembl_sample,
        "Ro5_통과": int(counts.loc[counts.stage == "Ro5 위반 ≤ 1", "n"].iloc[0]),
        "골격별_대표": int(counts.loc[counts.stage == "골격별 대표", "n"].iloc[0]),
        "용해도_통과": int(len(chembl_pred)),
        f"pIC50_{PIC50_CUT}_이상": n_chembl_act,
        "최종_통과율_%": round(n_chembl_act / n_chembl_sample * 100, 2),
        "pIC50_중앙값": round(float(chembl_pred.pIC50_pred.median()), 3),
        "pIC50_최대": round(float(chembl_pred.pIC50_pred.max()), 3),
    }

    meta = {
        "목적": "REINVENT 생성 분자가 ChEMBL 표본보다 ALK 후보를 더 자주 내놓는지 같은 기준으로 비교",
        "적용_기준": {"Ro5": "위반 <= 1", "용해도": f"예측 logS >= {KEEP_LOGS}",
                  "활성": f"예측 pIC50 >= {PIC50_CUT}"},
        "주의": "세 관문 모두 ChEMBL 후보에 쓴 것과 같은 모델·같은 임계값이다.",
        "출처별_집계": summary,
        "한계": (
            "전이학습 모델은 ALK 활성 분자를 학습했고 활성 예측 모델도 같은 ChEMBL 데이터로 "
            "학습했다. 두 모델이 같은 데이터를 봤으므로 통과율이 높게 나오는 것은 "
            "'실제 활성이 높다'가 아니라 '같은 화학 공간에 있다'로 읽어야 한다. "
            "이 비교는 탐색 공간 확장의 증거이지 활성의 증거가 아니다."
        ),
    }
    (EXP / "generated_screen_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'generated_screen.csv'}, {EXP/'generated_screen_meta.json'}")



if __name__ == "__main__":
    sys.exit(main())
