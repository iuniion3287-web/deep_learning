"""
05_predict_candidates.py — 용해도를 통과한 후보에 ALK 활성 GNN을 적용해 순위를 매긴다.

입력 : experiment/solubility.csv              04단계 통과 후보
        experiment/models/alk_dmpnn_scaffold_balanced_seed*.ckpt   03단계 앙상블
출력 : experiment/alk_pred_candidates.csv     후보별 예측 pIC50 (앙상블 평균·표준편차)
        experiment/alk_pred_meta.json         임계값과 통과 수

판정 기준 (보고서에 그대로 인용된다)
    예측 pIC50 >= 7.0  →  IC50 100 nM 이하에 해당하는 활성 방향.
    학습 데이터(ALK IC50 2,172개)의 중앙값이 7.47 이므로, 7.0 은 "학습 분포의 활성 쪽 절반"에
    해당하는 보수적 경계다. 임계값은 예측값이지 측정값이 아니므로 통과 수만으로 결론을 내지 않는다.

앙상블 표준편차(pIC50_sd)는 seed 3개의 불일치 정도이며, 값이 클수록 모델이 확신하지 못한다는 뜻이다.
"""

import csv
import json
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pathlib import Path

import numpy as np
import torch
from lightning import pytorch as pl

from chemprop import data, featurizers, models

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
MODELS = EXP / "models"
THRESHOLD = 7.0


def main():
    rows = [r for r in csv.DictReader((EXP / "solubility.csv").open(encoding="utf-8-sig"))
            if r["keep_logS_ge_neg4"] == "1"]
    print(f"[05] 용해도 통과 후보 {len(rows)}개에 ALK D-MPNN 적용")

    ckpts = sorted(MODELS.glob("alk_dmpnn_scaffold_balanced_seed*.ckpt"))
    if not ckpts:
        sys.exit("03단계 체크포인트가 없다. code/03_alk_gnn_train.py 를 먼저 돌린다.")
    print(f"  앙상블 구성원 {len(ckpts)}개: {[c.name for c in ckpts]}")

    fz = featurizers.SimpleMoleculeMolGraphFeaturizer()
    points = [data.MoleculeDatapoint.from_smi(r["smiles"], name=r["id"]) for r in rows]
    dset = data.MoleculeDataset(points, fz)
    dl = data.build_dataloader(dset, batch_size=128, shuffle=False)
    trainer = pl.Trainer(accelerator="cpu", devices=1, logger=False,
                         enable_progress_bar=False, enable_model_summary=False)

    preds = []
    for c in ckpts:
        m = models.MPNN.load_from_checkpoint(c)
        preds.append(torch.cat(trainer.predict(m, dl)).squeeze(-1).numpy())
    P = np.vstack(preds)
    mean, sd = P.mean(axis=0), P.std(axis=0)

    order = np.argsort(-mean)
    n_pass = int((mean >= THRESHOLD).sum())
    print(f"  예측 pIC50 >= {THRESHOLD}: {n_pass}개  (최대 {mean.max():.2f}, 중앙 {np.median(mean):.2f})")

    with (EXP / "alk_pred_candidates.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "smiles", "pred_logS", "pIC50_pred", "pIC50_sd", "keep_pIC50_ge_7"])
        for i in order:
            w.writerow([rows[i]["id"], rows[i]["smiles"], rows[i]["pred_logS"],
                        round(float(mean[i]), 4), round(float(sd[i]), 4),
                        int(mean[i] >= THRESHOLD)])

    meta = {
        "모델": "03단계 D-MPNN 앙상블 (scaffold_balanced 분할, seed 3개 평균)",
        "입력_후보": len(rows),
        "임계값": THRESHOLD,
        "임계값_근거": ("pIC50 7.0 = IC50 100 nM. 학습 데이터 중앙값 7.47 보다 낮게 잡은 보수적 경계."),
        "통과": n_pass,
        "예측_분포": {
            "min": round(float(mean.min()), 3), "median": round(float(np.median(mean)), 3),
            "max": round(float(mean.max()), 3), "mean": round(float(mean.mean()), 3),
        },
        "앙상블_불확실도": {
            "sd_중앙값": round(float(np.median(sd)), 3),
            "sd_최대": round(float(sd.max()), 3),
            "해석": "seed 간 표준편차. 크면 모델이 확신하지 못한다는 뜻이다.",
        },
        "한계": "예측 pIC50 은 실험값이 아니다. 학습 데이터는 ALK 저해제 계열에 치우쳐 있어, "
              "ChEMBL 무작위 표본처럼 먼 화학 공간에서는 오차가 테스트셋 성능보다 크다.",
    }
    (EXP / "alk_pred_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'alk_pred_candidates.csv'}")


if __name__ == "__main__":
    sys.exit(main())
