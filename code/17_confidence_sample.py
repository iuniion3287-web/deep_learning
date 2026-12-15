# -*- coding: utf-8 -*-
"""17. 신뢰도 관문을 그림으로 보이기 위한 표본을 만든다.

왜 따로 만드나
    05b 는 관문을 통과한 분자만 저장한다. 그래서 '관문에 걸린 분자가 어떤 모습이었는지'
    를 보여 줄 자료가 남지 않는다. 관문의 근거가 되는 현상(학습 범위를 넘는 예측과
    seed 간 불일치가 함께 나타난다)을 그림으로 보이려면 걸린 분자도 있어야 한다.
    전체를 다시 돌릴 이유는 없으므로 고정 seed 로 뽑은 표본에만 다시 계산한다.

입력 : experiment/solubility_full.csv
출력 : experiment/confidence_sample.csv  (예측 pIC50, seed 표준편차)
"""
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import numpy as np
import pandas as pd
import torch

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

torch.set_num_threads(2)
import lightning.pytorch as pl
from chemprop import data, models

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
N_SAMPLE = 5000
SEED = 13


def main():
    out_path = EXP / "confidence_sample.csv"
    cks = sorted((EXP / "models").glob("alk_dmpnn_scaffold_balanced_seed*.ckpt"))
    src = pd.read_csv(EXP / "solubility_full.csv")
    smp = src.sample(N_SAMPLE, random_state=SEED).reset_index(drop=True)
    print(f"[17] 신뢰도 관문 표본 {len(smp):,}개 · 체크포인트 {len(cks)}개")

    preds = []
    for ck in cks:
        pts = [data.MoleculeDatapoint.from_smi(s) for s in smp.smiles]
        dl = data.build_dataloader(data.MoleculeDataset(pts), shuffle=False,
                                   batch_size=64, num_workers=0)
        m = models.MPNN.load_from_checkpoint(ck)
        tr = pl.Trainer(accelerator="cpu", devices=1, logger=False,
                        enable_progress_bar=False, enable_model_summary=False)
        preds.append(torch.cat(tr.predict(m, dl)).squeeze(-1).numpy())
    P = np.stack(preds)

    out = pd.DataFrame({"chembl_id": smp.chembl_id, "smiles": smp.smiles,
                        "pIC50_pred": P.mean(axis=0), "pIC50_sd": P.std(axis=0)})
    out.to_csv(out_path, index=False, encoding="utf-8-sig")
    over = out.pIC50_pred > 10.0
    print(f"  학습 범위(10.0) 초과 {int(over.sum())}개 · "
          f"그 분자들의 sd 중앙값 {out.loc[over,'pIC50_sd'].median():.2f} "
          f"vs 나머지 {out.loc[~over,'pIC50_sd'].median():.2f}")
    print(f"  -> {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
