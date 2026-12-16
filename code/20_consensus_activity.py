# -*- coding: utf-8 -*-
"""20. 두 활성 모델의 합의를 후보에 적용한다.

합의 관문
    D-MPNN 앙상블과 ECFP4+부스팅이 **둘 다** 예측 pIC50 7.0 이상으로 본 분자만 남긴다.
    두 모델은 입력 표현이 다르므로(학습된 그래프 표현 대 고정 지문) 틀리는 분자도 다르다.
    한쪽만 높게 본 분자는 그 모델 특유의 실수일 수 있다.

합의를 여기에 두는 이유
    D-MPNN 관문을 이미 통과한 후보에만 적용하므로 결과는 기존 후보의 부분집합이다.
    따라서 ADMET 을 다시 계산할 필요가 없다 (이미 92,816개 전부 계산해 두었다).

입력 : experiment/alk_pred_candidates.csv, experiment/models/alk_ecfp_gb.joblib
출력 : experiment/alk_pred_consensus.csv, experiment/consensus_meta.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as fpg

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
THRESHOLD = 7.0
CHUNK = 20000


def main():
    b = joblib.load(EXP / "models" / "alk_ecfp_gb.joblib")
    model, n_bits, radius = b["model"], b["n_bits"], b["radius"]
    gen = fpg.GetMorganGenerator(radius=radius, fpSize=n_bits)

    d = pd.read_csv(EXP / "alk_pred_candidates.csv")
    print(f"[20] 합의 관문 — D-MPNN 통과 후보 {len(d):,}개에 두 번째 모델 적용")

    preds = np.full(len(d), np.nan)
    for lo in range(0, len(d), CHUNK):
        sub = d.iloc[lo:lo + CHUNK]
        X = np.zeros((len(sub), n_bits), dtype=np.uint8)
        idx = []
        for i, s in enumerate(sub.smiles):
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            X[i] = np.frombuffer(gen.GetFingerprintAsNumPy(m).tobytes(), dtype=np.uint8)
            idx.append(i)
        p = model.predict(X)
        p[[i for i in range(len(sub)) if i not in set(idx)]] = np.nan
        preds[lo:lo + len(sub)] = p
        print(f"  {min(lo+CHUNK, len(d)):>7,}/{len(d):,}")

    d["pIC50_ecfp"] = preds
    d["pass_consensus"] = ((d.pIC50_ecfp >= THRESHOLD) & (d.pIC50_pred >= THRESHOLD)).astype(int)
    keep = d[d.pass_consensus == 1].reset_index(drop=True)
    keep.to_csv(EXP / "alk_pred_consensus.csv", index=False, encoding="utf-8-sig")

    r = float(np.corrcoef(d.pIC50_pred, d.pIC50_ecfp.fillna(d.pIC50_ecfp.mean()))[0, 1])
    meta = {
        "질문": "원리가 다른 두 활성 모델이 모두 높게 본 분자는 몇 개인가?",
        "관문": f"D-MPNN 앙상블과 ECFP4+부스팅이 둘 다 예측 pIC50 >= {THRESHOLD}",
        "왜_합의인가": ("활성 판정이 한 모델에 의존하면 그 모델의 실수가 그대로 통과한다. "
                   "입력 표현이 다른 두 모델이 서로 다른 실수를 하므로, 둘 다 높게 본 분자는 "
                   "한쪽만 높게 본 분자보다 근거가 두텁다."),
        "입력": int(len(d)),
        "합의_통과": int(len(keep)),
        "합의_통과율_%": round(len(keep) / len(d) * 100, 2),
        "한쪽만_통과": int((d.pIC50_pred >= THRESHOLD).sum() - len(keep)),
        "후보에서_두_모델_예측_상관": round(r, 3),
        "주의": ("이 상관은 후보(학습 분포 밖)에서 잰 값이다. 테스트셋에서 잰 0.851 보다 낮다면 "
               "모델이 학습 분포 밖에서 더 많이 갈린다는 뜻이다."),
        "ADMET_재계산_불필요": ("합의 통과분은 D-MPNN 통과분의 부분집합이므로 이미 계산한 "
                        "ADMET 결과를 그대로 쓸 수 있다."),
    }
    (EXP / "consensus_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
    print(f"  합의 통과 {len(keep):,} / {len(d):,} ({len(keep)/len(d)*100:.1f}%)")
    print(f"  후보에서 두 모델 예측 상관 {r:.3f} (테스트셋에서는 0.851)")
    print(f"  -> {EXP/'alk_pred_consensus.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
