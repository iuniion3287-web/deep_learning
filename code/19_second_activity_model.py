# -*- coding: utf-8 -*-
"""19. 원리가 다른 두 번째 활성 모델을 만들고, 두 모델의 합의를 본다.

왜 필요한가
    지금까지 활성 판정은 D-MPNN 하나에 의존했다. Random Forest 는 대조군으로만 썼고
    판정에 참여하지 않았다. 한 모델이 틀리면 그대로 통과한다.
    여기서는 입력 표현이 아예 다른 모델을 만들어 둘의 합의를 요구한다.
      D-MPNN : 분자 그래프를 따라 메시지를 전달해 표현을 학습한다 (학습된 표현)
      ECFP + 부스팅 : 반지름 2 원형 지문으로 부분구조 존재 여부를 세고 트리로 나눈다 (고정 표현)
    표현 방식이 다르면 틀리는 분자도 다르다. 둘 다 높게 본 분자는 근거가 겹치지 않고 쌓인다.

공정한 비교
    D-MPNN 이 쓴 골격 분할 테스트셋(alk_gnn_test_predictions.csv 의 217개)을 그대로 쓴다.
    학습에는 그 테스트셋에 없는 분자만 쓴다. 같은 자로 재야 비교가 성립한다.

입력 : experiment/alk_activity_dataset.csv, experiment/alk_gnn_test_predictions.csv
출력 : experiment/second_model_metrics.json
        experiment/models/alk_ecfp_gb.joblib
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as fpg
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
SEED = 13
N_BITS = 2048
RADIUS = 2
ACTIVE_CUT = 7.0


def featurize(smiles_list):
    gen = fpg.GetMorganGenerator(radius=RADIUS, fpSize=N_BITS)
    X = np.zeros((len(smiles_list), N_BITS), dtype=np.uint8)
    ok = []
    for i, s in enumerate(smiles_list):
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        X[i] = np.frombuffer(gen.GetFingerprintAsNumPy(m).tobytes(), dtype=np.uint8)
        ok.append(i)
    return X, ok


def main():
    data = pd.read_csv(EXP / "alk_activity_dataset.csv")
    test = pd.read_csv(EXP / "alk_gnn_test_predictions.csv")
    test.columns = [c.strip().lstrip("﻿") for c in test.columns]
    test_ids = set(test.chembl_id)

    train = data[~data.chembl_id.isin(test_ids)].reset_index(drop=True)
    print(f"[19] 두 번째 활성 모델 — 학습 {len(train)} · 테스트 {len(test)} "
          f"(D-MPNN 과 같은 골격 분할 테스트셋)")

    Xtr, _ = featurize(train.smiles.tolist())
    Xte, _ = featurize(test.smiles.tolist())
    model = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.06,
                                          max_depth=None, random_state=SEED)
    model.fit(Xtr, train.pIC50.values)
    pred = model.predict(Xte)

    y = test.pIC50_true.values
    dmpnn = test.pIC50_pred_ensemble.values
    act = (y >= ACTIVE_CUT).astype(int)

    def score(p):
        return {
            "RMSE": round(float(np.sqrt(((p - y) ** 2).mean())), 4),
            "MAE": round(float(mean_absolute_error(y, p)), 4),
            "R2": round(float(r2_score(y, p)), 4),
            "ROC_AUC": round(float(roc_auc_score(act, p)), 4),
            "Spearman": round(float(spearmanr(y, p).statistic), 4),
        }

    s_new, s_gnn = score(pred), score(dmpnn)
    both = score((pred + dmpnn) / 2)
    agree = float(np.corrcoef(pred, dmpnn)[0, 1])

    print(f"     ECFP4+부스팅  R² {s_new['R2']:.3f} · ROC-AUC {s_new['ROC_AUC']:.3f}")
    print(f"     D-MPNN        R² {s_gnn['R2']:.3f} · ROC-AUC {s_gnn['ROC_AUC']:.3f}")
    print(f"     두 모델 평균   R² {both['R2']:.3f} · ROC-AUC {both['ROC_AUC']:.3f}")
    print(f"     두 모델 예측 상관 {agree:.3f}")

    joblib.dump({"model": model, "n_bits": N_BITS, "radius": RADIUS},
                EXP / "models" / "alk_ecfp_gb.joblib")

    out = {
        "질문": "원리가 다른 두 번째 모델을 더하면 판정이 더 믿을 만해지는가?",
        "왜_두_번째_모델인가": (
            "활성 판정이 D-MPNN 하나에 의존하면 그 모델이 틀린 분자는 그대로 통과한다. "
            "입력 표현이 다른 모델을 더해 둘의 합의를 요구하면, 한쪽만 높게 본 분자를 걸러낼 수 있다."),
        "두_모델의_차이": {
            "D-MPNN": "분자 그래프에서 결합을 따라 메시지를 전달해 표현을 학습한다 (표현을 배운다)",
            "ECFP4+HistGradientBoosting": f"반지름 {RADIUS} 원형 지문 {N_BITS}비트로 부분구조 존재 여부를 세고 트리로 나눈다 (표현이 고정이다)",
        },
        "같은_테스트셋": f"D-MPNN 이 쓴 골격 분할 테스트셋 {len(test)}개. 학습에는 이 분자를 쓰지 않았다.",
        "성능": {"ECFP4+부스팅": s_new, "D-MPNN_3seed앙상블": s_gnn, "두_모델_평균": both},
        "두_모델_예측_상관": round(agree, 3),
        "해석": ("상관이 1 에 가까우면 같은 것을 보는 셈이라 합의를 요구해도 얻는 것이 적다. "
               "낮을수록 서로 다른 실수를 하므로 합의가 의미를 가진다."),
    }
    (EXP / "second_model_metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'second_model_metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
