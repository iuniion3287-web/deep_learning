"""
04_solubility_mlp.py — 수용해도(logS)를 예측해 물에 거의 녹지 않는 후보를 거른다.

입력 : data/delaney-processed.csv   ESOL 측정 데이터 1,128개 (학습용)
        experiment/audit.csv        02단계 골격별 대표 후보
출력 : experiment/solubility.csv        후보별 예측 logS·판정
        experiment/solubility_metrics.json  성능·설정·판정 기준
        experiment/solubility_test_predictions.csv  평가셋 실측 vs 예측 (그림 원자료)

모델 : scikit-learn MLPRegressor (은닉층 64-32), 입력은 RDKit 기술자 8개.
        딥러닝 중에서 가장 가벼운 축이며, 이 단계의 목적이 "거르기"이므로
        무거운 그래프 모델 대신 기술자 기반 MLP를 쓴다 (계산자원 제약을 반영한 선택).
출력 : 예측 logS = log10(mol/L). 클수록 잘 녹는 방향.
판정 : 예측 logS >= -4 이면 유지. (강의 W13 14장 기준을 그대로 따른다)

평가 : 골격(Bemis-Murcko) 그룹을 나눈 GroupShuffleSplit — 같은 골격이 학습·평가에
        함께 들어가지 않게 한다. MAE 는 평가셋 평균 절대오차(로그 단위)다.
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
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen
from rdkit.Chem import Descriptors as D
from rdkit.Chem import Lipinski as L
from rdkit.Chem.Scaffolds import MurckoScaffold as M
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GroupShuffleSplit
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
SEED = 13
KEEP_LOGS = -4.0
FEATURES = ["MolWt", "MolLogP", "NumHDonors", "NumHAcceptors",
            "TPSA", "NumRotatableBonds", "NumAromaticRings", "FractionCSP3"]


def feat(m):
    return [D.MolWt(m), Crippen.MolLogP(m), L.NumHDonors(m), L.NumHAcceptors(m),
            D.TPSA(m), L.NumRotatableBonds(m), L.NumAromaticRings(m), D.FractionCSP3(m)]


def main():
    print("[04] 용해도 MLP")
    # --- 학습 ---
    train = list(csv.DictReader((ROOT / "data" / "delaney-processed.csv").open(encoding="utf-8")))
    ms = [Chem.MolFromSmiles(r["smiles"]) for r in train]
    keep = [i for i, m in enumerate(ms) if m is not None]
    X = np.array([feat(ms[i]) for i in keep])
    y = np.array([float(train[i]["measured log solubility in mols per litre"]) for i in keep])
    groups = [M.MurckoScaffoldSmiles(mol=ms[i]) or "(acyclic)" for i in keep]
    print(f"  ESOL 학습 데이터 {len(y)}개 · 고유 골격 {len(set(groups))}개")

    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
                  .split(X, y, groups))
    model = make_pipeline(
        StandardScaler(),
        MLPRegressor(hidden_layer_sizes=(64, 32), early_stopping=True,
                     max_iter=2000, random_state=SEED),
    )
    model.fit(X[tr], y[tr])
    pred_te = model.predict(X[te])
    mae = mean_absolute_error(y[te], pred_te)
    rmse = root_mean_squared_error(y[te], pred_te)
    r2 = r2_score(y[te], pred_te)
    print(f"  학습 {len(tr)} · 평가 {len(te)} | MAE {mae:.3f} · RMSE {rmse:.3f} · R2 {r2:.3f}")

    # 08단계(생성 분자)에서 같은 모델을 재사용하기 위해 저장한다.
    import joblib

    (EXP / "models").mkdir(exist_ok=True)
    joblib.dump({"model": model, "features": FEATURES, "keep_logS": KEEP_LOGS},
                EXP / "models" / "solubility_mlp.joblib")

    with (EXP / "solubility_test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["compound_id", "logS_true", "logS_pred"])
        for i, p in zip(te, pred_te):
            w.writerow([train[keep[i]]["Compound ID"], round(float(y[i]), 4), round(float(p), 4)])

    # --- 후보 예측 ---
    rows = [r for r in csv.DictReader((EXP / "audit.csv").open(encoding="utf-8-sig"))
            if r["status"] == "representative"]
    mols = [Chem.MolFromSmiles(r["smiles"]) for r in rows]
    Xc = np.array([feat(m) for m in mols])
    pc = model.predict(Xc)
    order = np.argsort(-pc)
    n_keep = int((pc >= KEEP_LOGS).sum())
    print(f"  후보 {len(rows)}개 → 예측 logS >= {KEEP_LOGS}: {n_keep}개")

    with (EXP / "solubility.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "smiles", "pred_logS", "keep_logS_ge_neg4"])
        for i in order:
            w.writerow([rows[i]["id"], rows[i]["smiles"], round(float(pc[i]), 4),
                        int(pc[i] >= KEEP_LOGS)])

    meta = {
        "모델": "scikit-learn MLPRegressor (은닉층 64-32, early stopping)",
        "역할": "수용해도 logS 예측으로 거의 녹지 않는 후보를 제거",
        "입력": f"RDKit 기술자 {len(FEATURES)}개: {FEATURES}",
        "출력": "예측 logS = log10(mol/L), 클수록 잘 녹는 방향",
        "학습_데이터": {"이름": "ESOL (Delaney)", "파일": "data/delaney-processed.csv",
                   "분자_수": int(len(y)), "고유_골격_수": len(set(groups))},
        "평가": {
            "방식": "GroupShuffleSplit (Bemis-Murcko 골격 그룹 분리), test_size 0.2",
            "seed": SEED, "학습": int(len(tr)), "평가": int(len(te)),
            "MAE_log단위": round(float(mae), 4),
            "RMSE_log단위": round(float(rmse), 4),
            "R2": round(float(r2), 4),
        },
        "판정_기준": f"예측 logS >= {KEEP_LOGS} 이면 유지",
        "적용_결과": {"입력_후보": len(rows), "통과": n_keep, "제외": len(rows) - n_keep},
        "모델_선정_이유": (
            "거르기 단계는 수만 건을 통과시켜야 하므로 속도가 기준이다. "
            "기술자 8개 + 얕은 MLP 는 CPU 에서 수만 건을 수 초에 처리한다. "
            "정밀도가 필요한 활성 예측에는 더 무거운 그래프 모델(D-MPNN)을 따로 쓴다."
        ),
        "한계": (
            f"MAE {mae:.2f} log 단위이므로 임계값 {KEEP_LOGS} 근처 후보의 판정은 불확실하다. "
            "ESOL 은 1,128개의 소규모 측정 데이터이고, 염·결정형·pH 효과는 반영하지 않는다."
        ),
    }
    (EXP / "solubility_metrics.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'solubility.csv'}, {EXP/'solubility_metrics.json'}")


if __name__ == "__main__":
    sys.exit(main())
