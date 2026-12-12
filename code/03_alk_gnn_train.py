"""
03_alk_gnn_train.py — ALK 활성(pIC50)을 예측하는 그래프 신경망(D-MPNN)을 학습한다.

입력 : experiment/alk_activity_dataset.csv        (01단계 산출물)
출력 : experiment/models/alk_dmpnn_seed{S}.ckpt   앙상블 구성원 가중치
        experiment/alk_gnn_metrics.json           성능·설정·분할 비교
        experiment/alk_gnn_test_predictions.csv   테스트셋 실측 vs 예측 (그림 원자료)

모델   Chemprop 2.3.1 D-MPNN (Directed Message Passing Neural Network)
       입력 분자 그래프(원자=노드, 결합=엣지) → 출력 pIC50 = -log10(IC50[M])
       최종 예측은 seed 3개 앙상블의 평균값.

분할 비교 — 성능을 부풀리지 않기 위해 두 분할을 모두 보고한다.
       scaffold_balanced : 같은 Bemis-Murcko 골격은 한쪽에만 간다. "처음 보는 계열" 성능.
       random            : 무작위. 같은 계열이 양쪽에 섞여 값이 높게 나온다.
       후보 선별에는 보수적인 scaffold 분할 모델을 쓴다.

대조군 RDKit 기술자 6개 + Random Forest (딥러닝 아님). GNN을 쓸 이유가 있는지 확인한다.
"""

import csv
import json
import sys

# Windows 콘솔(cp949)에서도 한글/기호가 깨지지 않게 한다.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from lightning import pytorch as pl
from rdkit import Chem, RDLogger
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

from chemprop import data, featurizers, models, nn

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
MODELS = EXP / "models"
MODELS.mkdir(parents=True, exist_ok=True)

SPLIT_SIZES = (0.8, 0.1, 0.1)
SPLIT_SEED = 13
ENSEMBLE_SEEDS = [13, 29, 47]
EPOCHS = 60
BATCH = 64


def scores(true, pred):
    return {
        "RMSE": round(float(root_mean_squared_error(true, pred)), 4),
        "MAE": round(float(mean_absolute_error(true, pred)), 4),
        "R2": round(float(r2_score(true, pred)), 4),
    }


def rdkit_feats(smis):
    from rdkit.Chem import Crippen
    from rdkit.Chem import Descriptors as D
    from rdkit.Chem import Lipinski as L

    rows = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        rows.append([D.MolWt(m), Crippen.MolLogP(m), L.NumHDonors(m),
                     L.NumHAcceptors(m), D.TPSA(m), L.NumRotatableBonds(m)])
    return np.array(rows)


def train_one(tr_d, va_d, te_d, seed, tag, save=False):
    """D-MPNN 1개를 학습하고 테스트셋 예측값을 돌려준다.

    같은 이름의 체크포인트가 이미 있으면 다시 학습하지 않고 그것을 쓴다.
    seed 와 분할이 고정되어 있으므로 결과는 같다. (중단 후 이어서 돌릴 때 쓴다.)
    """
    pl.seed_everything(seed, workers=True)
    fz = featurizers.SimpleMoleculeMolGraphFeaturizer()
    tr_ds = data.MoleculeDataset(tr_d, fz)
    scaler = tr_ds.normalize_targets()           # 학습셋 통계로만 표준화
    va_ds = data.MoleculeDataset(va_d, fz)
    va_ds.normalize_targets(scaler)
    te_ds = data.MoleculeDataset(te_d, fz)

    tr_dl = data.build_dataloader(tr_ds, batch_size=BATCH, seed=seed)
    va_dl = data.build_dataloader(va_ds, batch_size=BATCH, shuffle=False)
    te_dl = data.build_dataloader(te_ds, batch_size=BATCH, shuffle=False)

    mp = nn.BondMessagePassing(depth=3, d_h=300)
    ffn = nn.RegressionFFN(
        n_tasks=1, input_dim=mp.output_dim, hidden_dim=300, n_layers=2,
        output_transform=nn.UnscaleTransform.from_standard_scaler(scaler),
    )
    model = models.MPNN(mp, nn.MeanAggregation(), ffn, batch_norm=True,
                        metrics=[nn.metrics.RMSE(), nn.metrics.MAE(), nn.metrics.R2Score()])

    name = f"alk_dmpnn_{tag}_seed{seed}"
    existing = MODELS / f"{name}.ckpt"
    n_param = sum(p.numel() for p in model.parameters())
    if existing.exists():
        print(f"    (기존 체크포인트 재사용: {existing.name})")
        best = models.MPNN.load_from_checkpoint(existing)
        trainer = pl.Trainer(accelerator="cpu", devices=1, logger=False,
                             enable_progress_bar=False, enable_model_summary=False)
        pred = torch.cat(trainer.predict(best, te_dl)).squeeze(-1).numpy()
        return pred, n_param, str(existing)

    ckpt = pl.callbacks.ModelCheckpoint(
        dirpath=str(MODELS), filename=name, monitor="val_loss", mode="min",
        save_top_k=1, enable_version_counter=False,
    )
    trainer = pl.Trainer(
        accelerator="cpu", devices=1, max_epochs=EPOCHS, deterministic=True,
        callbacks=[ckpt, pl.callbacks.EarlyStopping(monitor="val_loss", patience=15, mode="min")],
        enable_progress_bar=False, logger=False, enable_model_summary=False,
    )
    trainer.fit(model, tr_dl, va_dl)
    best = models.MPNN.load_from_checkpoint(ckpt.best_model_path)
    pred = torch.cat(trainer.predict(best, te_dl)).squeeze(-1).numpy()
    return pred, n_param, ckpt.best_model_path


def build_split(points, mols, how):
    tr_i, va_i, te_i = data.make_split_indices(mols, how, SPLIT_SIZES, seed=SPLIT_SEED)
    tr_d, va_d, te_d = data.split_data_by_indices(points, tr_i, va_i, te_i)
    return tr_d[0], va_d[0], te_d[0]


def main():
    df = pd.read_csv(EXP / "alk_activity_dataset.csv")
    print(f"[03] ALK D-MPNN 학습 - 입력 분자 {len(df)}개")

    ys = df[["pIC50"]].to_numpy(dtype=float)
    points = [data.MoleculeDatapoint.from_smi(s, y, name=c)
              for s, y, c in zip(df.smiles, ys, df.chembl_id)]
    mols = [p.mol for p in points]

    out = {}
    for how in ["scaffold_balanced", "random"]:
        tr_d, va_d, te_d = build_split(points, mols, how)
        truth = np.array([p.y[0] for p in te_d])
        tr_smis = [Chem.MolToSmiles(p.mol) for p in tr_d]
        te_smis = [Chem.MolToSmiles(p.mol) for p in te_d]
        print(f"  [{how}] 학습 {len(tr_d)} · 검증 {len(va_d)} · 테스트 {len(te_d)}")

        members, n_param, paths = [], 0, []
        for s in ENSEMBLE_SEEDS:
            p, n_param, path = train_one(tr_d, va_d, te_d, s, how, save=True)
            members.append(p)
            paths.append(Path(path).name)
            print(f"    seed {s}: {scores(truth, p)}")
        ens = np.mean(members, axis=0)

        rf = RandomForestRegressor(n_estimators=300, random_state=SPLIT_SEED, n_jobs=-1)
        rf.fit(rdkit_feats(tr_smis), [float(p.y[0]) for p in tr_d])
        rf_pred = rf.predict(rdkit_feats(te_smis))

        out[how] = {
            "학습": len(tr_d), "검증": len(va_d), "테스트": len(te_d),
            "D-MPNN_단일_seed별": [scores(truth, p) for p in members],
            "D-MPNN_앙상블_3seed": scores(truth, ens),
            "대조군_RandomForest_기술자6": scores(truth, rf_pred),
            "파라미터_수": n_param,
            "체크포인트": [p for p in paths if p],
        }
        print(f"    앙상블: {out[how]['D-MPNN_앙상블_3seed']}  |  RF: {out[how]['대조군_RandomForest_기술자6']}")

        if how == "scaffold_balanced":
            with (EXP / "alk_gnn_test_predictions.csv").open("w", encoding="utf-8-sig", newline="") as f:
                w = csv.writer(f)
                w.writerow(["chembl_id", "smiles", "pIC50_true", "pIC50_pred_ensemble"])
                for p, t, pr in zip(te_d, truth, ens):
                    w.writerow([p.name, Chem.MolToSmiles(p.mol),
                                round(float(t), 4), round(float(pr), 4)])

    meta = {
        "모델": "Chemprop 2.3.1 D-MPNN (Directed Message Passing Neural Network)",
        "역할": "후보 분자의 ALK 억제 활성 pIC50 예측 (회귀)",
        "입력": "분자 그래프 (원자=노드, 결합=엣지). Chemprop 기본 featurizer.",
        "출력": "pIC50 = -log10(IC50[M]). 클수록 활성이 높은 방향.",
        "학습_데이터": {
            "출처": "ChEMBL 37 / target CHEMBL4247 (사람 ALK), IC50, assay_type=B, pchembl 보유",
            "분자_수": int(len(df)),
            "pIC50_범위": [float(df.pIC50.min()), float(df.pIC50.max())],
            "pIC50_중앙값": float(df.pIC50.median()),
        },
        "앙상블": {"seed": ENSEMBLE_SEEDS, "결합방식": "예측값 산술평균"},
        "하이퍼파라미터": {
            "message_passing": "BondMessagePassing(depth=3, d_h=300)",
            "aggregation": "mean", "ffn": "2 layer, hidden 300", "batch_size": BATCH,
            "max_epochs": EPOCHS, "early_stopping": "val_loss patience 15",
            "분할_seed": SPLIT_SEED, "분할_비율": list(SPLIT_SIZES), "장치": "CPU",
        },
        "분할별_성능": out,
        "선택": "후보 선별에는 scaffold_balanced 앙상블을 쓴다 (보수적).",
        "한계": (
            "scaffold 분할 성능이 random 분할보다 낮은 것은 정상이며, 처음 보는 계열에 대한 "
            "예측 오차가 이 값이라는 뜻이다. 예측 pIC50은 실험 측정값이 아니고 결합을 증명하지 않는다. "
            "ChEMBL 무작위 표본은 학습 데이터와 화학적으로 멀어 실제 오차는 이 값보다 클 수 있다."
        ),
    }
    (EXP / "alk_gnn_metrics.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'alk_gnn_metrics.json'}")


if __name__ == "__main__":
    sys.exit(main())
