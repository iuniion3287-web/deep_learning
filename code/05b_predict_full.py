# -*- coding: utf-8 -*-
"""05b. 용해도를 통과한 분자 전체에 ALK 활성 예측을 적용한다.

단일 모델로 먼저 거르지 않는 이유
    표본 4,000개로 재보니 1차 문턱을 6.0 으로 두면 앙상블 통과분의 0.7% 만 놓치지만
    53% 가 1차를 통과한다. 1차(20분) + 2차(33분) = 53분으로, 앙상블을 바로 돌리는
    61분과 8분 차이뿐이다. 근사를 들여오면서 얻는 것이 그만큼이라면 쓰지 않는다.

신뢰도 관문 (이 단계의 핵심)
    85만 개로 늘리니 2만 개 표본에서는 보이지 않던 문제가 드러났다. 학습 분포에서 먼
    분자에 모델이 pIC50 14.9 같은 값을 낸다. 학습 데이터의 최대값은 10.0 이고 pIC50 는
    -log10(IC50[M]) 이므로 14.9 는 IC50 가 10 fM 이라는 뜻이다. 물리적으로 말이 안 된다.
    그대로 두면 예측값 상위권이 이런 외삽으로 채워져 다음 단계가 전부 헛돈다.

    표본에서 재보니 예측값이 10 을 넘는 분자의 앙상블 표준편차 중앙값은 5.08 인데,
    나머지는 0.33 이다. 세 모델이 심하게 엇갈릴 때가 바로 외삽이다. 그래서 두 가지를
    함께 요구한다.
      (1) 예측값이 학습 데이터 범위 안에 있을 것 (pIC50 <= 10.0)
      (2) 세 seed 의 표준편차가 작을 것 (<= 1.0)
    통과했다는 말은 '활성이 있다'가 아니라 '모델이 아는 영역 안에서 높게 보았다'는 뜻이다.

입력 : experiment/solubility_full.csv
출력 : experiment/alk_pred_full.csv          앙상블 점수가 붙은 통과 분자
        experiment/alk_pred_candidates.csv    골격 중복 제거 후 (다음 단계 입력)
        experiment/alk_pred_meta.json
        experiment/full_predict_progress.json 이어서 돌리기용

사용: python code/05b_predict_full.py [--minutes 8]
"""
import argparse
import json
import sys
import time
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
from rdkit import Chem, RDLogger
from rdkit.Chem.Scaffolds import MurckoScaffold as M

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
THRESHOLD = 7.0          # 05단계와 같은 최종 문턱
TRAIN_MAX = 10.0         # 학습 데이터 pIC50 최대값 — 이를 넘으면 외삽으로 본다
MAX_SD = 1.0             # 3 seed 표준편차 상한 (표본 중앙값 0.34, 90분위 0.72)
BATCH = 20000            # 한 번에 추론할 분자 수 (작게 두어 중단 지점을 촘촘히 남긴다)
PER_SCAFFOLD = 3         # 골격당 남길 수 (02단계 본 런과 같다)


def ckpts():
    return sorted((EXP / "models").glob("alk_dmpnn_scaffold_balanced_seed*.ckpt"))


def predict(smiles, ck):
    """체크포인트 하나로 예측한다."""
    pts = [data.MoleculeDatapoint.from_smi(s) for s in smiles]
    dl = data.build_dataloader(data.MoleculeDataset(pts), shuffle=False,
                               batch_size=64, num_workers=0)
    m = models.MPNN.load_from_checkpoint(ck)
    tr = pl.Trainer(accelerator="cpu", devices=1, logger=False,
                    enable_progress_bar=False, enable_model_summary=False)
    return torch.cat(tr.predict(m, dl)).squeeze(-1).numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=8.0)
    a_minutes = ap.parse_args().minutes

    cks = ckpts()
    prog_path = EXP / "full_predict_progress.json"
    src = pd.read_csv(EXP / "solubility_full.csv")
    print(f"[05b] 활성 예측 대상 {len(src):,}개 · 체크포인트 {len(cks)}개")

    st = (json.loads(prog_path.read_text(encoding="utf-8"))
          if prog_path.exists() else {"done": 0, "kept": 0, "out_of_range": 0, "unstable": 0})
    deadline = time.time() + a_minutes * 60 if a_minutes else None

    part_dir = EXP / "full_screen" / "ens_parts"
    part_dir.mkdir(parents=True, exist_ok=True)

    while st["done"] < len(src):
        lo, hi = st["done"], min(st["done"] + BATCH, len(src))
        chunk = src.iloc[lo:hi]
        preds = np.stack([predict(chunk.smiles.tolist(), c) for c in cks])
        out = chunk.copy()
        out["pIC50_pred"] = preds.mean(axis=0)
        out["pIC50_sd"] = preds.std(axis=0)

        high = out[out.pIC50_pred >= THRESHOLD]
        st["out_of_range"] += int((high.pIC50_pred > TRAIN_MAX).sum())
        st["unstable"] += int(((high.pIC50_pred <= TRAIN_MAX) & (high.pIC50_sd > MAX_SD)).sum())
        keep = high[(high.pIC50_pred <= TRAIN_MAX) & (high.pIC50_sd <= MAX_SD)]
        keep.to_csv(part_dir / f"ens_{lo:08d}.csv", index=False, encoding="utf-8-sig")

        st["done"], st["kept"] = hi, st["kept"] + len(keep)
        prog_path.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  {st['done']:>8,}/{len(src):,} · 통과 {st['kept']:>7,} "
              f"· 범위밖 {st['out_of_range']:,} · 불안정 {st['unstable']:,}")
        if deadline and time.time() > deadline:
            print("  (시간이 되어 멈춘다. 다시 부르면 이어서 한다.)")
            return 0

    finalize(src, part_dir, st)
    return 0


def finalize(src, ens_dir, st):
    out = pd.concat([pd.read_csv(f) for f in sorted(ens_dir.glob("ens_*.csv"))],
                    ignore_index=True)
    out = out.sort_values("pIC50_pred", ascending=False).reset_index(drop=True)
    out.to_csv(EXP / "alk_pred_full.csv", index=False, encoding="utf-8-sig")

    # 활성 모델을 학습시킬 때 쓴 분자는 후보에서 뺀다. 전체 데이터베이스를 훑으면
    # 학습 분자 자신이 후보로 올라오는데, 그 예측값은 외운 값이라 후보로서 의미가 없다.
    train = pd.read_csv(EXP / "alk_activity_dataset.csv")
    train_ids, train_smi = set(train.chembl_id), set(train.smiles)
    canon = [Chem.MolToSmiles(Chem.MolFromSmiles(s)) if Chem.MolFromSmiles(s) else None
             for s in out.smiles]
    is_train = [(cid in train_ids) or (c in train_smi)
                for cid, c in zip(out.chembl_id, canon)]
    n_train = int(sum(is_train))
    out = out[[not t for t in is_train]].reset_index(drop=True)
    print(f"  학습에 쓴 분자 {n_train}개를 후보에서 제외했다")

    # 골격이 같은 분자를 여럿 남기면 뒤 단계가 같은 뼈대만 반복해서 본다.
    out["scaffold"] = [M.MurckoScaffoldSmiles(mol=Chem.MolFromSmiles(s)) or "(acyclic)"
                       for s in out.smiles]
    ded = out.groupby("scaffold", sort=False).head(PER_SCAFFOLD).reset_index(drop=True)
    ded = ded.rename(columns={"chembl_id": "id"})
    ded.to_csv(EXP / "alk_pred_candidates.csv", index=False, encoding="utf-8-sig")

    meta = {
        "모델": "03단계 D-MPNN 3-seed 앙상블 (scaffold_balanced). 재학습 없음.",
        "임계값": THRESHOLD,
        "대상": int(len(src)),
        "통과": int(len(out)),
        "학습분자_제외": n_train,
        "학습분자_제외_이유": ("전체 데이터베이스를 훑으면 활성 모델의 학습 분자 자신이 후보로 "
                       "올라온다. 그 예측값은 외운 값이므로 새 후보로 볼 수 없다."),
        "골격_중복_제거_후": int(len(ded)),
        "골격당_최대": PER_SCAFFOLD,
        "고유_골격_수": int(ded.scaffold.nunique()),
        "신뢰도_관문": {
            "학습범위_상한": TRAIN_MAX,
            "표준편차_상한": MAX_SD,
            "범위_밖이라_버림": int(st["out_of_range"]),
            "세_seed_가_엇갈려_버림": int(st["unstable"]),
            "근거": ("표본 4,000개에서 예측값이 10 을 넘는 분자의 앙상블 표준편차 중앙값은 5.08, "
                   "나머지는 0.33 이었다. 세 모델이 크게 엇갈리는 것이 곧 학습 분포 밖이라는 "
                   "신호다. pIC50 14.9 같은 값은 IC50 10 fM 을 뜻해 물리적으로 성립하지 않는다."),
            "뜻": "통과는 '활성이 있다'가 아니라 '모델이 아는 영역 안에서 높게 보았다'는 뜻이다.",
        },
        "통과율_%": round(len(out) / max(len(src), 1) * 100, 3),
    }
    (EXP / "alk_pred_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  pIC50 >= {THRESHOLD}: {len(out):,}개 → 골격 중복 제거 {len(ded):,}개 "
          f"(고유 골격 {ded.scaffold.nunique():,})")
    print(f"  -> {EXP/'alk_pred_candidates.csv'}")


if __name__ == "__main__":
    sys.exit(main())
