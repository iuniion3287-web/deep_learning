# -*- coding: utf-8 -*-
"""22. ZINC 분자에 용해도와 두 활성 모델을 적용한다.

ChEMBL 경로와 같은 모델, 같은 문턱을 쓴다. 출처가 다르다고 기준을 바꾸면 비교가 성립하지 않는다.

순서를 바꾼 이유 (계산자원)
    ChEMBL 경로는 용해도 → D-MPNN → (합의) 순서였다. 여기서는 용해도 → ECFP → D-MPNN 이다.
    ECFP+부스팅은 지문 계산과 트리 추론만 하므로 D-MPNN 보다 약 100배 빠르다.
    두 모델의 합의를 어차피 요구할 것이라면, 싼 모델로 먼저 떨어뜨리고 비싼 모델을
    살아남은 분자에만 돌리는 편이 같은 결과를 훨씬 적은 계산으로 얻는다.
    (합의는 교집합이므로 순서를 바꿔도 결과가 같다.)

입력 : experiment/zinc_screen/shard_*.csv
출력 : experiment/zinc_candidates.csv, experiment/zinc_activity_meta.json
"""
import argparse
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import joblib
import numpy as np
import pandas as pd
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as fpg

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
SRC = EXP / "zinc_screen"
THRESHOLD = 7.0
TRAIN_MAX = 10.0
MAX_SD = 1.0
BATCH = 20000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=8.0)
    minutes = ap.parse_args().minutes

    prog_path = EXP / "zinc_activity_progress.json"
    st = (json.loads(prog_path.read_text(encoding="utf-8")) if prog_path.exists()
          else {"stage": "cheap", "files_done": [], "logs_pass": 0, "ecfp_pass": 0,
                "gnn_done": 0, "final": 0, "read": 0})
    deadline = time.time() + minutes * 60 if minutes else None

    sol = joblib.load(EXP / "models" / "solubility_mlp.joblib")
    gb = joblib.load(EXP / "models" / "alk_ecfp_gb.joblib")
    gen = fpg.GetMorganGenerator(radius=gb["radius"], fpSize=gb["n_bits"])
    mid = EXP / "zinc_screen" / "cheap_pass"
    mid.mkdir(exist_ok=True)

    # --- 1단계: 용해도 + ECFP (둘 다 싸다) ---
    if st["stage"] == "cheap":
        done = set(st["files_done"])
        shards = [f for f in sorted(SRC.glob("shard_*.csv")) if f.name not in done]
        print(f"[22] ZINC 싼 관문 — 남은 조각 {len(shards)}")
        for sh in shards:
            d = pd.read_csv(sh)
            st["read"] += len(d)
            d["pred_logS"] = sol["model"].predict(d[sol["features"]].to_numpy(dtype=np.float32))
            d = d[d.pred_logS >= sol["keep_logS"]]
            st["logs_pass"] += len(d)
            if len(d):
                X = np.zeros((len(d), gb["n_bits"]), dtype=np.uint8)
                for i, s in enumerate(d.smiles):
                    m = Chem.MolFromSmiles(s)
                    if m is not None:
                        X[i] = np.frombuffer(gen.GetFingerprintAsNumPy(m).tobytes(),
                                             dtype=np.uint8)
                d = d.assign(pIC50_ecfp=gb["model"].predict(X))
                d = d[d.pIC50_ecfp >= THRESHOLD]
            st["ecfp_pass"] += len(d)
            d.to_csv(mid / f"pass_{sh.name}", index=False, encoding="utf-8-sig")
            done.add(sh.name)
            st["files_done"] = sorted(done)
            prog_path.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
            print(f"  {sh.name}: 용해도 {st['logs_pass']:,} · ECFP {st['ecfp_pass']:,}")
            if deadline and time.time() > deadline:
                print("  (시간이 되어 멈춘다)")
                return 0
        st["stage"] = "gnn"
        prog_path.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")

    # --- 2단계: D-MPNN (비싸다. 살아남은 분자에만) ---
    pool = pd.concat([pd.read_csv(f) for f in sorted(mid.glob("pass_*.csv"))],
                     ignore_index=True)
    print(f"[22] D-MPNN 대상 {len(pool):,}개 (ECFP 통과분)")
    cks = sorted((EXP / "models").glob("alk_dmpnn_scaffold_balanced_seed*.ckpt"))
    out_dir = EXP / "zinc_screen" / "gnn_parts"
    out_dir.mkdir(exist_ok=True)

    while st["gnn_done"] < len(pool):
        lo, hi = st["gnn_done"], min(st["gnn_done"] + BATCH, len(pool))
        chunk = pool.iloc[lo:hi]
        preds = []
        for ck in cks:
            pts = [data.MoleculeDatapoint.from_smi(s) for s in chunk.smiles]
            dl = data.build_dataloader(data.MoleculeDataset(pts), shuffle=False,
                                       batch_size=64, num_workers=0)
            tr = pl.Trainer(accelerator="cpu", devices=1, logger=False,
                            enable_progress_bar=False, enable_model_summary=False)
            preds.append(torch.cat(tr.predict(models.MPNN.load_from_checkpoint(ck), dl))
                         .squeeze(-1).numpy())
        P = np.stack(preds)
        c = chunk.copy()
        c["pIC50_pred"], c["pIC50_sd"] = P.mean(axis=0), P.std(axis=0)
        keep = c[(c.pIC50_pred >= THRESHOLD) & (c.pIC50_pred <= TRAIN_MAX)
                 & (c.pIC50_sd <= MAX_SD)]
        keep.to_csv(out_dir / f"gnn_{lo:08d}.csv", index=False, encoding="utf-8-sig")
        st["gnn_done"], st["final"] = hi, st["final"] + len(keep)
        prog_path.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
        print(f"  {st['gnn_done']:>7,}/{len(pool):,} · 합의 통과 {st['final']:,}")
        if deadline and time.time() > deadline:
            print("  (시간이 되어 멈춘다)")
            return 0

    final = pd.concat([pd.read_csv(f) for f in sorted(out_dir.glob("gnn_*.csv"))],
                      ignore_index=True).sort_values("pIC50_pred", ascending=False)
    final = final.rename(columns={"zinc_id": "id"}).reset_index(drop=True)
    final.to_csv(EXP / "zinc_candidates.csv", index=False, encoding="utf-8-sig")

    meta = {
        "질문": "ZINC 에서도 두 활성 모델이 모두 인정하는 후보가 나오는가?",
        "같은_기준": "ChEMBL 경로와 같은 모델·같은 문턱(logS >= -4.0, 두 모델 모두 pIC50 >= 7.0)",
        "순서를_바꾼_이유": ("ECFP+부스팅은 D-MPNN 보다 약 100배 빠르다. 합의는 교집합이므로 "
                      "순서를 바꿔도 결과가 같다. 싼 모델로 먼저 떨어뜨리면 비싼 모델의 "
                      "입력이 크게 줄어든다."),
        "단계별": {"읽은_분자": st["read"], "용해도_통과": st["logs_pass"],
                "ECFP_통과": st["ecfp_pass"], "두_모델_합의": int(len(final))},
        "신뢰도_관문": f"예측 pIC50 <= {TRAIN_MAX} 이고 seed 표준편차 <= {MAX_SD}",
    }
    (EXP / "zinc_activity_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  최종 {len(final):,}개 -> {EXP/'zinc_candidates.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
