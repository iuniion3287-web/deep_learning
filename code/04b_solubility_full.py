# -*- coding: utf-8 -*-
"""04b. 용해도 MLP 를 Ro5 통과 분자 전체에 적용한다.

04단계에서 학습한 모델(experiment/models/solubility_mlp.joblib)을 그대로 쓴다. 다시 학습하지
않는다. 기술자는 02b 단계에서 이미 계산해 두었으므로 여기서는 행렬 연산만 하면 된다.
분자 하나를 다시 파싱하지 않기 때문에 수백만 개라도 몇 분이면 끝난다.

입력 : experiment/full_screen/shard_*.csv
출력 : experiment/solubility_full.csv       logS 통과 분자 (다음 단계 입력)
        experiment/solubility_full_meta.json
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
OUT = EXP / "full_screen"


def main():
    bundle = joblib.load(EXP / "models" / "solubility_mlp.joblib")
    model, feats, keep_logS = bundle["model"], bundle["features"], bundle["keep_logS"]

    shards = sorted(OUT.glob("shard_*.csv"))
    print(f"[04b] 용해도 예측 — 조각 {len(shards)}개")
    kept, n_in = [], 0
    for i, sh in enumerate(shards):
        d = pd.read_csv(sh)
        n_in += len(d)
        d["pred_logS"] = model.predict(d[feats].to_numpy(dtype=np.float32))
        kept.append(d[d.pred_logS >= keep_logS])
        if (i + 1) % 10 == 0 or i + 1 == len(shards):
            print(f"  {i+1}/{len(shards)} 조각 · 입력 {n_in:,} · 통과 "
                  f"{sum(len(k) for k in kept):,}")

    out = pd.concat(kept, ignore_index=True)
    out = out.sort_values("pred_logS", ascending=False).reset_index(drop=True)
    out.to_csv(EXP / "solubility_full.csv", index=False, encoding="utf-8-sig")

    meta = {
        "질문": "Ro5 를 통과한 분자 중 물에 거의 녹지 않는 것은 몇 개인가?",
        "모델": "04단계에서 학습한 MLP 를 그대로 쓴다 (재학습 없음, 추론 전용)",
        "판정_기준": f"예측 logS >= {keep_logS}",
        "적용_결과": {"입력": int(n_in), "통과": int(len(out)),
                  "통과율_%": round(len(out) / max(n_in, 1) * 100, 2)},
        "왜_이_자리인가": ("기술자는 앞 단계에서 이미 계산해 두었으므로 분자를 다시 파싱하지 않는다. "
                     "행렬 연산만 하면 되어 수백만 개도 몇 분이면 끝난다. 비싼 D-MPNN 앞에 "
                     "두어 입력 수를 줄이는 것이 목적이다."),
        "한계": "MAE 0.58 log 단위이므로 임계선 근처 분자의 판정은 뒤집힐 수 있다.",
    }
    (EXP / "solubility_full_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  통과 {len(out):,} / {n_in:,} ({len(out)/n_in*100:.1f}%)")
    print(f"  -> {EXP/'solubility_full.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
