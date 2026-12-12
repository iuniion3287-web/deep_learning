# -*- coding: utf-8 -*-
"""14. 활성 모델의 '순위 매기기' 성능.

가상 스크리닝에서 모델에 바라는 일은 pIC50 값을 정확히 맞히는 것이 아니라,
활성 분자를 위쪽으로 올려놓는 것이다. 결정계수(R2)는 값 맞히기 지표라서
이 목적을 직접 재지 못한다. 그래서 세 가지를 따로 잰다.

  - Spearman 상관 : 순위를 얼마나 보존하는가
  - ROC-AUC       : 활성/비활성을 가르는 능력 (무작위 0.5)
  - 농축도(EF)    : 상위 x% 안에 활성 분자가 무작위 대비 몇 배 모였는가

판정 기준은 보고 전에 정해 둔다: 활성 = 실측 pIC50 >= 7.0 (스크리닝에 쓴 문턱과 같다).
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import roc_auc_score

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
ACTIVE_CUT = 7.0          # 스크리닝에 쓴 문턱과 같게 둔다
EF_FRACTIONS = [0.01, 0.05, 0.10, 0.20]


def enrichment(y_true_active, score, frac):
    """상위 frac 비율 안의 활성 비율 ÷ 전체 활성 비율."""
    n = len(score)
    k = max(1, int(round(n * frac)))
    order = np.argsort(-score)          # 점수 높은 순
    top_hits = y_true_active[order[:k]].sum()
    base = y_true_active.mean()
    if base == 0:
        return None
    return float((top_hits / k) / base)


def main():
    path = EXP / "alk_gnn_test_predictions.csv"
    d = pd.read_csv(path)
    d.columns = [c.strip().lstrip("﻿") for c in d.columns]
    y, p = d.pIC50_true.values, d.pIC50_pred_ensemble.values
    act = (y >= ACTIVE_CUT).astype(int)

    print(f"[14] 활성 모델 순위 성능 — 골격 분할 테스트 {len(d)}개")
    print(f"     활성 기준 pIC50 >= {ACTIVE_CUT}: 활성 {act.sum()}개 / 비활성 {len(act)-act.sum()}개")

    rho, pval = spearmanr(y, p)
    auc = roc_auc_score(act, p)
    efs = {f"상위_{int(f*100)}%": enrichment(act, p, f) for f in EF_FRACTIONS}
    # 농축도에는 천장이 있다. 전체의 68.7% 가 이미 활성이면 아무리 잘 골라도
    # 상위 구간의 활성 비율은 100% 를 넘을 수 없으므로 최대 농축도는 1/0.687 = 1.46 이다.
    # 이 값을 함께 적지 않으면 "1.46 배"를 낮은 수치로 잘못 읽게 된다.
    ef_max = float(1.0 / act.mean())

    print(f"     Spearman 순위상관 : {rho:.3f} (p={pval:.2g})")
    print(f"     ROC-AUC           : {auc:.3f}  (무작위 0.5)")
    print(f"     농축도 최대 가능값: {ef_max:.2f} 배 (테스트 세트의 {act.mean()*100:.1f}% 가 이미 활성)")
    for k, v in efs.items():
        if v:
            print(f"     농축도 {k:8s}  : {v:.2f} 배  (최대값 대비 {v/ef_max*100:.0f}%)")

    out = {
        "질문": "활성 모델은 활성 분자를 위쪽으로 올려놓는가?",
        "왜_이_지표인가": ("가상 스크리닝은 상위 몇 %만 다음 단계로 넘긴다. 따라서 값을 정확히 "
                     "맞히는 능력(R2)보다 순위를 제대로 매기는 능력이 중요하다. R2 가 낮아도 "
                     "순위 성능이 쓸 만하면 거르개로서는 제 몫을 한다."),
        "대상": f"골격 분할(scaffold_balanced) 테스트 세트 {len(d)}개 · 3seed 앙상블 예측",
        "활성_기준": f"실측 pIC50 >= {ACTIVE_CUT}",
        "활성_수": int(act.sum()),
        "비활성_수": int(len(act) - act.sum()),
        "Spearman_순위상관": round(float(rho), 3),
        "ROC_AUC": round(float(auc), 3),
        "농축도": {k: (round(v, 2) if v else None) for k, v in efs.items()},
        "농축도_최대_가능값": round(ef_max, 2),
        "농축도_최대값_대비_%": {k: (round(v / ef_max * 100) if v else None)
                          for k, v in efs.items()},
        "읽는_법": {
            "ROC_AUC": "0.5 는 무작위, 1.0 은 완벽. 0.7 이상이면 거르개로 쓸 만하다고 본다.",
            "농축도": ("상위 x% 안에 활성 분자가 무작위로 뽑을 때보다 몇 배 모였는지. 1.0 이면 무작위와 같다. "
                    "**주의: 테스트 세트에 활성이 많으면 농축도에 천장이 생긴다.** 여기서는 최대 1.46 배까지만 "
                    "가능하므로, 1.46 배는 낮은 값이 아니라 완벽한 값이다. 반드시 최대 가능값과 함께 읽어야 한다."),
        },
    }
    # --- 활성 모델과 도킹이 같은 방향을 가리키는가 ---
    # 원리가 다른 두 모델이 어긋나면, 최종 후보를 한쪽 점수만 믿고 고를 수 없다는 뜻이다.
    dock_path = EXP / "docking" / "docking_results.csv"
    if dock_path.exists():
        g = pd.read_csv(EXP / "admet_gate.csv")[["id", "pIC50_pred"]]
        dk = pd.read_csv(dock_path)
        dk.columns = [c.strip().lstrip("\ufeff") for c in dk.columns]
        m = dk.merge(g, on="id", how="left")
        mm = m.dropna(subset=["pIC50_pred", "affinity_kcal_per_mol"])
        r_aff, p_aff = pearsonr(mm.pIC50_pred, mm.affinity_kcal_per_mol)
        r_cnn, p_cnn = pearsonr(mm.pIC50_pred, mm.CNNaffinity)
        r_aff, r_cnn = float(r_aff), float(r_cnn)
        # 상관이 약하면 "어긋난다"가 아니라 "관계가 없다"로 읽어야 한다.
        if abs(r_aff) < 0.2 or p_aff > 0.05:
            verdict = ("뚜렷한 관계가 없다 — 두 모델이 서로 독립적인 근거를 준다. "
                       "한쪽 점수만으로는 다른 쪽을 짐작할 수 없으므로, 둘을 모두 요구하면 "
                       "근거가 겹치지 않고 쌓인다.")
        elif r_aff > 0:
            verdict = "두 모델이 어긋난다 — 기대와 반대 부호다"
        else:
            verdict = "두 모델이 같은 방향을 가리킨다"
        out_agree = {
            "비교한_후보_수": int(m.pIC50_pred.notna().sum()),
            "pIC50_대_affinity_상관": round(r_aff, 3),
            "pIC50_대_affinity_p값": round(float(p_aff), 3),
            "pIC50_대_CNNaffinity_상관": round(r_cnn, 3),
            "pIC50_대_CNNaffinity_p값": round(float(p_cnn), 3),
            "기대_방향": ("affinity 는 낮을수록, pIC50 은 높을수록 결합이 강하다. 두 모델이 같은 "
                      "방향이면 affinity 상관은 음수, CNNaffinity 상관은 양수여야 한다."),
            "판정": verdict,
            "뜻하는_바": ("활성 모델은 학습한 ALK 억제제와 닮은 구조를 높게 본다. 도킹은 결합부 "
                      "모양에 실제로 맞는지를 본다. 서로 다른 것을 보므로 점수가 따로 노는 것은 "
                      "이상한 일이 아니다. 중요한 것은 한쪽 점수가 높다고 다른 쪽도 높을 것이라 "
                      "짐작하면 안 된다는 점이다."),
        }
        out["활성예측과_도킹의_일치도"] = out_agree
        print(f"     [도킹 대조] pIC50 vs affinity 상관 {r_aff:+.3f} · "
              f"pIC50 vs CNNaffinity 상관 {r_cnn:+.3f} → {out_agree['판정']}")

    (EXP / "alk_gnn_ranking_metrics.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP / 'alk_gnn_ranking_metrics.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
