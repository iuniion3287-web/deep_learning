"""
06_admet.py — ADMET-AI 로 흡수·대사·독성 위험을 예측하고 안전 관문을 통과시킨다.

입력 : experiment/alk_pred_candidates.csv   05단계 활성 예측 결과
출력 : experiment/admet_predictions.csv     후보별 전체 엔드포인트 예측값
        experiment/admet_gate.csv           관문 항목만 추린 표 + 통과 여부
        experiment/admet_meta.json          모델·판정 기준·단계별 수

모델 : ADMET-AI 2.0.1 (Swanson et al., Bioinformatics 2024)
        TDC(Therapeutics Data Commons) 41개 ADMET 과제를 한 번에 푸는 Chemprop-RDKit
        다중작업 모델. 사전학습 가중치를 그대로 쓰고 추가 학습은 하지 않는다 (추론 전용).

중요 — 엔드포인트마다 '양성'의 뜻이 다르다. 아래 표의 방향 열에 그대로 적어 둔다.
        해로움 : 값이 클수록 나쁘다 (hERG 차단, 간독성, 변이원성 ...)
        이로움 : 값이 클수록 좋다 (장흡수, 생체이용률 ...)
        경보   : 1이면 문제 구조가 들어 있다 (PAINS, BRENK)

적용 범위 : 활성 관문을 통과한 후보 전부에 적용한다.
        실측 처리량은 40 mol/s 라 92,816개를 돌려도 약 39분이다. 자를 이유가 없다.
        (이 파이프라인에서 실제로 비싼 계산은 도킹이다. GNINA 는 CPU 에서 분자당 17초라
         ADMET 통과분을 전부 도킹하면 약 79시간이 걸린다. 그래서 수를 줄여야 하는 곳은
         ADMET 이 아니라 도킹 앞이며, 거기서는 개수가 아니라 화학 기준으로 줄인다.)

중간에 멈춰도 된다. --minutes 로 정한 시간만 돌고 멈추며, 다시 부르면 이어서 한다.
"""

import argparse
import json
import sys
import time

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
TOP_N = None     # None 이면 후보 전부. 숫자로 자르지 않는다.
CHUNK = 2000     # 한 번에 예측할 분자 수 (약 50초 분량)

# (엔드포인트, 방향, 관문조건, 설명)
GATE = [
    ("hERG",               "해로움", ("<", 0.5), "hERG 칼륨통로 차단 확률 — 부정맥 위험"),
    ("DILI",               "해로움", ("<", 0.5), "약물유발 간손상 확률"),
    ("AMES",               "해로움", ("<", 0.5), "Ames 변이원성 양성 확률"),
    ("ClinTox",            "해로움", ("<", 0.5), "임상시험 독성 실패 확률"),
    ("Carcinogens_Lagunin", "해로움", ("<", 0.5), "발암성 양성 확률"),
    ("PAINS_alert",        "경보",   ("==", 0),  "빈번 위양성 구조 경보 개수"),
    ("BRENK_alert",        "경보",   ("==", 0),  "반응성·독성 작용기 경보 개수"),
    ("HIA_Hou",            "이로움", (">=", 0.5), "사람 장흡수 확률"),
    ("Bioavailability_Ma", "이로움", (">=", 0.5), "경구 생체이용률 확률"),
]
# 관문에는 넣지 않고 보고만 하는 항목 (참고용)
REPORT_ONLY = ["QED", "BBB_Martins", "Pgp_Broccatelli", "CYP3A4_Veith", "CYP2D6_Veith",
               "Caco2_Wang", "Solubility_AqSolDB", "LD50_Zhu", "Half_Life_Obach"]


def passes(value, cond):
    op, ref = cond
    if op == "<":
        return value < ref
    if op == ">=":
        return value >= ref
    return value == ref


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=0.0,
                    help="이 시간만큼만 돌고 멈춘다 (0 이면 끝까지)")
    minutes = ap.parse_args().minutes

    df = pd.read_csv(EXP / "alk_pred_candidates.csv")
    top = df if TOP_N is None else df.head(TOP_N)
    top = top.reset_index(drop=True)
    print(f"[06] ADMET-AI — 활성 관문 통과 후보 {len(top):,}개 "
          f"(pIC50 {top.pIC50_pred.min():.2f}~{top.pIC50_pred.max():.2f})")

    from admet_ai import ADMETModel

    parts = EXP / "admet_parts"
    parts.mkdir(exist_ok=True)
    prog = parts / "progress.json"
    done = json.loads(prog.read_text(encoding="utf-8"))["done"] if prog.exists() else 0
    deadline = time.time() + minutes * 60 if minutes else None

    if done < len(top):
        model = ADMETModel()
        cols = ["id", "smiles", "pred_logS", "pIC50_pred", "pIC50_sd"]
        while done < len(top):
            chunk = top.iloc[done:done + CHUNK].reset_index(drop=True)
            pred = model.predict(smiles=chunk.smiles.tolist()).reset_index(drop=True)
            pd.concat([chunk[cols], pred], axis=1).to_csv(
                parts / f"admet_{done:07d}.csv", index=False, encoding="utf-8-sig")
            done += len(chunk)
            prog.write_text(json.dumps({"done": done}), encoding="utf-8")
            print(f"  {done:>7,}/{len(top):,}")
            if deadline and time.time() > deadline:
                print("  (시간이 되어 멈춘다. 다시 부르면 이어서 한다.)")
                return 0

    out = pd.concat([pd.read_csv(f) for f in sorted(parts.glob("admet_*.csv"))],
                    ignore_index=True)
    out.to_csv(EXP / "admet_predictions.csv", index=False, encoding="utf-8-sig")

    missing = [e for e, *_ in GATE if e not in out.columns]
    if missing:
        sys.exit(f"ADMET-AI 출력에 없는 엔드포인트: {missing}")

    gate_cols = {}
    for ep, direction, cond, _ in GATE:
        gate_cols[f"pass_{ep}"] = out[ep].apply(lambda v: int(passes(v, cond)))
    gate = pd.DataFrame(gate_cols)
    out["admet_pass_count"] = gate.sum(axis=1)
    out["admet_all_pass"] = (gate.sum(axis=1) == len(GATE)).astype(int)

    keep = [c for c in ["id", "smiles", "pIC50_pred", "pred_logS"] + [e for e, *_ in GATE]
            + REPORT_ONLY if c in out.columns]
    tbl = pd.concat([out[keep], gate, out[["admet_pass_count", "admet_all_pass"]]], axis=1)
    tbl.to_csv(EXP / "admet_gate.csv", index=False, encoding="utf-8-sig")

    n_pass = int(out.admet_all_pass.sum())
    per_ep = {ep: int(gate[f"pass_{ep}"].sum()) for ep, *_ in GATE}
    print(f"  전 항목 통과: {n_pass} / {len(out)}")
    for ep, n in per_ep.items():
        print(f"    {ep:22s} 통과 {n:4d}  ({n/len(out)*100:5.1f}%)")

    meta = {
        "모델": "ADMET-AI 2.0.1 — TDC 41개 과제 다중작업 Chemprop-RDKit (사전학습 가중치, 추론 전용)",
        "참고문헌": "Swanson et al., ADMET-AI, Bioinformatics 40(7), 2024. https://admet.ai.greenstonebio.com/",
        "적용_대상": ("활성 관문을 통과한 후보 전부" if TOP_N is None
                  else f"활성 예측 상위 {TOP_N}개"),
        "적용_이유": ("실측 처리량 40 mol/s 로 후보 전부를 돌려도 약 39분이므로 자르지 않는다. "
                  "이 파이프라인에서 수를 줄여야 하는 곳은 ADMET 이 아니라 도킹 앞이다 "
                  "(GNINA 는 CPU 에서 분자당 17초라 ADMET 통과분 전부를 도킹하면 약 79시간)."),
        "관문_기준": [
            {"엔드포인트": ep, "방향": d, "조건": f"{c[0]} {c[1]}", "설명": desc,
             "통과_수": per_ep[ep]}
            for ep, d, c, desc in GATE
        ],
        "참고_항목": REPORT_ONLY,
        "결과": {"입력": len(out), "전_항목_통과": n_pass,
               "통과율": round(n_pass / len(out) * 100, 2)},
        "한계": (
            "모든 값은 분류 확률이지 실험 결과가 아니다. 임계값 0.5 는 관례적 기준이며 "
            "엔드포인트별 데이터 불균형을 보정하지 않았다. 전 항목을 통과했다는 것은 "
            "'안전하다'가 아니라 '이 모델들이 명백한 위험 신호를 내지 않았다'는 뜻이다."
        ),
    }
    (EXP / "admet_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'admet_gate.csv'}, {EXP/'admet_meta.json'}")


if __name__ == "__main__":
    sys.exit(main())
