# -*- coding: utf-8 -*-
"""25. 세 출처를 합치고, 아직 ADMET 을 돌리지 않은 분자에만 ADMET 을 적용한다.

세 출처
    ChEMBL 37   : 논문에 보고된 분자 (이미 ADMET 계산 완료)
    ZINC20      : 구매 가능한 카탈로그
    REINVENT RL : 점수 함수를 보고 만들어 간 분자

같은 관문을 통과한 분자만 합친다. 출처가 다르다고 기준을 바꾸면 비교가 성립하지 않는다.

입력 : alk_pred_consensus.csv, zinc_candidates.csv, rl_candidates.csv
출력 : experiment/admet_gate_all.csv, experiment/merged_sources_meta.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
CHUNK = 2000

SOURCES = [("ChEMBL", "alk_pred_consensus.csv"),
           ("ZINC", "zinc_candidates.csv"),
           ("REINVENT_RL", "rl_candidates.csv")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=0.0)
    minutes = ap.parse_args().minutes

    frames = []
    for name, f in SOURCES:
        p = EXP / f
        if not p.exists():
            print(f"  (없음: {f})")
            continue
        d = pd.read_csv(p)
        d["source"] = name
        keep = [c for c in ["id", "smiles", "source", "pred_logS", "pIC50_pred",
                            "pIC50_sd", "pIC50_ecfp"] if c in d.columns]
        frames.append(d[keep])
        print(f"  {name}: {len(d):,}")
    allc = pd.concat(frames, ignore_index=True).drop_duplicates("smiles")
    print(f"[25] 합계 {len(allc):,}개 (중복 구조 제거 후)")

    # 이미 계산한 ADMET 은 다시 돌리지 않는다.
    done = pd.read_csv(EXP / "admet_gate.csv")
    have = set(done.smiles)
    todo = allc[~allc.smiles.isin(have)].reset_index(drop=True)
    print(f"     ADMET 이미 있음 {len(allc)-len(todo):,} · 새로 할 것 {len(todo):,} "
          f"(약 {len(todo)/42/60:.0f}분)")

    parts = EXP / "admet_parts_all"
    parts.mkdir(exist_ok=True)
    prog = parts / "progress.json"
    pos = json.loads(prog.read_text(encoding="utf-8"))["done"] if prog.exists() else 0
    deadline = time.time() + minutes * 60 if minutes else None

    if pos < len(todo):
        from admet_ai import ADMETModel
        model = ADMETModel()
        while pos < len(todo):
            chunk = todo.iloc[pos:pos + CHUNK].reset_index(drop=True)
            pred = model.predict(smiles=chunk.smiles.tolist()).reset_index(drop=True)
            pd.concat([chunk, pred], axis=1).to_csv(
                parts / f"a_{pos:08d}.csv", index=False, encoding="utf-8-sig")
            pos += len(chunk)
            prog.write_text(json.dumps({"done": pos}), encoding="utf-8")
            print(f"  {pos:>7,}/{len(todo):,}")
            if deadline and time.time() > deadline:
                print("  (시간이 되어 멈춘다. 다시 부르면 이어서 한다.)")
                return 0

    # 관문 적용 (06단계와 같은 기준)
    spec = importlib_load()
    new = (pd.concat([pd.read_csv(f) for f in sorted(parts.glob("a_*.csv"))],
                     ignore_index=True) if any(parts.glob("a_*.csv")) else pd.DataFrame())
    old = done.merge(allc[["smiles", "source"]], on="smiles", how="inner")
    both = pd.concat([old, new], ignore_index=True)

    gate_cols = {}
    for ep, _, cond, _ in spec.GATE:
        gate_cols[f"pass_{ep}"] = both[ep].apply(lambda v, c=cond: int(spec.passes(v, c)))
    g = pd.DataFrame(gate_cols)
    both["admet_pass_count"] = g.sum(axis=1)
    both["admet_all_pass"] = (g.sum(axis=1) == len(spec.GATE)).astype(int)
    for c in g.columns:
        both[c] = g[c]
    both.to_csv(EXP / "admet_gate_all.csv", index=False, encoding="utf-8-sig")

    by = both.groupby("source").admet_all_pass.agg(["sum", "count"])
    print()
    for s, r in by.iterrows():
        print(f"     {s:12s} 통과 {int(r['sum']):>6,} / {int(r['count']):>7,} "
              f"({r['sum']/r['count']*100:5.1f}%)")

    meta = {
        "질문": "세 출처를 같은 기준으로 걸렀을 때 각각 얼마나 살아남는가?",
        "출처": {"ChEMBL": "논문에 보고된 분자", "ZINC": "구매 가능한 카탈로그",
               "REINVENT_RL": "점수 함수를 보고 만들어 간 분자"},
        "합친_기준": "세 출처 모두 용해도·두 활성 모델 합의·신뢰도 관문을 통과한 분자만 합쳤다",
        "ADMET_결과": {str(s): {"통과": int(r["sum"]), "대상": int(r["count"]),
                             "통과율_%": round(r["sum"] / r["count"] * 100, 2)}
                    for s, r in by.iterrows()},
        "합계": {"대상": int(len(both)), "전_항목_통과": int(both.admet_all_pass.sum())},
    }
    (EXP / "merged_sources_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'admet_gate_all.csv'}")
    return 0


def importlib_load():
    import importlib.util
    s = importlib.util.spec_from_file_location("_a", ROOT / "code" / "06_admet.py")
    m = importlib.util.module_from_spec(s)
    sys.modules["_a"] = m
    s.loader.exec_module(m)
    return m


if __name__ == "__main__":
    sys.exit(main())
