"""
26_docking_by_source.py — 도킹 결과와 최종 후보를 '출처별'로 요약한다.

왜 필요한가
    docking_meta.json 의 `최저_affinity` 는 도킹한 분자 전체의 최저값이라 어느 출처(ChEMBL·ZINC·
    REINVENT 강화학습)에서 나왔는지 알려 주지 않는다. 보고서가 이 값을 'ChEMBL 경로 최고'로
    잘못 쓴 적이 있어서, 출처별 값을 계산한 파일을 따로 둔다.

입력   experiment/docking_shortlist.csv   (도킹 대상 251개와 출처)
       experiment/docking/docking_results.csv, docking_results_generated.csv
       experiment/final_candidates.csv, docking_meta.json
출력   experiment/docking_by_source.json

사용   python code/26_docking_by_source.py
"""

from __future__ import annotations

import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"


def cread(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main() -> None:
    shortlist = cread(EXP / "docking_shortlist.csv")
    source_of = {r["id"]: r.get("source", "") for r in shortlist}
    results = cread(EXP / "docking" / "docking_results.csv")
    meta = json.loads((EXP / "docking_meta.json").read_text(encoding="utf-8"))
    gate = None
    ref = meta.get("재도킹_검증", {}).get("crizotinib_affinity")

    per: dict[str, list[tuple[float, str]]] = {}
    for r in results:
        src = source_of.get(r["id"])
        if src is None:          # 지난 관문에서 도킹했지만 현재 도킹 대상(251개)이 아닌 분자
            continue
        per.setdefault(src, []).append((float(r["affinity_kcal_per_mol"]), r["id"]))

    # 도킹 관문 값은 key_numbers.json 의 문장에서 읽지 않고 final_candidates 의 pass_docking 으로 센다.
    final = cread(EXP / "final_candidates.csv")
    final_by_src = Counter(r.get("source", "") for r in final)
    scaffolds = [r.get("scaffold", "") for r in final if r.get("scaffold")]

    # 최종 후보끼리 얼마나 닮았는가: ECFP4(반지름 2, 2048비트) Tanimoto 의 쌍별 평균·최대.
    # 골격이 문자열로는 모두 달라도 같은 계열일 수 있어서, 골격 수와 따로 본다.
    from itertools import combinations

    from rdkit import Chem, DataStructs
    from rdkit.Chem import AllChem

    fps = []
    for r in final:
        m = Chem.MolFromSmiles(r["smiles"])
        if m is not None:
            fps.append(AllChem.GetMorganFingerprintAsBitVect(m, 2, 2048))
    sims = [DataStructs.TanimotoSimilarity(a, b) for a, b in combinations(fps, 2)]

    out_src = {}
    for src, vals in sorted(per.items()):
        vals.sort()
        aff = [v for v, _ in vals]
        n_strong = sum(1 for a in aff if a < float(ref)) if ref is not None else None
        # 숫자 필드만 두면 보고서를 쓰는 모델이 '강한 수 = 0' 을 거꾸로 읽은 적이 있어 문장으로도 적는다.
        if n_strong is None:
            verdict = ""
        elif n_strong == 0:
            verdict = (f"기준선({ref})보다 강한 분자가 없다. 최저 {vals[0][0]:.2f} 는 기준선보다 "
                       f"{vals[0][0] - float(ref):.2f} kcal/mol 약하다.")
        else:
            verdict = f"기준선({ref})보다 강한 분자가 {n_strong}개 있다. 최저 {vals[0][0]:.2f}."
        out_src[src] = {
            "도킹_완료_수": len(vals),
            "최저_affinity_kcal_per_mol": round(vals[0][0], 3),
            "최저_affinity_id": vals[0][1],
            "중앙값_affinity_kcal_per_mol": round(statistics.median(aff), 3),
            "crizotinib_재도킹_기준선_보다_강한_수": n_strong,
            "기준선_대비": verdict,
        }

    gen_best = None
    gpath = EXP / "docking" / "docking_results_generated.csv"
    if gpath.exists():
        g = cread(gpath)
        if g:
            gen_best = round(min(float(r["affinity_kcal_per_mol"]) for r in g), 3)

    out = {
        "설명": ("현재 도킹 대상 251개를 출처별로 나눈 도킹 결과. docking_meta.json 의 최저_affinity 는 "
                 "출처를 구분하지 않은 전체 최저값이므로 출처별 최고를 말할 때는 이 파일을 쓴다."),
        "crizotinib_재도킹_affinity": ref,
        "출처별_도킹_결과": out_src,
        "전이학습_사전학습_생성_분자_경로_최저_affinity": gen_best,
        "최종_후보_출처별_수": dict(final_by_src),
        "최종_후보_수": len(final),
        "최종_후보_고유_골격_수": len(set(scaffolds)),
        "최종_후보_쌍별_Tanimoto_ECFP4": {
            "쌍_수": len(sims),
            "평균": round(statistics.mean(sims), 3) if sims else None,
            "최대": round(max(sims), 3) if sims else None,
            "뜻": "0~1, 클수록 닮았다. 골격이 모두 달라도 평균이 높으면 같은 계열이 반복된 것이다.",
        },
        "읽는_법": ("affinity 는 음수이고 낮을수록 결합이 강하다. 최종 후보가 한 출처에 몰려 있거나 같은 골격이 "
                    "반복되면 그 사실을 한계로 적는다. 출처 이름 'REINVENT_RL' 은 강화학습으로 생성한 분자다."),
    }
    (EXP / "docking_by_source.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
