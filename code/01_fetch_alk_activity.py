"""
01_fetch_alk_activity.py — ALK(CHEMBL4247) 활성 데이터를 ChEMBL 웹 API로 받아 학습용 표로 만든다.

입력 : 없음 (ChEMBL REST API)
출력 : data/raw_cache/chembl_alk_activity_pages/*.json  (원응답 — 재현/감사용)
        experiment/alk_activity_dataset.csv             (분자 1개 = 1행, pIC50)
        experiment/alk_activity_summary.json            (수집·정제 단계별 개수)

정제 규칙 (보고서에 그대로 인용된다)
  1. target_chembl_id = CHEMBL4247 (사람 ALK, SINGLE PROTEIN)
  2. standard_type = IC50, standard_units = nM, standard_relation = '='  (부등호 값 제외)
  3. assay_type = 'B' (binding/biochemical) — 세포 기반 혼합 측정 제외
  4. pchembl_value 가 있는 행만 사용 (ChEMBL이 계산한 -log10 몰농도)
  5. RDKit 으로 파싱되는 구조만, canonical SMILES 로 중복 제거
  6. 같은 분자에 값이 여럿이면 중앙값(median) 사용, 값 퍼짐이 1 log 이상이면 기록
"""

import csv
import json
import statistics
import sys

# Windows 콘솔(cp949)에서도 한글/기호가 깨지지 않게 한다.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
import time
from pathlib import Path

import requests
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
CACHE = ROOT / "data" / "raw_cache" / "chembl_alk_activity_pages"
EXP.mkdir(exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

TARGET = "CHEMBL4247"
BASE = "https://www.ebi.ac.uk/chembl/api/data/activity.json"
PAGE = 1000


def fetch_pages():
    """IC50 활성을 페이지 단위로 받아 캐시한다. 캐시가 있으면 재사용한다."""
    rows, offset, page_no = [], 0, 0
    while True:
        p = CACHE / f"page_{page_no:03d}.json"
        if p.exists():
            data = json.loads(p.read_text(encoding="utf-8"))
        else:
            r = requests.get(
                BASE,
                params={
                    "target_chembl_id": TARGET,
                    "standard_type": "IC50",
                    "limit": PAGE,
                    "offset": offset,
                },
                timeout=120,
            )
            r.raise_for_status()
            data = r.json()
            p.write_text(json.dumps(data), encoding="utf-8")
            time.sleep(0.3)
        acts = data["activities"]
        rows.extend(acts)
        total = data["page_meta"]["total_count"]
        print(f"  page {page_no}: {len(acts)}행 (누적 {len(rows)}/{total})")
        offset += PAGE
        page_no += 1
        if offset >= total or not acts:
            break
    return rows


def main():
    print(f"[01] ChEMBL ALK({TARGET}) IC50 수집")
    acts = fetch_pages()
    n_raw = len(acts)

    # --- 단계별 필터 ---
    counts = {"원본_IC50_행": n_raw}

    step = [a for a in acts if a.get("standard_units") == "nM"]
    counts["단위_nM"] = len(step)

    step = [a for a in step if a.get("standard_relation") == "="]
    counts["관계_등호"] = len(step)

    step = [a for a in step if a.get("assay_type") == "B"]
    counts["assay_type_B"] = len(step)

    step = [a for a in step if a.get("pchembl_value")]
    counts["pchembl_있음"] = len(step)

    # --- 분자별로 모으기 ---
    bucket = {}
    bad_smiles = 0
    for a in step:
        smi = a.get("canonical_smiles")
        if not smi:
            bad_smiles += 1
            continue
        m = Chem.MolFromSmiles(smi)
        if m is None or not m.GetNumHeavyAtoms():
            bad_smiles += 1
            continue
        key = Chem.MolToSmiles(m)
        bucket.setdefault(key, {"ids": set(), "vals": []})
        bucket[key]["ids"].add(a["molecule_chembl_id"])
        bucket[key]["vals"].append(float(a["pchembl_value"]))
    counts["구조_파싱_실패"] = bad_smiles
    counts["고유_분자"] = len(bucket)

    rows = []
    spread_over_1log = 0
    for smi, d in bucket.items():
        vals = d["vals"]
        med = statistics.median(vals)
        spread = max(vals) - min(vals)
        if spread >= 1.0:
            spread_over_1log += 1
        rows.append(
            {
                "chembl_id": sorted(d["ids"])[0],
                "smiles": smi,
                "pIC50": round(med, 4),
                "n_measurements": len(vals),
                "spread_log": round(spread, 3),
            }
        )
    counts["값_퍼짐_1log_이상"] = spread_over_1log
    rows.sort(key=lambda r: -r["pIC50"])

    out = EXP / "alk_activity_dataset.csv"
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    pv = [r["pIC50"] for r in rows]
    summary = {
        "타겟": TARGET,
        "타겟_이름": "ALK tyrosine kinase receptor (Homo sapiens)",
        "출처": f"https://www.ebi.ac.uk/chembl/api/data/activity?target_chembl_id={TARGET}&standard_type=IC50",
        "수집일_UTC": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "정제_단계별_개수": counts,
        "pIC50_통계": {
            "n": len(pv),
            "min": round(min(pv), 3),
            "median": round(statistics.median(pv), 3),
            "max": round(max(pv), 3),
            "mean": round(statistics.mean(pv), 3),
            "stdev": round(statistics.stdev(pv), 3),
        },
        "단위_설명": "pIC50 = -log10(IC50[M]). 값이 클수록 낮은 농도에서 50% 억제 → 활성이 높은 방향.",
        "한계": "IC50은 측정 조건(ATP 농도·효소 구성체)에 따라 달라진다. 서로 다른 논문의 값을 중앙값으로 합친 것이므로 절대값보다 순위 해석이 안전하다.",
    }
    (EXP / "alk_activity_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("  단계별:", counts)
    print("  pIC50:", summary["pIC50_통계"])
    print(f"  -> {out}")


if __name__ == "__main__":
    sys.exit(main())
