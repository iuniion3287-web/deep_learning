"""
02_screen_chembl.py — ChEMBL 37 전체에서 규칙만으로 후보를 줄인다 (딥러닝 이전 단계).

입력 : data/raw/chembl_37_chemreps.txt.gz   (ChEMBL 37 배포 파일, EBI FTP)
출력 : experiment/audit.csv        후보별 계산값·제외 이유
        experiment/counts.csv      단계별 개수
        experiment/screen_meta.json 규칙·버전·재현 정보

표본 추출 규칙 (무작위가 아니라 고정 규칙 — 같은 배포 파일이면 항상 같은 표본)
    key = sha256("w13:" + chembl_id) 의 바이트열, 이 key 가 작은 순으로 N개.
    강의 실습본(screen.py)과 같은 소금값 "w13:" 을 쓰므로, N=512·골격당 1개로 돌리면
    배포본의 검산값(512 → 453 → 442)이 그대로 재현되어야 한다.

두 번 돌린다.
    [재현 런] N=512,   골격당 1개   → 배포본 audit.csv 와 대조 (스킬 재현성 증거)
    [본   런] N=20000, 골격당 최대 3개 → 이후 딥러닝 단계의 입력
                                        (W13 8장 "그룹당 2~3개" 권장을 따른다)

사용: python code/02_screen_chembl.py
"""

import csv
import gzip
import hashlib
import heapq
import json
import sys

# Windows 콘솔(cp949)에서도 한글/기호가 깨지지 않게 한다.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path

from rdkit import Chem, RDLogger, rdBase
from rdkit.Chem import Crippen
from rdkit.Chem import Descriptors as D
from rdkit.Chem import Lipinski as L
from rdkit.Chem.Scaffolds import MurckoScaffold as M

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
SRC = ROOT / "data" / "raw" / "chembl_37_chemreps.txt.gz"
EXP.mkdir(exist_ok=True)

SALT = "w13:"
MAIN_N = 20000
MAIN_PER_SCAFFOLD = 3
CHECK_N = 512
CHECK_PER_SCAFFOLD = 1

STAGES = ["배포 파일 전체 행", "고정 해시 표본", "유효·고유 구조", "Ro5 위반 ≤ 1", "골격별 대표"]


def sample_ids(n):
    """배포 파일을 한 번 훑어 고정 해시 기준 상위 n개를 뽑고 전체 행 수를 센다."""
    total = 0

    def stream():
        nonlocal total
        with gzip.open(SRC, "rt", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f, delimiter="\t")
            for r in reader:
                total += 1
                yield (
                    hashlib.sha256((SALT + r["chembl_id"]).encode()).digest(),
                    r["chembl_id"],
                    r["canonical_smiles"],
                )

    picked = heapq.nsmallest(n, stream())
    return total, picked


def ro5_scaffold(sample, per_scaffold):
    """Lipinski Ro5 로 거르고 Bemis-Murcko 골격별로 대표를 남긴다."""
    seen, scaff_count, rows, chosen = set(), {}, [], []
    counts = [0, len(sample), 0, 0, 0]
    for _, cid, s in sample:
        r = dict(
            id=cid, smiles=s, MW="", cLogP="", HBD="", HBA="",
            violations="", scaffold="", scaffold_rank="", status="invalid",
        )
        rows.append(r)
        m = Chem.MolFromSmiles(s)
        if m is None or not m.GetNumHeavyAtoms():
            continue
        key = Chem.MolToSmiles(m)
        if key in seen:
            r["status"] = "duplicate"
            continue
        seen.add(key)
        counts[2] += 1

        mw, lp, hbd, hba = D.MolWt(m), Crippen.MolLogP(m), L.NumHDonors(m), L.NumHAcceptors(m)
        v = sum([mw > 500, lp > 5, hbd > 5, hba > 10])
        r.update(MW=round(mw, 2), cLogP=round(lp, 2), HBD=hbd, HBA=hba,
                 violations=v, status="Ro5 위반 2개 이상")
        if v > 1:
            continue
        counts[3] += 1

        sc = M.MurckoScaffoldSmiles(mol=m) or "(acyclic)"
        r["scaffold"] = sc
        rank = scaff_count.get(sc, 0) + 1
        scaff_count[sc] = rank
        r["scaffold_rank"] = rank
        if rank > per_scaffold:
            r["status"] = "골격 정원 초과"
            continue
        r["status"] = "representative"
        chosen.append((m, cid))
        counts[4] += 1
    return rows, counts, chosen, len(scaff_count)


def save_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main():
    if not SRC.exists():
        sys.exit(f"배포 파일이 없다: {SRC}\n"
                 "https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/"
                 "chembl_37_chemreps.txt.gz 를 받아 같은 경로에 둔다.")

    print(f"[02] ChEMBL 37 스크리닝  (RDKit {rdBase.rdkitVersion})")
    print(f"  배포 파일을 훑어 고정 해시 상위 {MAIN_N}개를 뽑는다 (수 분 소요)")
    total, big = sample_ids(MAIN_N)
    print(f"  전체 행: {total:,}")

    # --- [재현 런] 상위 512 · 골격당 1개 : 배포본 검산값과 대조 ---
    check_rows, check_counts, _, _ = ro5_scaffold(big[:CHECK_N], CHECK_PER_SCAFFOLD)
    check_counts[0] = total
    check_reps = [r["id"] for r in check_rows if r["status"] == "representative"]
    print(f"  [재현 런] {check_counts[1]} → {check_counts[3]} → {check_counts[4]}"
          f"  첫 3개 ID: {check_reps[:3]}")

    # --- [본 런] 상위 20000 · 골격당 최대 3개 ---
    rows, counts, chosen, n_scaffold = ro5_scaffold(big, MAIN_PER_SCAFFOLD)
    counts[0] = total
    save_csv(EXP / "audit.csv", rows)
    save_csv(EXP / "counts.csv", [dict(stage=s, n=n) for s, n in zip(STAGES, counts)])
    print(f"  [본   런] {counts[1]} → {counts[2]} → {counts[3]} → {counts[4]}"
          f"  (고유 골격 {n_scaffold:,}개)")

    meta = {
        "배포_파일": SRC.name,
        "배포_파일_URL": ("https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/"
                       "chembl_37/chembl_37_chemreps.txt.gz"),
        "배포_파일_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
        "rdkit_버전": rdBase.rdkitVersion,
        "표본_규칙": f'sha256("{SALT}" + chembl_id) 오름차순 상위 N개 — 무작위가 아니므로 항상 같은 표본',
        "Ro5_기준": {"MW": "> 500 Da", "cLogP": "> 5", "HBD": "> 5", "HBA": "> 10",
                   "유지_조건": "위반 수 ≤ 1"},
        "골격_정의": "Bemis-Murcko (RDKit MurckoScaffoldSmiles), 고리 없는 구조는 '(acyclic)' 한 그룹",
        "본_런": {
            "표본_N": MAIN_N, "골격당_최대": MAIN_PER_SCAFFOLD,
            "단계별": dict(zip(STAGES, counts)), "고유_골격_수": n_scaffold,
            "대표_첫3개": [r["id"] for r in rows if r["status"] == "representative"][:3],
        },
        "재현_런": {
            "표본_N": CHECK_N, "골격당_최대": CHECK_PER_SCAFFOLD,
            "단계별": dict(zip(STAGES, check_counts)),
            "대표_첫3개": check_reps[:3],
            "배포본_기대값": {"고정 해시 표본": 512, "Ro5 위반 ≤ 1": 453, "골격별 대표": 442,
                        "대표_첫3개": ["CHEMBL496737", "CHEMBL5289226", "CHEMBL1989550"]},
            "일치": (check_counts[1] == 512 and check_counts[3] == 453
                   and check_counts[4] == 442
                   and check_reps[:3] == ["CHEMBL496737", "CHEMBL5289226", "CHEMBL1989550"]),
        },
        "한계": "Ro5는 경구 흡수 가능성의 경험칙이다. 결합력·효능·안전성을 판정하지 않는다.",
    }
    (EXP / "screen_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print("  재현 런 일치 여부:", meta["재현_런"]["일치"])
    print(f"  -> {EXP/'audit.csv'}, {EXP/'counts.csv'}, {EXP/'screen_meta.json'}")


if __name__ == "__main__":
    sys.exit(main())
