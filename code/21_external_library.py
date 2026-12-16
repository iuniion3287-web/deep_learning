# -*- coding: utf-8 -*-
"""21. ChEMBL 밖의 화합물 라이브러리(ZINC)를 같은 퍼널에 태운다.

왜 필요한가
    ChEMBL 은 '이미 논문에 보고된' 분자의 모음이다. 여기만 보면 탐색 범위가
    기존 연구가 다룬 화학 공간에 갇힌다. ZINC 는 구매 가능한 화합물 카탈로그라
    성격이 다르다. 두 출처를 같은 기준으로 걸러 비교하면 탐색 범위가 넓어진다.

어떤 tranche 를 받는가 (선택 근거)
    ZINC 2D tranche 는 분자량과 logP 구간으로 나뉜다. 경구 약물이 주로 놓이는
    구간(분자량 275~450, logP 0~4)만 받는다. 어차피 Ro5 에서 떨어질 구간을
    내려받아 파싱하는 것은 계산과 대역폭을 버리는 일이다.

입력 : 없음 (ZINC 에서 내려받는다)
출력 : data/raw/zinc/*.smi            내려받은 원자료
        experiment/zinc_screen/shard_*.csv  Ro5 통과 분자와 기술자
        experiment/zinc_screen_meta.json

중간에 멈춰도 된다. 받은 파일과 처리한 파일을 기록해 두고 이어서 한다.
사용: python code/21_external_library.py [--minutes 8]
"""
import argparse
import csv
import json
import multiprocessing as mp
import subprocess
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
RAW = ROOT / "data" / "raw" / "zinc"
OUT = EXP / "zinc_screen"
BASE = "https://files.docking.org/2D"

# 분자량 구간 D~J (275~450), logP 구간 B~F (0~4)
MW_BINS = ["D", "E", "F", "G", "H", "I", "J"]
LOGP_BINS = ["B", "C", "D", "E", "F"]
SUBFILES = ["AA", "AB"]          # tranche 당 하위 파일 수 (늘리면 분자 수가 는다)

FEATURES = ["MolWt", "MolLogP", "NumHDonors", "NumHAcceptors", "TPSA",
            "NumRotatableBonds", "NumAromaticRings", "FractionCSP3"]
MAX_RO5_VIOLATIONS = 1
WORKERS = 3


def tranche_urls():
    for mw in MW_BINS:
        for lp in LOGP_BINS:
            t = f"{mw}{lp}"
            for sub in SUBFILES:
                yield t, f"{BASE}/{t}/{t}{sub}.smi", f"{t}{sub}.smi"


def describe(args):
    zid, smi = args
    from rdkit import Chem
    from rdkit.Chem import Crippen
    from rdkit.Chem import Descriptors as D
    from rdkit.Chem import Lipinski as L
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    mw, logp = D.MolWt(m), Crippen.MolLogP(m)
    hbd, hba = L.NumHDonors(m), L.NumHAcceptors(m)
    viol = (mw > 500) + (logp > 5) + (hbd > 5) + (hba > 10)
    if viol > MAX_RO5_VIOLATIONS:
        return ("drop",)
    return ("keep", zid, Chem.MolToSmiles(m), mw, logp, hbd, hba,
            D.TPSA(m), D.NumRotatableBonds(m), L.NumAromaticRings(m), D.FractionCSP3(m))


def init_worker():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=8.0)
    a = ap.parse_args()
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)

    st_path = OUT / "progress.json"
    st = (json.loads(st_path.read_text(encoding="utf-8")) if st_path.exists()
          else {"done_files": [], "read": 0, "parsed": 0, "ro5": 0})
    done = set(st["done_files"])
    deadline = time.time() + a.minutes * 60 if a.minutes else None
    todo = [(t, u, n) for t, u, n in tranche_urls() if n not in done]
    print(f"[21] ZINC 외부 라이브러리 — 남은 파일 {len(todo)} / "
          f"{len(list(tranche_urls()))}  (누적 Ro5 통과 {st['ro5']:,})")

    pool = mp.Pool(WORKERS, initializer=init_worker)
    try:
        for tr, url, name in todo:
            path = RAW / name
            if not path.exists():
                r = subprocess.run(["curl", "-s", "-f", "--max-time", "120", "-o", str(path), url])
                if r.returncode != 0:
                    print(f"  {name}: 내려받기 실패 (건너뛴다)")
                    done.add(name)
                    continue
            rows = []
            with open(path, encoding="utf-8", errors="replace") as f:
                rd = csv.reader(f, delimiter=" ")
                next(rd, None)
                for line in rd:
                    if len(line) >= 2:
                        rows.append((line[1], line[0]))
            st["read"] += len(rows)
            keep = []
            for r in pool.imap_unordered(describe, rows, chunksize=500):
                if r is None:
                    continue
                st["parsed"] += 1
                if r[0] == "keep":
                    st["ro5"] += 1
                    keep.append(r[1:])
            with open(OUT / f"shard_{name}.csv", "w", newline="", encoding="utf-8") as g:
                w = csv.writer(g)
                w.writerow(["zinc_id", "smiles"] + FEATURES)
                w.writerows(keep)
            done.add(name)
            st["done_files"] = sorted(done)
            st_path.write_text(json.dumps(st, ensure_ascii=False), encoding="utf-8")
            print(f"  {name}: 읽음 {len(rows):,} · Ro5 통과 {len(keep):,} "
                  f"(누적 {st['ro5']:,})")
            if deadline and time.time() > deadline:
                print("  (시간이 되어 멈춘다. 다시 부르면 이어서 한다.)")
                break
    finally:
        pool.close(); pool.join()

    remaining = len([1 for t, u, n in tranche_urls() if n not in done])
    if remaining == 0:
        meta = {
            "질문": "ChEMBL 밖의 화합물에서도 후보가 나오는가?",
            "출처": "ZINC20 2D tranche (files.docking.org) — 구매 가능한 화합물 카탈로그",
            "왜_이_출처인가": ("ChEMBL 은 논문에 보고된 분자의 모음이라 기존 연구가 다룬 화학 공간에 "
                        "치우친다. ZINC 는 성격이 다른 카탈로그이므로 탐색 범위가 넓어진다."),
            "받은_구간": {"분자량_bin": MW_BINS, "logP_bin": LOGP_BINS,
                      "설명": "경구 약물이 주로 놓이는 분자량 275~450, logP 0~4 구간만 받았다. "
                            "어차피 Ro5 에서 떨어질 구간을 내려받는 것은 대역폭과 계산을 버리는 일이다."},
            "파일_수": len(done),
            "결과": {"읽은_분자": st["read"], "파싱_성공": st["parsed"], "Ro5_통과": st["ro5"],
                   "Ro5_통과율_%": round(st["ro5"] / max(st["parsed"], 1) * 100, 2)},
        }
        (EXP / "zinc_screen_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"  완료 — 읽음 {st['read']:,} · Ro5 통과 {st['ro5']:,}")
        print(f"  -> {EXP/'zinc_screen_meta.json'}")
    else:
        print(f"  남은 파일 {remaining}개")
    return 0


if __name__ == "__main__":
    sys.exit(main())
