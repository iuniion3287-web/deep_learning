# -*- coding: utf-8 -*-
"""02b. ChEMBL 37 배포 파일 전체에 싼 필터를 돌린다.

왜 이 단계가 따로 있나
    02단계는 해시로 20,000개를 먼저 뽑고 그 20,000개만 파싱했다. 뽑는 기준이 분자 ID 의
    해시라서 화학 구조를 전혀 보지 않는다. 즉 나머지 287만 개는 좋은지 나쁜지 판정한 적이
    없다. 과제가 요구하는 것은 '가능성이 낮은 물질을 제거'하는 것이지 '안 본 것'이 아니다.
    이 단계는 2,897,819개 전부를 파싱해 Lipinski 규칙과 기술자를 계산하고, 규칙에 걸리는
    분자를 실제로 '제거'한다. 비싼 모델(D-MPNN·ADMET·도킹)은 여기서 살아남은 분자에만 쓴다.
    02단계의 재현 런(512 → 453 → 442)은 강의 배포본 대조용 증거이므로 그대로 둔다.

왜 이 순서인가 (계산자원 배분)
    측정값 기준으로 파싱+기술자는 1코어에서 약 790 mol/s, D-MPNN 앙상블은 약 232 mol/s 다.
    싼 것을 먼저 돌려 수를 줄여야 비싼 것을 감당할 수 있다. 전체에 D-MPNN 을 바로 돌리면
    290만 / 232 ≈ 3.5시간이지만, Ro5 와 용해도로 줄인 뒤에는 40분 안에 끝난다.

입력 : data/raw/chembl_37_chemreps.txt.gz
출력 : experiment/full_screen/shard_XXXX.csv   Ro5 통과 분자와 기술자
        experiment/full_screen/progress.json    이어서 돌리기용 진행 기록
        experiment/counts_full.csv              단계별 개수
        experiment/full_screen_meta.json        규칙·버전·속도 기록

중간에 멈춰도 된다. --minutes 로 정한 시간만 돌고 멈추며, 다시 부르면 이어서 한다.
사용: python code/02b_screen_full.py [--minutes 8] [--chunk 50000]
"""
import argparse
import csv
import gzip
import json
import multiprocessing as mp
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
OUT = EXP / "full_screen"
SRC = ROOT / "data" / "raw" / "chembl_37_chemreps.txt.gz"

# 용해도 MLP 가 쓰는 기술자와 이름을 맞춘다 (experiment/models/solubility_mlp.joblib).
FEATURES = ["MolWt", "MolLogP", "NumHDonors", "NumHAcceptors", "TPSA",
            "NumRotatableBonds", "NumAromaticRings", "FractionCSP3"]
MAX_RO5_VIOLATIONS = 1     # 02단계와 같은 기준
WORKERS = 3                # 논리 코어 4개 중 1개는 남겨 둔다


def describe(args):
    """작업자 프로세스에서 분자 하나를 파싱하고 기술자와 Ro5 위반 수를 낸다."""
    cid, smi = args
    from rdkit import Chem
    from rdkit.Chem import Crippen
    from rdkit.Chem import Descriptors as D
    from rdkit.Chem import Lipinski as L
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    mw = D.MolWt(m)
    logp = Crippen.MolLogP(m)
    hbd = L.NumHDonors(m)
    hba = L.NumHAcceptors(m)
    viol = (mw > 500) + (logp > 5) + (hbd > 5) + (hba > 10)
    if viol > MAX_RO5_VIOLATIONS:
        return ("drop", viol)
    return ("keep", cid, Chem.MolToSmiles(m), mw, logp, hbd, hba,
            D.TPSA(m), D.NumRotatableBonds(m), L.NumAromaticRings(m), D.FractionCSP3(m))


def init_worker():
    from rdkit import RDLogger
    RDLogger.DisableLog("rdApp.*")


def load_progress():
    p = OUT / "progress.json"
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return {"rows_done": 0, "shards": 0, "parsed_ok": 0, "parse_fail": 0, "ro5_pass": 0}


def save_progress(st):
    (OUT / "progress.json").write_text(json.dumps(st, ensure_ascii=False, indent=2),
                                       encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=8.0,
                    help="이 시간만큼만 돌고 멈춘다 (0 이면 끝까지)")
    ap.add_argument("--chunk", type=int, default=50000)
    a = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    st = load_progress()
    skip = st["rows_done"]
    deadline = time.time() + a.minutes * 60 if a.minutes else None

    print(f"[02b] ChEMBL 전체 스크리닝 — 이미 처리한 행 {skip:,}")
    t_start = time.time()
    processed_now = 0

    with gzip.open(SRC, "rt", newline="") as f:
        rd = csv.DictReader(f, delimiter="\t")
        # 이미 처리한 행은 파싱하지 않고 건너뛴다 (읽기만 한다).
        for _ in range(skip):
            try:
                next(rd)
            except StopIteration:
                break

        pool = mp.Pool(WORKERS, initializer=init_worker)
        try:
            buf = []
            done = False
            while not done:
                buf.clear()
                for row in rd:
                    buf.append((row["chembl_id"], row["canonical_smiles"]))
                    if len(buf) >= a.chunk:
                        break
                else:
                    done = True
                if not buf:
                    break

                keep = []
                for r in pool.imap_unordered(describe, buf, chunksize=500):
                    if r is None:
                        st["parse_fail"] += 1
                    elif r[0] == "drop":
                        st["parsed_ok"] += 1
                    else:
                        st["parsed_ok"] += 1
                        st["ro5_pass"] += 1
                        keep.append(r[1:])

                shard = OUT / f"shard_{st['shards']:04d}.csv"
                with open(shard, "w", newline="", encoding="utf-8") as g:
                    w = csv.writer(g)
                    w.writerow(["chembl_id", "smiles"] + FEATURES)
                    w.writerows(keep)
                st["shards"] += 1
                st["rows_done"] += len(buf)
                processed_now += len(buf)
                save_progress(st)

                rate = processed_now / max(time.time() - t_start, 1e-9)
                print(f"  {st['rows_done']:>9,} 행 · Ro5 통과 누적 {st['ro5_pass']:>9,} "
                      f"· {rate:,.0f} 행/초")

                if deadline and time.time() > deadline:
                    print("  (시간이 되어 멈춘다. 다시 부르면 이어서 한다.)")
                    break
        finally:
            pool.close()
            pool.join()

    finished = st["rows_done"] >= 2897819
    if finished:
        write_summary(st, processed_now, time.time() - t_start)
    print(f"  진행률 {st['rows_done']/2897819*100:.1f}% "
          f"({'완료' if finished else '계속 필요'})")
    return 0


def write_summary(st, processed_now, elapsed):
    import pandas as pd
    rows = [("배포 파일 전체 행", st["rows_done"]),
            ("RDKit 파싱 성공", st["parsed_ok"]),
            (f"Ro5 위반 <= {MAX_RO5_VIOLATIONS}", st["ro5_pass"])]
    pd.DataFrame(rows, columns=["stage", "n"]).to_csv(
        EXP / "counts_full.csv", index=False, encoding="utf-8-sig")
    meta = {
        "질문": "ChEMBL 배포 파일 전체에서 규칙만으로 몇 개가 남는가?",
        "대상": "ChEMBL 37 배포 파일 전체 행 (표본이 아니다)",
        "왜_전체인가": ("해시 표본은 분자 ID 만 보고 뽑으므로 화학적 판단이 아니다. 과제가 요구하는 "
                   "'가능성이 낮은 물질 제거'를 하려면 전부 파싱해 규칙을 적용해야 한다."),
        "규칙": {"Lipinski_위반_허용": MAX_RO5_VIOLATIONS,
               "기준": "MW > 500, cLogP > 5, HBD > 5, HBA > 10 각각 위반 1개로 센다"},
        "기술자": FEATURES,
        "결과": {"전체_행": st["rows_done"], "파싱_성공": st["parsed_ok"],
               "파싱_실패": st["parse_fail"], "Ro5_통과": st["ro5_pass"],
               "Ro5_통과율_%": round(st["ro5_pass"] / max(st["parsed_ok"], 1) * 100, 2)},
        "계산_자원": {"작업자_프로세스": WORKERS, "장치": "CPU",
                  "비고": "비싼 모델을 전체에 돌릴 수 없으므로 싼 규칙을 먼저 돌려 수를 줄인다."},
    }
    (EXP / "full_screen_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'counts_full.csv'}, {EXP/'full_screen_meta.json'}")


if __name__ == "__main__":
    sys.exit(main())
