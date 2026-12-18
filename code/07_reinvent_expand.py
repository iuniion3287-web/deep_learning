"""
07_reinvent_expand.py — REINVENT4 로 ChEMBL 바깥의 분자를 새로 만들어 탐색 공간을 넓힌다.

입력 : reinvent_sampling/reinvent_pubchem.prior   PubChem 사전학습 de novo 생성 모델
        experiment/alk_activity_dataset.csv        해당 단계 ALK 활성 데이터
출력 : experiment/reinvent/prior_sampled.csv       사전학습 모델이 만든 분자 (대조군)
        experiment/reinvent/focused_sampled.csv    ALK 활성 분자로 전이학습한 모델이 만든 분자
        experiment/reinvent/TL_alk_focused.model   전이학습된 가중치
        experiment/reinvent_generation_meta.json   유효성·고유성·신규성 집계

모델 : REINVENT4 4.9.34 — SMILES 를 한 글자씩 만들어 내는 3층 LSTM (파라미터 5,880,195개).
        사전학습 prior 는 PubChem 으로 학습된 일반 생성 모델이다.

전이학습(Transfer Learning)의 뜻
        일반 생성 모델을 ALK 강활성 분자(pIC50 >= 8.0)만으로 몇 epoch 더 학습시켜,
        "ALK 저해제처럼 생긴" 분자를 더 자주 만들게 만든다. 가중치가 그 방향으로 치우친다.
        강의 자료의 "선별한 구조로부터 다양한 구조를 만들어 낸다"에 해당하는 단계다.

평가 지표
        유효성(validity)   RDKit 이 파싱하는 비율
        고유성(uniqueness) 중복을 제거하고 남는 비율
        신규성(novelty)    ChEMBL 37 전체 및 학습에 쓴 ALK 활성 분자에 없는 비율
"""

import json
import subprocess
import os
import shutil
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import csv
import gzip
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
RUN = EXP / "reinvent"
RUN.mkdir(parents=True, exist_ok=True)

# 경로는 모두 저장소 위치나 현재 Python 환경에서 찾는다 (특정 PC 경로를 쓰지 않는다).
#   prior  : 환경변수 REINVENT_PRIOR, 없으면 <저장소>/reinvent_sampling/reinvent_pubchem.prior
#            (REINVENT4 PubChem prior, Zenodo 10.5281/zenodo.15641296 에서 받는다)
#   실행기 : PATH 의 reinvent, 없으면 현재 Python 과 같은 환경의 reinvent
PRIOR = Path(os.environ.get("REINVENT_PRIOR", ROOT / "reinvent_sampling" / "reinvent_pubchem.prior"))
REINVENT_EXE = Path(shutil.which("reinvent") or
                    Path(sys.executable).parent / ("reinvent.exe" if os.name == "nt" else "reinvent"))
CHEMBL_GZ = ROOT / "data" / "raw" / "chembl_37_chemreps.txt.gz"

ACTIVE_CUTOFF = 8.0     # pIC50 >= 8.0 (IC50 <= 10 nM) 을 강활성으로 본다
N_SAMPLE = 20000
EPOCHS = 10


def run_reinvent(toml_path):
    print(f"    reinvent {toml_path.name}")
    r = subprocess.run([str(REINVENT_EXE), str(toml_path)], cwd=str(RUN),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        print(r.stdout[-3000:])
        print(r.stderr[-3000:])
        sys.exit(f"REINVENT 실패: {toml_path.name}")


def write_toml(path, text):
    path.write_text(text, encoding="utf-8")
    return path


def read_sampled(path):
    """REINVENT 의 sampled CSV 에서 SMILES 열을 읽는다."""
    df = pd.read_csv(path)
    col = "SMILES" if "SMILES" in df.columns else df.columns[0]
    return df[col].astype(str).tolist()


def canon(smis):
    ok = []
    for s in smis:
        m = Chem.MolFromSmiles(s)
        if m is not None and m.GetNumHeavyAtoms():
            ok.append(Chem.MolToSmiles(m))
    return ok


def main():
    if not PRIOR.exists():
        sys.exit(f"prior 파일이 없다: {PRIOR}")

    # --- 1) 전이학습용 ALK 강활성 분자 준비 ---
    df = pd.read_csv(EXP / "alk_activity_dataset.csv")
    act = df[df.pIC50 >= ACTIVE_CUTOFF].copy()
    act = act.sample(frac=1.0, random_state=13).reset_index(drop=True)
    n_val = max(20, int(len(act) * 0.1))
    val, tr = act.iloc[:n_val], act.iloc[n_val:]
    (RUN / "alk_actives_train.smi").write_text("\n".join(tr.smiles) + "\n", encoding="utf-8")
    (RUN / "alk_actives_valid.smi").write_text("\n".join(val.smiles) + "\n", encoding="utf-8")
    print(f"[07] REINVENT4 — 전이학습 입력: ALK pIC50 >= {ACTIVE_CUTOFF} 분자 "
          f"{len(act)}개 (학습 {len(tr)} / 검증 {len(val)})")

    # --- 2) 사전학습 prior 에서 그대로 샘플링 (대조군) ---
    print("  (a) 사전학습 prior 샘플링")
    write_toml(RUN / "sample_prior.toml", f'''run_type = "sampling"
device = "cpu"

[parameters]
model_file = {str(PRIOR)!r}
output_file = "prior_sampled.csv"
num_smiles = {N_SAMPLE}
unique_molecules = true
randomize_smiles = true
''')
    run_reinvent(RUN / "sample_prior.toml")

    # --- 3) 전이학습 ---
    print(f"  (b) 전이학습 {EPOCHS} epoch (CPU)")
    write_toml(RUN / "transfer_learning.toml", f'''run_type = "transfer_learning"
device = "cpu"

[parameters]
num_epochs = {EPOCHS}
save_every_n_epochs = {EPOCHS}
batch_size = 50
num_refs = 0
sample_batch_size = 100
input_model_file = {str(PRIOR)!r}
smiles_file = "alk_actives_train.smi"
validation_smiles_file = "alk_actives_valid.smi"
output_model_file = "TL_alk_focused.model"
''')
    run_reinvent(RUN / "transfer_learning.toml")

    tl_model = RUN / "TL_alk_focused.model"
    if not tl_model.exists():
        cands = sorted(RUN.glob("TL_alk_focused*"))
        if not cands:
            sys.exit("전이학습 모델 파일을 찾지 못했다.")
        tl_model = cands[-1]

    # --- 4) 전이학습 모델에서 샘플링 ---
    print("  (c) 전이학습 모델 샘플링")
    write_toml(RUN / "sample_focused.toml", f'''run_type = "sampling"
device = "cpu"

[parameters]
model_file = {str(tl_model)!r}
output_file = "focused_sampled.csv"
num_smiles = {N_SAMPLE}
unique_molecules = true
randomize_smiles = true
''')
    run_reinvent(RUN / "sample_focused.toml")

    # --- 5) 신규성 판정용 기준 집합 ---
    print("  (d) ChEMBL 37 전체와 대조해 신규성 계산")
    chembl = set()
    with gzip.open(CHEMBL_GZ, "rt", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f, delimiter="\t"):
            chembl.add(r["canonical_smiles"])
    train_set = set(canon(act.smiles.tolist()))
    print(f"    ChEMBL 기준 집합 {len(chembl):,}개")

    stats = {}
    for tag, path in [("prior", RUN / "prior_sampled.csv"),
                      ("focused", RUN / "focused_sampled.csv")]:
        raw = read_sampled(path)
        good = canon(raw)
        uniq = sorted(set(good))
        novel = [s for s in uniq if s not in chembl and s not in train_set]
        pd.DataFrame({"smiles": novel}).to_csv(
            RUN / f"{tag}_novel.csv", index=False, encoding="utf-8-sig")
        stats[tag] = {
            "요청_수": N_SAMPLE, "출력_수": len(raw),
            "유효": len(good), "유효율_%": round(len(good) / max(len(raw), 1) * 100, 2),
            "고유": len(uniq), "고유율_%": round(len(uniq) / max(len(good), 1) * 100, 2),
            "신규(ChEMBL37·학습셋에 없음)": len(novel),
            "신규율_%": round(len(novel) / max(len(uniq), 1) * 100, 2),
        }
        print(f"    {tag:8s} 유효 {len(good)} · 고유 {len(uniq)} · 신규 {len(novel)}")

    meta = {
        "모델": "REINVENT4 4.9.34 — SMILES 생성 RNN (3층 LSTM, 파라미터 5,880,195개)",
        "사전학습_prior": {
            "파일": PRIOR.name, "출처": "REINVENT4 PubChem prior bundle (Zenodo 10.5281/zenodo.15641296)",
            "성격": "일반 de novo 생성 모델. 특정 타겟에 맞춰져 있지 않다.",
        },
        "전이학습": {
            "목적": "생성 분포를 ALK 저해제 쪽으로 옮긴다",
            "학습_데이터": f"ChEMBL ALK pIC50 >= {ACTIVE_CUTOFF} 분자 {len(act)}개",
            "학습/검증": [len(tr), len(val)], "epoch": EPOCHS, "batch_size": 50, "장치": "CPU",
            "출력_모델": tl_model.name,
        },
        "샘플링": {"요청_분자_수": N_SAMPLE, "unique_molecules": True, "randomize_smiles": True},
        "생성_결과": stats,
        "신규성_기준": "ChEMBL 37 전체 canonical SMILES 및 전이학습에 쓴 ALK 활성 분자에 없는 구조",
        "한계": (
            "생성 모델은 '그럴듯한 SMILES'를 만들 뿐 합성 가능성이나 활성을 보장하지 않는다. "
            "전이학습은 학습한 활성 분자 계열을 모방하므로 신규성이 높아도 골격이 유사할 수 있다. "
            "생성 분자는 다음 단계에서 ChEMBL 후보와 똑같은 필터·모델을 통과해야만 후보로 올라간다."
        ),
    }
    (EXP / "reinvent_generation_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'reinvent_generation_meta.json'}")


if __name__ == "__main__":
    sys.exit(main())
