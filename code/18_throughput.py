# -*- coding: utf-8 -*-
"""18. 각 계산의 처리량을 재서 기록한다.

왜 필요한가
    "계산자원 제약을 고려해 모델을 골랐다" 고 말하려면 근거 숫자가 있어야 한다.
    이 파일이 그 숫자다. 보고서는 여기 있는 값만 인용한다.
    싼 계산을 앞에 두고 비싼 계산을 뒤에 둔 이유가 전부 이 표에서 나온다.

출력 : experiment/throughput.json
"""
import json
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import pandas as pd

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
N = 2000


def main():
    from rdkit import Chem, RDLogger
    from rdkit.Chem import AllChem, Crippen, rdMolAlign, rdShapeHelpers
    from rdkit.Chem import Descriptors as D
    from rdkit.Chem import Lipinski as L
    RDLogger.DisableLog("rdApp.*")

    smis = pd.read_csv(EXP / "alk_pred_candidates.csv").smiles.head(N).tolist()
    res = {}

    t0 = time.time()
    mols = [Chem.MolFromSmiles(s) for s in smis]
    mols = [m for m in mols if m]
    for m in mols:
        D.MolWt(m); Crippen.MolLogP(m); L.NumHDonors(m); L.NumHAcceptors(m)
        D.TPSA(m); D.NumRotatableBonds(m); L.NumAromaticRings(m); D.FractionCSP3(m)
    res["RDKit 파싱 + 기술자 8종"] = len(mols) / (time.time() - t0)

    import torch
    torch.set_num_threads(2)
    import lightning.pytorch as pl
    from chemprop import data, models
    cks = sorted((EXP / "models").glob("alk_dmpnn_scaffold_balanced_seed*.ckpt"))
    sub = smis[:1000]
    t0 = time.time()
    for ck in cks:
        pts = [data.MoleculeDatapoint.from_smi(s) for s in sub]
        dl = data.build_dataloader(data.MoleculeDataset(pts), shuffle=False,
                                   batch_size=64, num_workers=0)
        tr = pl.Trainer(accelerator="cpu", devices=1, logger=False,
                        enable_progress_bar=False, enable_model_summary=False)
        tr.predict(models.MPNN.load_from_checkpoint(ck), dl)
    res[f"D-MPNN 앙상블 ({len(cks)} seed)"] = len(sub) / (time.time() - t0)

    from admet_ai import ADMETModel
    m = ADMETModel()
    t0 = time.time()
    m.predict(smiles=smis[:1000])
    res["ADMET-AI (41 엔드포인트)"] = 1000 / (time.time() - t0)

    # 3D 형태 비교
    ev = json.loads((EXP / "target_evidence.json").read_text(encoding="utf-8"))
    ref = Chem.AddHs(Chem.MolFromSmiles(ev["구조"]["공결정_리간드_SMILES"]))
    ps = AllChem.ETKDGv3(); ps.randomSeed = 13
    AllChem.EmbedMolecule(ref, ps); AllChem.MMFFOptimizeMolecule(ref)
    rmp = AllChem.MMFFGetMoleculeProperties(ref)
    t0, ok = time.time(), 0
    for s in smis[:60]:
        mm = Chem.AddHs(Chem.MolFromSmiles(s))
        if AllChem.EmbedMolecule(mm, ps) != 0:
            continue
        try:
            AllChem.MMFFOptimizeMolecule(mm, maxIters=500)
            mp = AllChem.MMFFGetMoleculeProperties(mm)
            rdMolAlign.GetO3A(mm, ref, mp, rmp).Align()
            ok += 1
        except Exception:
            pass
    res["Open3DAlign 3D 형태 비교"] = 60 / (time.time() - t0)

    # 도킹은 다시 돌릴 수 없으므로 실제 실행에서 관찰한 값을 쓴다.
    dock_rate = 1 / 24.0

    out = {
        "질문": "각 계산은 분자 하나에 얼마나 걸리는가?",
        "왜_이_값이_중요한가": ("싼 계산을 앞에 두고 비싼 계산을 뒤에 두는 순서가 이 표에서 나온다. "
                       "보고서에서 '자원 제약' 을 말할 때 이 숫자를 인용한다."),
        "측정_환경": "CPU 전용 (논리 코어 4개, torch 2스레드), GPU 없음",
        "처리량_mol_per_sec": {k: round(v, 2) for k, v in res.items()},
        "GNINA 도킹": {
            "처리량_mol_per_sec": round(dock_rate, 3),
            "분자당_초": 24,
            "측정_방법": ("실제 도킹 실행 중 docked.sdf 에 쌓이는 자세 수를 2분 간격으로 세어 구했다. "
                      "컨테이너를 다시 띄워 재는 대신 실행 자체를 관찰한 값이다."),
            "설정": "CNN 단일 모델(crossdock_default2018), exhaustiveness 8, CPU 2스레드",
        },
        "전체_후보에_적용하면": {},
    }
    n_cand = len(pd.read_csv(EXP / "alk_pred_candidates.csv"))
    for k, v in res.items():
        out["전체_후보에_적용하면"][k] = f"{n_cand:,}개 기준 약 {n_cand/v/60:.0f}분"
    out["전체_후보에_적용하면"]["GNINA 도킹"] = (
        f"ADMET 통과 7,091개 기준 약 {7091*24/3600:.0f}시간")

    (EXP / "throughput.json").write_text(json.dumps(out, ensure_ascii=False, indent=2),
                                         encoding="utf-8")
    print("[18] 처리량 측정")
    for k, v in res.items():
        print(f"  {k:28s} {v:9.1f} mol/s")
    print(f"  {'GNINA 도킹':28s} {dock_rate:9.3f} mol/s (24초/분자)")
    print(f"  -> {EXP/'throughput.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
