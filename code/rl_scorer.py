# -*- coding: utf-8 -*-
"""REINVENT 강화학습용 점수 함수 — 표준입력의 SMILES 에 ALK 활성 예측값을 돌려준다.

왜 ECFP 모델인가
    강화학습은 생성 → 채점 → 갱신을 수백 번 반복한다. 매 단계마다 수십~수백 개를
    채점하므로 점수 함수는 빨라야 한다. ECFP+부스팅은 D-MPNN 보다 약 100배 빠르고,
    같은 데이터로 학습해 같은 것을 본다. D-MPNN 은 강화학습이 끝난 뒤 생성 분자를
    거를 때 쓴다(합의 관문).

REINVENT 의 ExternalProcess 컴포넌트가 이 스크립트를 호출한다.
표준입력: SMILES 한 줄에 하나.  표준출력: {"version":1,"payload":{"predictions":[...]}}
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator as fpg

RDLogger.DisableLog("rdApp.*")
EXP = Path(__file__).resolve().parents[1] / "experiment"

b = joblib.load(EXP / "models" / "alk_ecfp_gb.joblib")
gen = fpg.GetMorganGenerator(radius=b["radius"], fpSize=b["n_bits"])

smiles = [s.strip() for s in sys.stdin.readlines() if s.strip()]
X = np.zeros((len(smiles), b["n_bits"]), dtype=np.uint8)
valid = []
for i, s in enumerate(smiles):
    m = Chem.MolFromSmiles(s)
    if m is None:
        continue
    X[i] = np.frombuffer(gen.GetFingerprintAsNumPy(m).tobytes(), dtype=np.uint8)
    valid.append(i)

pred = np.zeros(len(smiles))
if valid:
    pred[valid] = b["model"].predict(X[valid])
# 파싱이 안 되는 분자는 0 점을 준다 (REINVENT 가 그런 분자를 피하도록).
print(json.dumps({"version": 1, "payload": {"predictions": [float(x) for x in pred]}}))
