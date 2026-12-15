# -*- coding: utf-8 -*-
"""16. 최종 후보의 부분구조를 코드로 확인한다.

왜 필요한가
    보고서를 쓰는 모델에게 SMILES 를 주고 "구조를 설명하라" 고 하면 고리 이름을 추측한다.
    실제로 1위 후보에 없는 '피라졸', 3위 후보에 없는 '피페라진·푸란' 을 썼다.
    숫자는 파일에서만 가져오게 막아 두었으므로, 구조 이름도 같은 방식으로 막아야 한다.
    여기서 SMARTS 로 직접 맞춰 본 결과만 보고서에 넘긴다.

입력 : experiment/final_candidates.csv, experiment/final_candidates_generated.csv
출력 : experiment/structure_features.json
"""
import json
import sys
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors as D
from rdkit.Chem.Scaffolds import MurckoScaffold as M

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"

# (이름, SMARTS). 이름은 보고서에 그대로 쓰이므로 정확해야 한다.
GROUPS = [
    ("피리딘", "c1ccncc1"), ("피리미딘", "c1cncnc1"), ("피라졸", "c1cc[nH]n1"),
    ("이미다졸", "c1cnc[nH]1"), ("트라이아진", "C1=NC(=NC(=N1))"), ("퓨린", "c1ncc2[nH]cnc2n1"),
    ("인돌", "c1ccc2[nH]ccc2c1"), ("퀴놀린", "c1ccc2ncccc2c1"), ("푸란", "c1ccoc1"),
    ("티오펜", "c1ccsc1"), ("옥사졸", "c1cocn1"), ("티아졸", "c1cscn1"),
    ("피페리딘", "C1CCNCC1"), ("피페라진", "C1CNCCN1"), ("모르폴린", "C1COCCN1"),
    ("피롤리딘", "C1CCNC1"), ("사이클로헥산", "C1CCCCC1"), ("벤젠고리", "c1ccccc1"),
    ("아마이드", "C(=O)N"), ("벤즈아마이드", "c1ccccc1C(=O)N"), ("요소(urea)", "NC(=O)N"),
    ("설폰아마이드", "S(=O)(=O)N"), ("에스터", "C(=O)OC"), ("나이트릴", "C#N"),
    ("할로젠(F)", "[F]"), ("할로젠(Cl)", "[Cl]"), ("할로젠(Br)", "[Br]"),
    ("하이드록실", "[OX2H]"), ("1차 아민", "[NX3;H2;!$(NC=O)]"),
    ("구아니딘/아미딘", "[NX3][CX3]=[NX2]"),
]

# 반응성·독성 경고 작용기. 통과했더라도 보고서에서 짚어야 한다.
ALERTS = [
    ("설포닐 플루오라이드", "S(=O)(=O)F", "공유결합을 형성하는 반응성 작용기(친전자성 warhead)"),
    ("산 염화물", "C(=O)Cl", "물과 빠르게 반응하는 반응성 작용기"),
    ("마이클 수용체", "C=CC(=O)", "단백질 시스테인과 공유결합할 수 있다"),
    ("에폭사이드", "C1OC1", "친전자성 고리로 비특이 반응 위험"),
    ("나이트로", "[N+](=O)[O-]", "변이원성과 연관되는 경우가 많다"),
    ("알데하이드", "[CX3H1](=O)[#6]", "단백질과 가역적 공유결합을 만들 수 있다"),
]


def profile(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    found = [n for n, sma in GROUPS
             if m.HasSubstructMatch(Chem.MolFromSmarts(sma))]
    alerts = [{"작용기": n, "뜻": why} for n, sma, why in ALERTS
              if m.HasSubstructMatch(Chem.MolFromSmarts(sma))]
    ri = m.GetRingInfo()
    return {
        "확인된_부분구조": found,
        "반응성_경고": alerts,
        "고리_수": ri.NumRings(),
        "방향족_고리_수": sum(1 for r in ri.AtomRings()
                        if all(m.GetAtomWithIdx(i).GetIsAromatic() for i in r)),
        "회전가능결합": int(D.NumRotatableBonds(m)),
        "무거운_원자_수": m.GetNumHeavyAtoms(),
        "골격(Bemis-Murcko)": M.MurckoScaffoldSmiles(mol=m) or "(비고리)",
    }


def main():
    out = {
        "질문": "최종 후보에 실제로 들어 있는 부분구조는 무엇인가?",
        "왜_이_파일이_있나": ("보고서를 쓰는 모델이 SMILES 를 보고 고리 이름을 추측하면 틀린다. "
                      "실제로 없는 작용기를 쓴 적이 있다. 구조 이름도 숫자와 같이 "
                      "계산 결과에서만 가져와야 한다."),
        "방법": "RDKit SMARTS 부분구조 매칭. 목록에 없는 작용기는 확인하지 않았다는 뜻이지 없다는 뜻이 아니다.",
    }
    for key, fname in [("ChEMBL_최종후보", "final_candidates.csv"),
                       ("생성분자_최종후보", "final_candidates_generated.csv")]:
        path = EXP / fname
        if not path.exists():
            continue
        df = pd.read_csv(path)
        rows = []
        for _, r in df.iterrows():
            p = profile(r.smiles)
            if p is None:
                continue
            rows.append({"순위": int(r["rank"]), "id": r.get("id", r.get("source", "")),
                         "smiles": r.smiles, **p})
        out[key] = rows
        n_alert = sum(1 for x in rows if x["반응성_경고"])
        print(f"  {key}: {len(rows)}개 · 반응성 경고 있는 후보 {n_alert}개")
        for x in rows:
            if x["반응성_경고"]:
                print(f"    {x['순위']}위 {x['id']}: "
                      f"{', '.join(a['작용기'] for a in x['반응성_경고'])}")

    (EXP / "structure_features.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'structure_features.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
