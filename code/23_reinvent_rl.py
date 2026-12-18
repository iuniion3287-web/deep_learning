# -*- coding: utf-8 -*-
"""23. REINVENT 강화학습으로 ALK 쪽 분자를 '만들어 간다'.

전이학습과 무엇이 다른가
    07단계의 전이학습은 알려진 ALK 저해제 703개를 모방하도록 생성 분포를 옮긴 것이다.
    모방이므로 학습 분자와 닮은 것이 나온다.
    강화학습은 다르다. 생성한 분자를 **점수 함수로 채점해** 점수가 높은 쪽으로 모델을
    갱신한다. 학습 데이터에 없는 구조라도 점수가 높으면 그쪽으로 간다. 즉 모방이 아니라
    탐색이다. REINVENT 를 쓰는 본래 방식이기도 하다.

점수 함수 (무엇을 좋다고 가르치는가)
    ALK 활성 예측 (ECFP4+부스팅)  : 높을수록 좋다. 주 목표.
    QED                          : 약물 유사성. 활성만 좇다가 이상한 분자가 되는 것을 막는다.
    분자량                        : 과하게 커지는 것을 막는다 (생성 모델이 흔히 보이는 실패).
    경보 구조 (custom_alerts)     : 반응성 작용기를 피한다.
    가중치를 둔 기하평균으로 합친다. 한 항목이 0 이면 전체가 0 이 되어, 한쪽만 좋은
    분자가 살아남지 못한다.

입력 : experiment/reinvent/TL_alk_focused.model (전이학습 모델을 출발점으로 쓴다)
출력 : experiment/reinvent/rl_results_1.csv, experiment/reinvent_rl_meta.json

사용: python code/23_reinvent_rl.py [--steps 100]
"""
import argparse
import json
import subprocess
import os
import shutil
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
RUN = EXP / "reinvent"
# 특정 PC 경로를 쓰지 않는다: 현재 Python 환경과 PATH 에서 찾는다.
PYTHON_EXE = Path(sys.executable)
REINVENT_EXE = Path(shutil.which("reinvent") or
                    PYTHON_EXE.parent / ("reinvent.exe" if os.name == "nt" else "reinvent"))
SCORER = ROOT / "code" / "rl_scorer.py"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=100)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()

    agent = RUN / "TL_alk_focused.model"
    if not agent.exists():
        sys.exit(f"{agent} 가 없다. code/07_reinvent_expand.py 를 먼저 돌린다.")

    toml = RUN / "rl.toml"
    toml.write_text(f'''run_type = "staged_learning"
device = "cpu"
tb_logdir = "rl_tb"

[parameters]
summary_csv_prefix = "rl_results"
use_checkpoint = false
prior_file = "{agent.as_posix()}"
agent_file = "{agent.as_posix()}"
batch_size = {a.batch}
randomize_smiles = true

[learning_strategy]
type = "dap"
sigma = 128
rate = 0.0001

[[stage]]
chkpt_file = "rl_stage1.chkpt"
termination = "simple"
max_score = 1.0
min_steps = {max(1, a.steps - 1)}
max_steps = {a.steps}

[stage.scoring]
type = "geometric_mean"

[[stage.scoring.component]]
[stage.scoring.component.ExternalProcess]
[[stage.scoring.component.ExternalProcess.endpoint]]
name = "ALK 활성 예측 (ECFP4+부스팅)"
weight = 3
params.executable = "{PYTHON_EXE.as_posix()}"
params.args = "{SCORER.as_posix()}"
params.property = "predictions"
transform.type = "sigmoid"
transform.high = 9.0
transform.low = 6.0
transform.k = 0.5

[[stage.scoring.component]]
[stage.scoring.component.QED]
[[stage.scoring.component.QED.endpoint]]
name = "QED (약물 유사성)"
weight = 1

[[stage.scoring.component]]
[stage.scoring.component.MolecularWeight]
[[stage.scoring.component.MolecularWeight.endpoint]]
name = "분자량"
weight = 1
transform.type = "double_sigmoid"
transform.high = 500.0
transform.low = 250.0
transform.coef_div = 500.0
transform.coef_si = 20.0
transform.coef_se = 20.0

[[stage.scoring.component]]
[stage.scoring.component.CustomAlerts]
[[stage.scoring.component.CustomAlerts.endpoint]]
name = "경보 구조 회피"
params.smarts = [
  "[*;r8]", "[*;r9]", "[*;r10]",
  "S(=O)(=O)F", "C(=O)Cl", "C1OC1", "[N+](=O)[O-]",
]
''', encoding="utf-8")

    print(f"[23] REINVENT 강화학습 — {a.steps} 스텝 · batch {a.batch}")
    t0 = time.time()
    r = subprocess.run([str(REINVENT_EXE), str(toml)], cwd=str(RUN),
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.time() - t0
    if r.returncode != 0:
        print(r.stdout[-2500:]); print(r.stderr[-2500:])
        sys.exit("REINVENT 강화학습 실패")
    print(f"  완료 {dt/60:.1f}분 ({dt/max(a.steps,1):.1f}초/스텝)")

    out = sorted(RUN.glob("rl_results_*.csv"))
    print(f"  결과 파일: {[p.name for p in out]}")
    meta = {
        "질문": "점수 함수를 보고 분자를 만들어 가면 더 나은 후보가 나오는가?",
        "전이학습과의_차이": ("전이학습은 알려진 저해제를 모방해 분포를 옮긴다. 강화학습은 생성한 "
                      "분자를 채점해 점수가 높은 쪽으로 모델을 갱신한다. 학습 데이터에 없는 "
                      "구조라도 점수가 높으면 그쪽으로 간다."),
        "출발점": "전이학습 모델 (ALK 저해제 703개로 학습한 focused 모델)",
        "점수_함수": {
            "합성_방식": "가중 기하평균 — 한 항목이 0 이면 전체가 0 이다",
            "항목": [
                {"이름": "ALK 활성 예측 (ECFP4+부스팅)", "가중치": 3,
                 "변환": "sigmoid (6.0 → 9.0)",
                 "이유": "주 목표. 강화학습은 수백 번 채점하므로 빠른 모델이어야 한다."},
                {"이름": "QED", "가중치": 1, "이유": "활성만 좇다가 약물 같지 않은 분자가 되는 것을 막는다"},
                {"이름": "분자량", "가중치": 1, "변환": "double_sigmoid (250~500)",
                 "이유": "생성 모델이 흔히 분자를 키워 점수를 올리는 것을 막는다"},
                {"이름": "경보 구조 회피", "이유": "반응성 작용기와 큰 고리를 피한다"},
            ],
        },
        "설정": {"스텝": a.steps, "batch_size": a.batch, "learning_strategy": "dap (sigma 128)",
               "장치": "CPU"},
        "소요_시간_분": round(dt / 60, 1),
        "스텝당_초": round(dt / max(a.steps, 1), 1),
    }
    (EXP / "reinvent_rl_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {EXP/'reinvent_rl_meta.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
