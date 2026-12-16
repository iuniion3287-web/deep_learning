"""
90_sync_submission.py — 제출용 폴더(C:\\Users\\JSD\\Desktop\\deep_learning_제출)에 필요한 것만 복사한다.

작업 폴더에는 중간 산출물과 대용량 원자료가 섞여 있다. 제출본에는
교수님이 clone 해서 재현할 때 꼭 필요한 것만 넣는다.

제외하는 것
    data/raw/chembl_37_chemreps.txt.gz   293 MB — README 의 URL 로 다시 받는다
    experiment/reinvent/*.model          23 MB 전이학습 가중치 (스크립트가 다시 만든다)
    experiment/reinvent/*_sampled.csv    원본 샘플링 결과 (신규 분자만 *_novel.csv 로 남긴다)
    reference_zip/ notes/ .venv/ .env    강의 배포본 사본·작업 메모·비밀값

사용: python code/90_sync_submission.py
"""

from __future__ import annotations

import shutil
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pathlib import Path

SRC = Path(r"C:\Users\JSD\Desktop\deep-learning")
DST = Path(r"C:\Users\JSD\Desktop\deep_learning_제출")

COPY_FILES = ["README.md", "requirements.txt", "run_all.py", "opencode.json",
              ".gitignore", ".env.example"]
COPY_DIRS = ["code", "skill", "report", "experiment", "data"]

# full_screen 은 전체 스크리닝의 중간 조각(약 342MB)이다. 코드로 다시 만들 수 있고
# 요약은 counts_full.csv·full_screen_meta.json 에 있으므로 제출물에 넣지 않는다.
SKIP_DIR_NAMES = {"__pycache__", ".venv", "raw", "full_screen", ".omc", "zinc", "zinc_screen",
                  "admet_parts_all", "gnn_parts", "cheap_pass", "pred_parts", "ens_parts",
                  # TensorBoard 로그(61MB). 학습 곡선은 rl_results CSV 에 있다.
                  "rl_tb_0", "rl_tb",
                  # ADMET 조각 파일(140MB). 합본은 admet_gate.csv 에 있다.
                  "admet_parts"}
SKIP_SUFFIX = {".pyc"}
SKIP_NAMES = {".env", "prior_sampled.csv", "focused_sampled.csv",
              # 중간 산출물: 각각 115MB·24MB 이고 다음 단계 입력일 뿐이다.
              "solubility_full.csv", "alk_pred_full.csv",
              "zinc_candidates.csv", "alk_pred_consensus.csv",
              "admet_gate_all.csv", "admet_gate.csv"}
SKIP_PATTERNS = ["TL_alk_focused", ".model"]
MAX_MB = 95  # GitHub 권고 한도


def keep(p: Path) -> bool:
    if any(part in SKIP_DIR_NAMES for part in p.parts):
        return False
    if p.suffix in SKIP_SUFFIX or p.name in SKIP_NAMES:
        return False
    if any(s in p.name for s in SKIP_PATTERNS):
        return False
    if p.stat().st_size > MAX_MB * 1024 * 1024:
        print(f"  ! 너무 큼({p.stat().st_size/1e6:.0f} MB) 제외: {p}")
        return False
    return True


def main():
    DST.mkdir(parents=True, exist_ok=True)
    n, total = 0, 0
    for name in COPY_FILES:
        s = SRC / name
        if s.exists():
            shutil.copy2(s, DST / name)
            n += 1
            total += s.stat().st_size
    for d in COPY_DIRS:
        base = SRC / d
        if not base.exists():
            continue
        for p in base.rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(SRC)
            if not keep(rel):
                continue
            out = DST / rel
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(p, out)
            n += 1
            total += p.stat().st_size
    print(f"[90] 제출 폴더 동기화 완료: {n}개 파일 · {total/1e6:.1f} MB")
    print(f"  -> {DST}")
    for d in sorted(DST.iterdir()):
        if d.is_dir():
            cnt = sum(1 for _ in d.rglob("*") if _.is_file())
            print(f"     {d.name}/  {cnt}개")


if __name__ == "__main__":
    sys.exit(main())
