"""
run_all.py — 전 과정을 순서대로 다시 돌린다.

사용:
    python run_all.py              # 00 ~ 26 전부 (전체 수 시간, 도킹은 Docker 필요)
    python run_all.py --from 05    # 05단계부터
    python run_all.py --only 11    # 한 단계만
    python run_all.py --report     # 보고서까지 (UPSTAGE_API_KEY 필요)

각 단계는 experiment/ 에 산출물을 남기고, 다음 단계는 그 파일만 읽는다.
중간에 실패하면 거기서 멈춘다. 실패를 건너뛰지 않는다.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parent
PY = sys.executable

# 순서는 각 스크립트가 읽는 입력 파일과 만드는 출력 파일을 따라 정했다.
# (예: 09b 는 25 가 만든 admet_gate_all.csv 를 읽으므로 25 뒤에 온다.)
STEPS = [
    ("00", "code/00_target_evidence.py", "질병·타겟·구조 근거 수집 (공개 DB)"),
    ("01", "code/01_fetch_alk_activity.py", "ChEMBL ALK IC50 수집·정제"),
    ("02", "code/02_screen_chembl.py", "강의 배포본 재현 검산 (512 → 453 → 442)"),
    ("03", "code/03_alk_gnn_train.py", "ALK 활성 D-MPNN 학습 (앙상블·분할 비교)"),
    ("04", "code/04_solubility_mlp.py", "용해도 MLP 학습"),
    ("02b", "code/02b_screen_full.py", "ChEMBL 전체 2,897,819개 파싱·Lipinski (약 24분)"),
    ("04b", "code/04b_solubility_full.py", "Ro5 통과 분자 전체에 용해도 적용"),
    ("05b", "code/05b_predict_full.py", "전체 활성 예측 + 신뢰도 관문 (약 61분)"),
    ("06", "code/06_admet.py", "ADMET-AI 안전 관문 — 후보 전부 (약 37분)"),
    ("19", "code/19_second_activity_model.py", "두 번째 활성 모델(ECFP4+부스팅) 학습·비교"),
    ("20", "code/20_consensus_activity.py", "두 활성 모델의 합의 관문"),
    ("21", "code/21_external_library.py", "ChEMBL 밖 ZINC20 라이브러리 수집·Ro5"),
    ("22", "code/22_zinc_screen.py", "ZINC 분자에 용해도·두 활성 모델 적용"),
    ("07", "code/07_reinvent_expand.py", "REINVENT4 생성 (사전학습·전이학습)"),
    ("08", "code/08_generated_screen.py", "생성 분자에 동일 관문 적용"),
    ("23", "code/23_reinvent_rl.py", "REINVENT4 강화학습 (점수 함수로 탐색)"),
    ("24", "code/24_rl_screen.py", "강화학습 분자에 동일 관문 적용"),
    ("25", "code/25_merge_sources.py", "세 출처 통합 + 출처별 ADMET"),
    ("09b", "code/09b_prefilter_for_docking.py", "도킹 대상을 화학 기준으로 추림"),
    ("12", "code/12_prepare_docking.py", "GNINA 도킹 입력 준비 (수용체·리간드)"),
    ("13", "code/13_docking_gnina.py", "GNINA 도킹 — 결합 강도 (Docker 필요)"),
    ("15", "code/15_generated_admet_dock.py", "생성 분자에 ADMET·도킹까지 동일 적용"),
    ("09", "code/09_shape_similarity.py", "최종 후보와 공결정 리간드의 3D 중첩"),
    ("14", "code/14_ranking_metrics.py", "활성 모델 순위 성능·도킹과의 일치도"),
    ("10", "code/10_final_selection.py", "최종 후보 선정·검산표"),
    ("16", "code/16_structure_features.py", "최종 후보의 부분구조를 SMARTS 로 검증"),
    ("17", "code/17_confidence_sample.py", "신뢰도 관문 그림용 표본"),
    ("18", "code/18_throughput.py", "계산별 실측 처리량"),
    ("26", "code/26_docking_by_source.py", "도킹 결과·최종 후보를 출처별로 요약"),
    ("27", "code/27_references.py", "참고문헌 목록을 DOI 로 조회해 만든다 (인터넷 필요)"),
    ("11", "code/11_figures.py", "그림 생성"),
]


def run(path, desc):
    print(f"\n{'='*70}\n{path}  —  {desc}\n{'='*70}", flush=True)
    t = time.time()
    r = subprocess.run([PY, "-u", str(ROOT / path)], cwd=str(ROOT))
    if r.returncode != 0:
        sys.exit(f"\n실패: {path} (종료 코드 {r.returncode}) — 여기서 멈춘다.")
    print(f"  ({time.time()-t:.0f}초)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="00")
    ap.add_argument("--only")
    ap.add_argument("--report", action="store_true", help="보고서 생성까지 수행")
    a = ap.parse_args()

    steps = STEPS
    if a.only:
        steps = [s for s in STEPS if s[0] == a.only]
        if not steps:
            sys.exit(f"그런 단계가 없다: {a.only}")
    else:
        nums = [s[0] for s in STEPS]
        if a.start not in nums:
            sys.exit(f"그런 단계가 없다: {a.start} (가능: {', '.join(nums)})")
        steps = STEPS[nums.index(a.start):]   # 목록 순서를 따른다 (번호 크기순이 아니다)

    for num, path, desc in steps:
        run(path, desc)

    if a.report:
        run("report/build_report.py", "Solar Pro 4 보고서 생성 + DOCX 조판")

    print("\n완료. experiment/key_numbers.json 으로 수치를 확인한다.")


if __name__ == "__main__":
    sys.exit(main())
