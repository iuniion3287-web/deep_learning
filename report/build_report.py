"""
build_report.py — Solar Pro 4 가 skill/screening-report/SKILL.md 를 읽고 보고서를 쓰게 한 뒤 DOCX 로 조판한다.

과제 요건: **최종 보고서를 쓰는 모델은 Solar Pro 4 다.**
이 스크립트는 문장을 만들지 않는다. 다음만 한다.
  1. experiment/ 의 실제 계산 파일에서 '사실 묶음'을 만든다 (여기 없는 수는 보고서에 못 들어간다)
  2. SKILL.md 를 지침으로 그대로 넣고 Solar Pro 4 에 절 단위로 작성을 요청한다
  3. 돌아온 문장을 report/sections.json 에 저장하고 report/final.pdf 로 조판한다
     (완성된 PDF 는 바탕화면에 '딥러닝_보고서.pdf' 로도 복사된다)

문장을 고치고 싶으면 이 파일이 아니라 skill/screening-report/SKILL.md 를 고쳐 다시 실행한다.

사용법
    python report/build_report.py                # 생성 + 조판 (UPSTAGE_API_KEY 필요)
    python report/build_report.py --dry          # API 없이 사실 묶음만 출력
    python report/build_report.py --typeset-only # 이미 쓴 본문(report/sections/0.md ~ 8.md)만 조판

API 키는 환경변수 UPSTAGE_API_KEY 또는 저장소 루트의 .env 에서 읽는다. .env 는 커밋하지 않는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
FIG = EXP / "figures"
OUT = ROOT / "report"
SKILL = ROOT / "skill" / "screening-report" / "SKILL.md"

API_URL = "https://api.upstage.ai/v1/chat/completions"
# 모델과 추론 수준은 환경 변수로 바꿀 수 있다(교수님이 solar-pro-4 / solar-mini-4-5 와 reasoning 수준을
# 바꿔 가며 재현하므로). 공식 문서: 두 모델 모두 컨텍스트 512K·최대 출력 128K, reasoning_effort 는
# none·minimal(끔) / low·medium·high·xhigh·max(켬)이고 생략하면 꺼진다. 추론 토큰은 max_tokens 에
# 포함되므로 추론을 켜면 max_tokens 를 크게 잡아야 한다(작으면 본문이 비고 finish_reason=length).
MODEL = os.environ.get("SOLAR_MODEL", "solar-pro-4").strip()
REASONING = os.environ.get("SOLAR_REASONING", "high").strip().lower()  # 테스트로 고정한 수준(SKILL.md). 끄려면 none
REASONING_ON = REASONING in {"low", "medium", "high", "xhigh", "max"}
MAX_TOKENS = int(os.environ.get("SOLAR_MAX_TOKENS", "0") or 0) or (32000 if REASONING_ON else 1800)
HTTP_TIMEOUT = 900 if REASONING_ON else 180
LAST_USAGE = {}
# Upstage 는 frequency_penalty 기본값이 0 이 아니다. 보고서는 용어를 일관되게 반복해야 하므로 0 으로 고정한다.
FREQUENCY_PENALTY = 0.0
TEMPERATURE = 0.2


# ---------------------------------------------------------------- 읽기 도우미
def jread(path: Path):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# 참고문헌: 방법 설명을 본문에 길게 쓰는 대신 [번호] 로 인용해 본문을 줄인다(분량에는 참고문헌도 포함).
# 번호는 experiment/references.json 의 순서이고, 조판할 때 실제 인용된 것만 첫 인용 순서로 다시 매긴다.
REFS = (json.loads((EXP / "references.json").read_text(encoding="utf-8"))["참고문헌"]
        if (EXP / "references.json").exists() else [])
REF_NO = {r["key"]: i + 1 for i, r in enumerate(REFS)}
CITE_RE = re.compile(r"\[(\d+(?:\s*,\s*\d+)*)\]")
# 절마다 인용해도 되는 문헌과, 최소 몇 번은 인용해야 하는지(설명을 인용으로 대신했는지 점검)
SECTION_REFS = {
    "1.": ["opentargets", "kwak2010", "crizotinib_sbdd", "chembl"],
    "2.": ["rdkit", "lipinski", "bemis", "esol", "dmpnn", "chemprop", "ecfp", "sklearn", "admetai",
           "open3dalign", "gnina", "reinvent4"],
    "3.": ["chembl", "zinc20", "lipinski"],
    "4.": ["dmpnn", "chemprop", "ecfp", "sklearn", "esol", "admetai", "pains", "brenk"],
    "5.": ["gnina", "open3dalign", "crizotinib_sbdd"],
    "6.": ["reinvent4", "zinc20", "qed", "pains", "brenk", "ecfp", "dmpnn", "chembl"],
    "7.": ["bemis", "open3dalign", "qed", "pains", "brenk"],
}
MIN_CITES = {"1.": 2, "2.": 3, "3.": 2, "4.": 2, "5.": 2, "6.": 3, "7.": 1}


def cite(*keys):
    """표 안에 넣는 인용 표기. 예: cite('dmpnn','chemprop') -> '[8,9]'"""
    nums = [REF_NO[k] for k in keys if k in REF_NO]
    return "[" + ",".join(map(str, nums)) + "]" if nums else ""


def ref_table(heading):
    """이 절에서 인용할 수 있는 문헌 번호표(모델에게 준다)."""
    keys = SECTION_REFS.get(heading[:2], [])
    if not keys or not REFS:
        return ""
    lines = [f"[{REF_NO[k]}] {REFS[REF_NO[k]-1]['용도']}" for k in keys if k in REF_NO]
    return ("\n\n=== 참고문헌 번호표 (이 절에서 인용할 수 있는 것만) ===\n" + "\n".join(lines) +
            "\n(번호표에 없는 번호는 쓰지 않는다. 저자·연도·제목은 본문에 쓰지 않는다.)")


def cread(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def api_key() -> str:
    k = os.environ.get("UPSTAGE_API_KEY", "").strip()
    if k:
        return k
    env = ROOT / ".env"
    if env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("UPSTAGE_API_KEY="):
                return line.split("=", 1)[1].strip()
    sys.exit("UPSTAGE_API_KEY 가 없다. .env.example 을 .env 로 복사해 키를 채운다.")


# ---------------------------------------------------------------- 검산
def verify() -> dict:
    """SKILL.md 0단계와 같은 검산을 코드로도 수행한다. 실패하면 생성을 중단한다."""
    key = jread(EXP / "key_numbers.json")
    if key is None:
        sys.exit("experiment/key_numbers.json 이 없다. code/10_final_selection.py 를 먼저 돌린다.")
    full_path = EXP / "counts_full.csv"
    full_screen = full_path.exists()
    counts = cread(full_path if full_screen else EXP / "counts.csv")
    audit = cread(EXP / "audit.csv")
    final = cread(EXP / "final_candidates.csv")

    stage = key["단계별_후보_수"]
    problems = []
    if full_screen:
        # 전체 스크리닝 경로: 배포 파일 전체 행과 Ro5 통과 수가 맞는지 본다.
        rows = {r["stage"]: int(r["n"]) for r in counts}
        for name, n in rows.items():
            if stage.get(name) != n:
                problems.append(f"counts_full.csv {name} {n} != key_numbers {stage.get(name)}")
        if rows.get("배포 파일 전체 행") != 2897819:
            problems.append(f"배포 파일 전체 행이 2,897,819 가 아니다: {rows.get('배포 파일 전체 행')}")
    else:
        rep_counts = int([r for r in counts if r["stage"] == "골격별 대표"][0]["n"])
        rep_audit = sum(1 for r in audit if r["status"] == "representative")
        if rep_counts != stage.get("골격별 대표"):
            problems.append(f"counts.csv 골격별 대표 {rep_counts} != key_numbers {stage.get('골격별 대표')}")
        if rep_audit != rep_counts:
            problems.append(f"audit.csv representative {rep_audit} != counts.csv {rep_counts}")
    if len(final) != stage.get("최종 보고 후보"):
        problems.append(f"final_candidates.csv {len(final)}행 != key_numbers {stage.get('최종 보고 후보')}")
    if not key["재현_검산_강의배포본"].get("일치"):
        problems.append("강의 배포본 재현 검산 불일치 (screen_meta.json 재현_런 확인)")
    for name in ["target_evidence.json", "screen_meta.json", "solubility_metrics.json",
                 "alk_gnn_metrics.json", "alk_pred_meta.json", "admet_meta.json",
                 "docking_by_source.json"]:
        if not (EXP / name).exists():
            problems.append(f"필수 파일 없음: experiment/{name}")
    if not (FIG / "figure_index.json").exists():
        problems.append("필수 파일 없음: experiment/figures/figure_index.json")

    if problems:
        print("검산 실패 — 보고서를 생성하지 않는다:")
        for p in problems:
            print("  -", p)
        sys.exit(1)

    print("[검산] 통과")
    if full_screen:
        print(f"  배포 파일 전체 {stage['배포 파일 전체 행']:,} 행에서 시작 "
              f"(표본이 아니다)")
        print(f"  Ro5 통과 {stage['Ro5 위반 <= 1']:,}")
    else:
        print(f"  골격별 대표 {rep_counts:,} (audit.csv 직접 집계 일치)")
    print(f"  최종 후보 {len(final)}개 · 상위 3개 {[r['id'] for r in final[:3]]}")
    print(f"  강의 배포본 재현: 512 → 453 → 442 일치")
    return key


# ---------------------------------------------------------------- 사실 묶음
# 절마다 필요한 사실만 보낸다. 전부 보내면 64KB 가 넘어 모델이 읽기 어렵고,
# 관계없는 수치가 섞여 들어갈 위험도 커진다. 키워드로 블록 제목을 고른다.
SECTION_FACTS = {
    "0.": ["검산용", "최종 후보", "생성 분자 최종", "세 출처"],
    "1.": ["질병·타겟", "활성 모델 성능"],
    "2.": ["처리량", "두 번째 활성 모델", "용해도 모델", "활성 모델 성능", "ADMET 관문",
           "REINVENT", "3D 중첩", "GNINA 도킹"],
    "3.": ["ChEMBL 전체 스크리닝", "전체 분자 용해도", "활성 예측 적용", "검산용",
           "ChEMBL 밖 라이브러리", "세 출처", "규칙 기반 필터"],
    "4.": ["활성 모델 성능", "활성 모델 순위", "두 번째 활성 모델", "합의 관문",
           "ADMET 관문", "용해도 모델", "세 출처"],
    "5.": ["GNINA 도킹", "도킹 대상 선별", "처리량", "활성 모델 순위", "출처별 도킹"],
    "6.": ["REINVENT", "강화학습", "생성 분자", "ChEMBL 밖 라이브러리", "세 출처"],
    "7.": ["최종 후보", "생성 분자 최종", "부분구조", "검산용"],
    "8.": ["검산용", "활성 예측 적용", "GNINA 도킹", "ChEMBL 밖 라이브러리",
           "도킹 대상 선별", "합의 관문", "출처별 도킹"],
}


def facts_for(heading: str, blocks: list) -> str:
    """이 절에 필요한 블록만 골라 잇는다."""
    keys = SECTION_FACTS.get(heading[:2], [])
    if not keys:
        return "".join(blocks)
    picked = [b for b in blocks if any(k in b.split("\n")[1] for k in keys)]
    head = "# 사실 묶음 — 이 절에 필요한 자료만 추렸다. 여기 없는 수치는 쓰지 않는다.\n"
    return head + "".join(picked)


def build_facts() -> str:
    ev = jread(EXP / "target_evidence.json")
    scr = jread(EXP / "screen_meta.json")
    sol = jread(EXP / "solubility_metrics.json")
    gnn = jread(EXP / "alk_gnn_metrics.json")
    act = jread(EXP / "alk_pred_meta.json")
    adm = jread(EXP / "admet_meta.json")
    gen = jread(EXP / "reinvent_generation_meta.json")
    gs = jread(EXP / "generated_screen_meta.json")
    shp = jread(EXP / "shape_meta.json")
    key = jread(EXP / "key_numbers.json")
    figs = jread(FIG / "figure_index.json")
    final = cread(EXP / "final_candidates.csv")
    gfinal = cread(EXP / "final_candidates_generated.csv")

    def trim(obj, limit=320):
        """아주 긴 설명 문장은 줄인다 (요약에 쓰지 않는 원문까지 보낼 이유가 없다)."""
        if isinstance(obj, dict):
            return {k: trim(v, limit) for k, v in obj.items()}
        if isinstance(obj, list):
            return [trim(v, limit) for v in obj]
        if isinstance(obj, str) and len(obj) > limit:
            return obj[:limit] + " …(생략)"
        return obj

    def block(title, obj):
        return (f"\n### {title}\n```json\n"
                f"{json.dumps(trim(obj), ensure_ascii=False, indent=1)}\n```\n")

    parts = ["# 사실 묶음 — 보고서에 쓸 수 있는 값은 이 안에 있는 것뿐이다.\n"]
    parts.append(block("질병·타겟·구조 근거 (experiment/target_evidence.json)", ev))
    parts.append(block("규칙 기반 필터와 재현 검산 (experiment/screen_meta.json)", scr))
    fs = jread(EXP / "full_screen_meta.json")
    if fs:
        parts.append(block("ChEMBL 전체 스크리닝 (experiment/full_screen_meta.json)", fs))
    sf = jread(EXP / "solubility_full_meta.json")
    if sf:
        parts.append(block("전체 분자 용해도 적용 (experiment/solubility_full_meta.json)", sf))
    # 04단계 메타에는 학습 당시 2만 개 표본에 적용한 결과가 남아 있다. 전체 스크리닝을
    # 돌린 뒤에는 그 수가 더 이상 맞지 않으므로, 모델 성능만 넘기고 적용 결과는 뺀다.
    # (적용 결과는 solubility_full_meta.json 에 있다.)
    sol_facts = dict(sol)
    if (EXP / "solubility_full_meta.json").exists():
        sol_facts.pop("적용_결과", None)
        sol_facts["적용_결과_위치"] = ("전체 분자에 적용한 결과는 solubility_full_meta.json 에 있다. "
                                "이 파일의 수치는 모델 학습·평가에 대한 것이다.")
    parts.append(block("용해도 모델 — 학습과 평가 (experiment/solubility_metrics.json)", sol_facts))
    parts.append(block("활성 모델 성능 (experiment/alk_gnn_metrics.json)", gnn))
    rank_m = jread(EXP / "alk_gnn_ranking_metrics.json")
    if rank_m:
        parts.append(block("활성 모델 순위 성능 · 도킹과의 일치도 "
                           "(experiment/alk_gnn_ranking_metrics.json)", rank_m))
    parts.append(block("활성 예측 적용 (experiment/alk_pred_meta.json)", act))
    parts.append(block("ADMET 관문 (experiment/admet_meta.json)", adm))
    if shp:
        parts.append(block("3D 중첩 보조 지표 (experiment/shape_meta.json)", shp))
    if gen:
        parts.append(block("REINVENT 생성 (experiment/reinvent_generation_meta.json)", gen))
    if gs:
        parts.append(block("생성 분자 스크리닝 비교 (experiment/generated_screen_meta.json)", gs))
    for title, fname in [
        ("두 번째 활성 모델과 성능 비교 (experiment/second_model_metrics.json)",
         "second_model_metrics.json"),
        ("두 활성 모델의 합의 관문 (experiment/consensus_meta.json)", "consensus_meta.json"),
        ("ChEMBL 밖 라이브러리 수집 (experiment/zinc_screen_meta.json)", "zinc_screen_meta.json"),
        ("ChEMBL 밖 라이브러리 스크리닝 (experiment/zinc_activity_meta.json)",
         "zinc_activity_meta.json"),
        ("REINVENT 강화학습 (experiment/reinvent_rl_meta.json)", "reinvent_rl_meta.json"),
        ("강화학습 분자 스크리닝 (experiment/rl_screen_meta.json)", "rl_screen_meta.json"),
        ("세 출처 통합과 출처별 ADMET (experiment/merged_sources_meta.json)",
         "merged_sources_meta.json"),
    ]:
        j = jread(EXP / fname)
        if j:
            parts.append(block(title, j))

    tp = jread(EXP / "throughput.json")
    if tp:
        parts.append(block("계산별 실측 처리량 (experiment/throughput.json)", tp))
    sf = jread(EXP / "structure_features.json")
    if sf:
        parts.append(block("최종 후보의 실제 부분구조 (experiment/structure_features.json)", sf))
        # 후보별 부분구조를 모델이 직접 세면 틀린다(2위에 없는 피롤리딘을 있다고 쓴 적이 있다).
        # 집계는 여기서 계산해 사실로 준다.
        cands = sf.get("ChEMBL_최종후보", [])
        if cands:
            from collections import Counter
            cnt = Counter(s for c in cands for s in set(c.get("확인된_부분구조", [])))
            top3 = [set(c.get("확인된_부분구조", [])) for c in cands[:3]]
            parts.append(block("부분구조 집계 (structure_features.json 에서 계산)", {
                "최종_후보_수": len(cands),
                "부분구조별_보유_후보_수": dict(cnt.most_common()),
                "상위3_모두가_공통으로_가진_부분구조": sorted(set.intersection(*top3)) if top3 else [],
                "후보별_부분구조": {c["id"]: c.get("확인된_부분구조", []) for c in cands},
                "주의": "'후보 전체' 라고 쓰려면 보유 후보 수가 최종_후보_수와 같아야 한다. 후보별 차이는 쓰지 않고 표 4 로 미룬다.",
            }))
    pre_m = jread(EXP / "docking_prefilter_meta.json")
    if pre_m:
        parts.append(block("도킹 대상 선별 근거 (experiment/docking_prefilter_meta.json)",
                           pre_m))
    dock_m = jread(EXP / "docking_meta.json")
    if dock_m:
        parts.append(block("GNINA 도킹 (experiment/docking_meta.json)", dock_m))
    dbs = jread(EXP / "docking_by_source.json")
    if dbs:
        parts.append(block("출처별 도킹 결과와 최종 후보 구성 (experiment/docking_by_source.json)", dbs))
    gad = jread(EXP / "generated_admet_dock_meta.json")
    if gad:
        parts.append(block("생성 분자에 같은 관문 적용 "
                           "(experiment/generated_admet_dock_meta.json)", gad))
    parts.append(block("검산용 핵심 수치 (experiment/key_numbers.json)", key))
    parts.append(block("그림 목록 (experiment/figures/figure_index.json)", figs))

    cols = ["rank", "id", "pIC50_pred", "pred_logS", "QED", "hERG", "DILI",
            "shape_tanimoto_3d", "scaffold"]
    rows = [{c: r.get(c, "") for c in cols} for r in final]
    parts.append(block("최종 후보 (experiment/final_candidates.csv)", rows))
    if gfinal:
        gcols = ["rank", "source", "smiles", "pIC50_pred", "pred_logS", "MW", "cLogP"]
        parts.append(block("생성 분자 최종 후보 (experiment/final_candidates_generated.csv)",
                           [{c: r.get(c, "") for c in gcols} for r in gfinal]))
    return parts   # 절별로 골라 쓰도록 블록 목록 그대로 돌려준다


# ---------------------------------------------------------------- Solar 호출
SECTIONS = [
    ("0. 핵심 요약", 400, [], []),
    ("1. 질병과 타겟 선정", 800, [], ["target_evidence"]),
    ("2. 모델 구성과 선정 이유", 550, [], ["model_spec"]),
    ("3. 후보 축소 결과", 600, ["fig1_funnel.png"], []),
    ("4. 모델 성능과 판정 근거", 900,
     ["fig2_gnn.png", "fig3_solubility.png", "fig4_admet.png",
      "fig10_confidence.png"], []),
    ("5. 결합 강도 — GNINA 도킹", 800, ["fig11_prefilter.png","fig7_docking.png"], []),   # 상위 12개는 그림 7(a)에 있어 표로 또 싣지 않는다
    ("6. 탐색 공간 확장 (REINVENT)", 1000,
     # 경로별 통과 수는 그림 8에 있다. 같은 수를 표로 또 싣지 않는다.
     ["fig5_expansion.png", "fig6_chemspace.png", "fig12_sources.png"], []),
    ("7. 최종 후보 구조", 800,
     ["fig8_final_structures.png", "fig9_shape.png"], ["final_candidates", "final_structures"]),
    ("8. 한계와 재현 방법", 500, [], []),
]

# 보고서에 찍히는 그림 번호는 조판기가 놓는 순서대로 1부터 붙는다(typeset.py). 모델이 본문에서
# 그림을 가리킬 때 같은 번호를 쓰도록 여기서 미리 계산해 알려 주고, 어긋나면 점검에서 잡는다.
FIG_LABEL = {
    "fig1_funnel.png": "후보 축소 퍼널", "fig2_gnn.png": "활성 모델 성능",
    "fig3_solubility.png": "용해도 모델", "fig4_admet.png": "ADMET 관문",
    "fig10_confidence.png": "신뢰도 관문", "fig11_prefilter.png": "도킹 전 화학 관문",
    "fig7_docking.png": "도킹 결과", "fig5_expansion.png": "생성 분자와 ChEMBL 표본 비교",
    "fig6_chemspace.png": "화학 공간 지도", "fig12_sources.png": "세 출처 비교",
    "fig8_final_structures.png": "최종 후보 10개의 2D 구조", "fig9_shape.png": "3D 겹침",
}
FIG_NO, SECTION_FIGS = {}, {}
_n = 0
for _h, _b, _figs, _t in SECTIONS:
    SECTION_FIGS[_h[:2]] = []
    for _f in _figs:
        _n += 1
        FIG_NO[_f] = _n
        SECTION_FIGS[_h[:2]].append(_n)


# 표 번호도 조판 순서대로 1부터 붙는다. 절별 번호를 미리 계산해 본문의 '표 N' 참조를 점검한다.
SECTION_TABS = {}
_t = 0
for _h, _b, _figs, _tabs in SECTIONS:
    SECTION_TABS[_h[:2]] = []
    for _k in _tabs:
        _t += 1
        SECTION_TABS[_h[:2]].append(_t)


def call_solar(key, system, user, retries=4):
    payload = {
        "model": MODEL,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "frequency_penalty": FREQUENCY_PENALTY,
    }
    if REASONING:
        payload["reasoning_effort"] = REASONING
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        API_URL, data=body,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
    last = None
    for i in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=HTTP_TIMEOUT) as r:
                d = json.loads(r.read().decode("utf-8"))
            ch = d["choices"][0]
            u = d.get("usage", {}) or {}
            LAST_USAGE.update({
                "finish_reason": ch.get("finish_reason"),
                "completion_tokens": u.get("completion_tokens"),
                "reasoning_tokens": (u.get("completion_tokens_details") or {}).get("reasoning_tokens"),
                "prompt_tokens": u.get("prompt_tokens")})
            content = (ch.get("message") or {}).get("content")
            if not content:                      # 추론이 토큰을 다 써서 본문이 빈 경우
                raise RuntimeError(f"본문이 비었다 (finish_reason={ch.get('finish_reason')}, "
                                   f"max_tokens={MAX_TOKENS}). SOLAR_MAX_TOKENS 를 늘린다")
            return content.strip(), d.get("model", MODEL)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:300]}"
        except Exception as e:  # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
        time.sleep(3 * (i + 1))
    sys.exit(f"Solar 호출 실패: {last}")


# 문단 첫머리의 '무엇을 쓰겠다' 예고 문장. 프롬프트로 여러 번 막아도 모델이 되살리므로
# 생성 뒤에 규칙으로 지운다. 내용이 아니라 군더더기라서 지워도 사실이 사라지지 않는다.
ANNOUNCE = re.compile(
    r"^[^.!?\n]{0,45}?(?:함께 )?"
    r"(?:적는다|정리한다|살펴본다|제시한다|나열한다|비교한다|확인한다|다룬다)\.\s*")


# 지침이 금지했는데도 모델이 되살리는 문장: 학습 하이퍼파라미터·모델 파일명, 지침을 본문에 옮긴 메타 문장.
# 프롬프트로 여러 번 막아도 남아서 생성 뒤에 문장 단위로 지운다. 결과 수치가 아니라 설정 나열이다.
DROP_SENTENCE = re.compile(
    r"본문에 (?:쓰지|적지) 않는다|한 번만 (?:한다|적는다|쓴다)|재현 런|둘을 섞어 쓰지|에폭|배치 크기|\.model|sigma\s*\d|dap 학습|스텝당|"
    r"본문에는 (?:반복|다시|되풀이)|본문에서 (?:반복|되풀이)|숨기지 않는다|"
    r"^이 절은|^이 절에서는|목록에 없는 작용기는 확인하지 않았다")
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")


def drop_noise_sentences(para):
    sents = _SENT_SPLIT.split(para)
    kept = [s for s in sents if not DROP_SENTENCE.search(s)]
    return " ".join(kept) if kept else None    # 문단 전체가 군더더기면 문단째 지운다


def clean(text):
    """모델이 붙인 제목 줄, 예고 문장, 앞뒤 공백을 떼어낸다."""
    text = text.strip()
    if text.startswith("#"):
        text = "\n".join(l for l in text.splitlines()
                         if not l.strip().startswith("#")).strip()
    text = text.replace("`", "")
    paras = []
    for para in text.split("\n"):
        para = re.sub(r"^\s*\d+\.\s+", "- ", para)      # '0. ~' 식 번호 목록은 불릿으로
        para = drop_noise_sentences(para)
        if para is None:
            continue
        stripped = ANNOUNCE.sub("", para.lstrip())
        # 문단이 통째로 예고 문장이었다면 지우지 않는다 (내용이 사라진다).
        paras.append(stripped if stripped.strip() else para)
    return "\n".join(paras).strip()


# 생성 뒤 자동 점검. 모델이 숫자 자릿수를 흘리거나(241,3747), 지침이 금지한 값(합의 전 ADMET 통과 수 7,091)을
# 되살리거나, 상관·유사도 해석을 거꾸로 쓰는 일이 실제로 있었다. 점검에 걸리면 그 문제만 고쳐 다시 쓰게 한다.
BAD_GROUPING = re.compile(r"\d,\d{1,2}(?!\d)|\d,\d{4,}")
BANNED = [
    (re.compile(r"1\.38"), "−1.38 은 최종 후보 10개의 값이 아니다(생성 경로 5개 후보의 값). 최종 후보 10개의 최고 예측 logS 는 −3.07 이다"),
    (re.compile(r"생성 분자 5개"), "최종 후보 10개와 별개인 생성 경로 5개 이야기는 쓰지 않는다"),
    (re.compile(r"7,091"), "'7,091' 은 합의 관문 이전 값이라 쓰지 않는다. ADMET 통과 수는 출처별 수와 합 23,194 만 쓴다"),
    (re.compile(r"33시간|39분"), "옛 소요 시간이다. 17~24초와 23,194개 기준 110~155시간, ADMET-AI 약 37분만 쓴다"),
    (re.compile(r"0\.851\s*[은는]?\s*꽤\s*낮"), "테스트셋 상관 0.851 은 높은 값이다. 낮다고 쓰지 않는다"),
    (re.compile(r"Tanimoto[^.\n]{0,15}낮"), "후보 간 평균 Tanimoto 0.383 은 낮은 값이 아니다. 낮다고 쓰지 않는다"),
]


NUM = re.compile(r"[-−]?\d[\d,]*\.?\d*")
# 절마다 반드시 들어가야 하는 값. 모델이 출처별 최저 affinity 를 기준선(-9.12)으로 뭉갠 적이 있다.
REQUIRED = {"5.": ["7.94", "8.71", "9.66"], "7.": ["0.383", "0.679"]}


def _fact_numbers(facts):
    out = set()
    for t in NUM.findall(facts):
        t = t.replace("−", "-").replace(",", "").rstrip(".")
        try:
            out.add(float(t))
        except ValueError:
            pass
    return out


def ungrounded(text, facts):
    """본문의 소수 수치 가운데 사실 묶음에 (반올림 범위 안에서도) 없는 것."""
    nums = _fact_numbers(facts)
    bad = []
    for t in NUM.findall(text):
        t = t.replace("−", "-").replace(",", "").rstrip(".")
        if "." not in t:
            continue
        try:
            v = float(t)
        except ValueError:
            continue
        dec = len(t.split(".")[1])
        tol = 0.5 * 10 ** (-dec) + 1e-9
        if not any(abs(abs(v) - abs(n)) <= tol for n in nums):
            bad.append(t)
    return sorted(set(bad))


def find_problems(text, facts="", heading=""):
    probs = []
    raw = text
    text = CITE_RE.sub("", text)          # [8,9] 같은 인용 표기는 숫자 점검에서 뺀다
    allowed = {REF_NO[k] for k in SECTION_REFS.get(heading[:2], []) if k in REF_NO}
    used = [int(n) for g in CITE_RE.findall(raw) for n in re.split(r"[,\s]+", g) if n]
    for n in sorted({u for u in used if allowed and u not in allowed}):
        probs.append(f"[{n}] 은 이 절에서 인용할 수 있는 문헌이 아니다. 이 절에서 쓸 수 있는 번호: "
                     + ", ".join(f"[{a}]" for a in sorted(allowed)) + " (그 외 번호는 지운다)")
    need = MIN_CITES.get(heading[:2], 0)
    if REFS and need and len(set(used)) < need:
        probs.append(f"참고문헌 인용이 {len(set(used))}개뿐이다. 모델·데이터·방법의 설명을 번호표의 [번호] 인용으로 "
                     f"대신해 {need}개 이상 인용하고 그만큼 설명을 줄인다. 이 절에서 쓸 수 있는 번호: "
                     + ", ".join(f"[{a}]" for a in sorted(allowed)))
    if facts:
        for t in ungrounded(text, facts):
            probs.append(f"수치 '{t}' 는 사실 묶음에 없다. 사실 묶음에 있는 값만 쓴다")
    if heading.startswith("0.") and any(l.strip() and not l.lstrip().startswith("- ")
                                       for l in text.split("\n")):
        probs.append("핵심 요약은 줄글이 아니라 모든 줄이 '- ' 로 시작하는 불릿(5개 이하)으로만 쓴다")
    own = SECTION_FIGS.get(heading[:2])
    if heading and own is not None:
        for n in sorted({int(x) for x in re.findall(r"그림 (\d+)", text)} - set(own)):
            probs.append(f"'그림 {n}' 은 이 절의 그림이 아니다. 이 절의 그림 번호"
                         f"({', '.join(map(str, own)) or '없음'})만 쓴다")
    owntab = SECTION_TABS.get(heading[:2])
    if heading and owntab is not None:
        for n in sorted({int(x) for x in re.findall(r"표 (\d+)", text)} - set(owntab)):
            probs.append(f"'표 {n}' 은 이 절의 표가 아니다. 이 절의 표 번호"
                         f"({', '.join(map(str, owntab)) or '없음'})만 쓴다. 이 절에 표가 없으면 '표 N' 을 쓰지 않는다")
    if re.search(r"[\w-]+\.(json|csv|py|md)", text):
        probs.append("본문에 파일 이름(.json·.csv 등)을 쓰지 않는다. 출처 설명 문장도 쓰지 않는다")
    for g in CITE_RE.findall(raw):
        if len(re.split(r"[,\s]+", g.strip())) > 3:
            probs.append(f"인용 [{g}] 에 번호가 4개 이상이다. 한 곳에 3개까지만 쓰고 나머지는 해당 모델을 처음 말하는 문장으로 옮긴다")
            break
    if heading.startswith("7.") and len(re.findall(r"가진다", text)) >= 3:
        probs.append("후보별 부분구조를 문장으로 나열하지 않는다. 표 4 에 있으므로 '표 4 에 있다' 고만 쓰고 공통점·집계만 쓴다")
    if heading.startswith("2.") and "CPU" not in text:
        probs.append("계산자원 제약이 없다. GPU 없는 CPU 전용 환경이라 처리량을 재고 싼 모델을 앞에 두었다고 "
                     "한 문장으로 쓴다 (사실 묶음의 측정_환경 값)")
    if heading.startswith("7."):
        sf = jread(EXP / "structure_features.json") or {}
        cands = sf.get("ChEMBL_최종후보", []) if isinstance(sf, dict) else []
        sets = [set(c.get("확인된_부분구조", [])) for c in cands if isinstance(c, dict)]
        if sets:
            allnames = set.union(*sets)
            common = set.intersection(*sets)
            for sent in re.split(r"(?<=[.다])\s+", text):
                if "공통" in sent and "상위" not in sent:
                    bad = sorted(n for n in allnames if n in sent and n not in common)
                    if bad:
                        probs.append(f"'{', '.join(bad)}' 는 최종 후보 {len(sets)}개 모두의 공통 부분구조가 아니다. "
                                     f"모두의 공통은 {', '.join(sorted(common)) or '없음'} 뿐이다 (부분구조 집계 사실을 그대로 쓴다)")
    for key, vals in REQUIRED.items():
        if heading.startswith(key):
            for v in vals:
                if v not in text.replace("−", "-"):
                    probs.append(f"'{v}' 가 본문에 없다. 사실 묶음의 출처별 값을 그대로 적는다 "
                                 f"(출처마다 값이 다르다. 기준선 값으로 대신하지 않는다)")
    for m in sorted(set(BAD_GROUPING.findall(text))):
        probs.append(f"숫자 '{m}' 의 자릿수가 깨졌다. 사실 묶음의 값을 그대로 옮겨 쓴다")
    for pat, msg in BANNED:
        if pat.search(text):
            probs.append(msg)
    return probs


def generate():
    key_numbers = verify()
    fact_blocks = build_facts()
    skill = SKILL.read_text(encoding="utf-8")
    dmap = SKILL.parent / "DATA_MAP.md"
    if dmap.exists():
        skill += "\n\n=== 자료 지도 (skill/screening-report/DATA_MAP.md) ===\n" + \
                 dmap.read_text(encoding="utf-8")
    api = api_key()

    system_head = (
        "너는 가상 스크리닝 결과 보고서를 쓰는 작성자다. "
        "아래 작성 지침(SKILL.md)을 그대로 따른다. "
        "사실 묶음에 없는 수치·출처·모델 이름은 절대 쓰지 않는다. "
        "한국어로 쓰고, 마크다운 제목(#)이나 표를 출력하지 않는다. "
        "본문 문단만 출력한다. 불릿은 '- ' 로 시작하는 줄로만 쓴다.\n\n"
        f"=== 작성 지침 (skill/screening-report/SKILL.md) ===\n{skill}\n\n"
    )

    sections, log = [], []
    model_name = MODEL
    for heading, budget, figures, tables in SECTIONS:
        system = system_head + f"=== 사실 묶음 ===\n{facts_for(heading, fact_blocks)}" + ref_table(heading)
        print(f"  [Solar] {heading} (상한 {budget}자) "
              f"· 사실 {len(facts_for(heading, fact_blocks)):,}자")
        user = (
            f"'{heading}' 절의 본문만 쓴다.\n"
            f"- 글자 수 {budget}자 이하. 넘기지 않는다.\n"
            f"- 이 절에는 {', '.join(f'그림 {FIG_NO[f]}({FIG_LABEL[f]})' for f in figures) or '그림 없음'}, "
            f"표 {tables or '없음'} 가 함께 배치된다. "
            "본문에서 그림을 가리킬 때는 위에 적힌 번호만 쓰고, 다른 절의 그림 번호는 쓰지 않는다. "
            "그림·표가 이미 보여 주는 수를 본문에 반복하지 않는다.\n"
            "- 모델·데이터·방법을 처음 언급할 때 '참고문헌 번호표' 의 [번호] 로 인용하고, 그 방법의 원리·정의 설명은 "
            "인용으로 대신해 쓰지 않는다(본문을 줄이기 위해서다).\n"
            "- 제목 줄을 다시 쓰지 않는다. 본문만 출력한다."
        )
        text, model_name = call_solar(api, system, user)
        text = clean(text)

        # 분량을 넘기면 사람이 본문을 자르지 않고 모델에게 다시 줄이게 한다.
        # 채점 기준이 '짧은 보고서'에 가산점을 주므로 상한은 지켜야 한다.
        # 줄일 때는 '글을 쓰라'는 원래 지시를 보내지 않는다. 같이 보내면 모델이 줄이는 대신
        # 처음부터 다시 써서 길이가 그대로이거나 오히려 늘어난다.
        # '지워라' 라고만 하면 모델이 조금씩만 줄인다. '다시 써라' 로 바꾸면
        # 문장을 합치고 구조를 바꿀 수 있어 훨씬 많이 압축된다.
        editor = (
            "너는 한국어 기술문서 편집자다. 주어진 글을 지정된 글자 수 이내로 **다시 쓴다**.\n"
            "- 지우기만 하지 말고 문장을 합치고 구조를 바꿔도 된다.\n"
            "- 사실·숫자·단위·고유명사는 하나도 빠뜨리지 않는다. 해석과 설명을 압축한다.\n"
            "- 같은 말을 되풀이한 문장, 앞 문장에서 이미 말한 배경, '~라고 할 수 있다' 같은\n"
            "  늘어지는 표현을 먼저 없앤다.\n"
            "- 글자 수를 세어 지정된 수를 넘지 않는지 확인하고 출력한다.\n"
            "- 다시 쓴 본문만 출력한다. 머리말·설명·따옴표를 붙이지 않는다."
        )
        tries = 0
        shrink_more = 5
        while len(text) > budget and tries < shrink_more:
            tries += 1
            over = len(text) - budget
            shrink = (f"아래 글은 {len(text)}자다. {budget}자 이내로 다시 써라 "
                      f"(지금보다 최소 {over}자 짧아야 한다). 사실과 숫자는 모두 "
                      f"남기고 설명을 압축한다.\n\n{text}")
            cand, model_name = call_solar(api, editor, shrink)
            cand = clean(cand)
            print(f"          줄이기 {tries}회 → {len(cand)}자")
            if len(cand) < len(text):      # 더 길어진 결과(본문 통째 반복 등)는 버린다
                text = cand

        # 자동 점검: 숫자 자릿수 깨짐·금지 값·해석 오류. 걸린 문제만 고치게 한다(최대 2회).
        fixes = 0
        while fixes < 3:
            probs = find_problems(text, facts_for(heading, fact_blocks) + skill, heading)
            if not probs:
                break
            fixes += 1
            fix_user = (f"아래 글에서 다음 문제만 고쳐 다시 쓴다. 나머지 내용과 분량({budget}자 이내)은 유지한다. "
                        "고친 본문만 출력한다.\n문제:\n" + "\n".join(f"- {p}" for p in probs) +
                        f"\n\n{text}")
            cand, model_name = call_solar(api, system, fix_user)
            cand = clean(cand)
            print(f"          점검 {fixes}회 수정 ({len(probs)}건) → {len(cand)}자")
            if len(cand) <= max(budget * 1.5, len(text) * 1.2):   # 폭주한 결과는 버린다
                text = cand
        left = find_problems(text, facts_for(heading, fact_blocks) + skill, heading)
        if left:
            print("          ! 남은 문제: " + " / ".join(left))

        if len(text) > budget:                       # 점검 수정으로 다시 늘었으면 한 번 더 줄이고 재점검
            for _ in range(3):
                if len(text) <= budget:
                    break
                tries += 1
                cand, model_name = call_solar(api, editor, (
                    f"아래 글은 {len(text)}자다. {budget}자 이내로 다시 써라 "
                    f"(지금보다 최소 {len(text)-budget}자 짧아야 한다). 사실과 숫자는 모두 남기고 "
                    f"설명을 압축한다.\n\n{text}"))
                cand = clean(cand)
                print(f"          재줄이기 → {len(cand)}자")
                if len(cand) < len(text):
                    text = cand
            left = find_problems(text, facts_for(heading, fact_blocks) + skill, heading)
            if left:
                print("          ! 남은 문제: " + " / ".join(left))

        sections.append({"heading": heading, "body": text,
                         "figures": figures, "tables": tables})
        log.append({"heading": heading, "chars": len(text), "budget": budget,
                    "over_budget": len(text) > budget, "줄이기_시도": tries,
                    "자동점검_수정": fixes, "자동점검_남은_문제": left})
        print(f"          {len(text)}자" + ("  ← 상한 초과" if len(text) > budget else ""))

    doc = {
        "title": "ALK 비소세포폐암 가상 스크리닝 — 딥러닝 모델 기반 후보 도출",
        "subtitle": f"본문 작성 모델: {model_name} · 생성일 {date.today().isoformat()} · "
                    f"계산·조판: 저장소 code/ 및 report/typeset.py",
        "sections": sections,
    }
    (OUT / "sections.json").write_text(
        json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    total = sum(l["chars"] for l in log)
    (OUT / "generation_log.json").write_text(json.dumps({
        "작성_모델_요청": MODEL, "작성_모델_응답": model_name,
        "reasoning_effort": REASONING or "(생략=꺼짐)", "max_tokens": MAX_TOKENS,
        "생성일": date.today().isoformat(),
        "temperature": TEMPERATURE, "frequency_penalty": FREQUENCY_PENALTY,
        "절별_글자수": log, "본문_총_글자수": total,
        "지침_파일": "skill/screening-report/SKILL.md",
        "검산_통과": True,
        "최종_후보_상위3": key_numbers["최종_후보_상위3"],
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  본문 총 {total:,}자 · 모델 응답명 {model_name}")
    return doc


# ---------------------------------------------------------------- 표 공급
def dock_rule():
    """표 2 의 GNINA 판정 칸. key_numbers 의 긴 설명 대신 문턱 값만 짧게 쓴다."""
    s = (jread(EXP / "key_numbers.json") or {}).get("도킹_관문", "")
    dm = jread(EXP / "docking_meta.json") or {}
    m = re.search(r"affinity ≤ (-?[\d.]+) kcal/mol", s)
    ref = (dm.get("재도킹_검증") or {}).get("crizotinib_affinity")
    if not m or ref is None:
        return "—"
    cut = float(m.group(1))
    return f"affinity ≤ {cut:.2f} (crizotinib {ref:.2f} 보다 {cut - ref:.1f} 이내)"


def table_data(kind):
    """표 내용은 모델이 아니라 이 함수가 실제 파일에서 읽는다."""
    if kind == "target_evidence":
        ev = jread(EXP / "target_evidence.json")
        rows = [
            {"항목": "질병", "내용": ev["질병"]["이름"], "근거": ev["질병"]["Open_Targets_URL"]},
            {"항목": "하위유형", "내용": f"{ev['질병']['하위유형']} {cite('kwak2010')}",
             "근거": ev["연관_근거"]["Open_Targets_연관_URL"]},
            {"항목": "타겟 단백질", "내용": f"{ev['타겟']['기호']} ({ev['타겟']['이름']})",
             "근거": ev["타겟"]["UniProt_URL"]},
            {"항목": "연관 점수", "내용": f"{ev['연관_근거']['Open_Targets_종합점수']:.3f} "
                                  f"(clinical {ev['연관_근거']['근거유형별_점수'].get('clinical','-')})",
             "근거": f"Open Targets Platform {cite('opentargets')}"},
            {"항목": "조절 방향", "내용": ev["타겟"]["조절_방향"], "근거": f"{ev['타겟']['ChEMBL_URL']} {cite('chembl')}"},
            {"항목": "구조", "내용": f"PDB {ev['구조']['PDB_ID']} · {ev['구조']['실험법']} "
                               f"{ev['구조']['분해능_A']}Å · {ev['구조']['wild_type_여부']}",
             "근거": f"{ev['구조']['PDB_URL']} {cite('crizotinib_sbdd')}"},
            {"항목": "공결정 리간드", "내용": f"{ev['구조']['공결정_리간드_ID']} "
                                    f"({ev['구조']['공결정_리간드_이름'][:40]}…)",
             "근거": ev["구조"]["PDB_URL"]},
        ]
        return rows, [("항목", "항목"), ("내용", "내용"), ("근거", "근거 URL / 출처")], \
            "질병·타겟·구조 선정 근거. URL 은 직접 열어 확인할 수 있다."

    if kind == "model_spec":
        tp = jread(EXP / "throughput.json") or {}
        rate = tp.get("처리량_mol_per_sec", {})

        def speed(key):
            """측정한 처리량을 표에 넣는다. 본문에서 숫자를 되풀이하지 않기 위해서다."""
            if key == "도킹":
                g = tp.get("GNINA 도킹", {})
                return f"{g.get('분자당_초', '?')}초/분자" if g else "—"
            for k, v in rate.items():
                if key in k:
                    return f"{v:,.0f} mol/s"
            return "—"

        sol = jread(EXP / "solubility_metrics.json")
        gnn = jread(EXP / "alk_gnn_metrics.json")
        act = jread(EXP / "alk_pred_meta.json")
        sm = jread(EXP / "second_model_metrics.json")
        adm = jread(EXP / "admet_meta.json")
        gen = jread(EXP / "reinvent_generation_meta.json")
        shp = jread(EXP / "shape_meta.json")
        g = gnn["분할별_성능"]["scaffold_balanced"]["D-MPNN_앙상블_3seed"]
        rows = [
            {"모델": "RDKit 규칙 (Ro5·Bemis-Murcko)", "종류": "수백만 개를 초 단위로 거르는 가장 싼 1차 관문", "입력": "SMILES",
             "출력": "위반 수·골격", "판정": "위반 ≤ 1, 골격당 ≤ 3", "성능": "—",
             "처리량": speed("RDKit")},
            {"모델": "MLP 회귀 (scikit-learn)", "종류": "기술자 8개로 충분하고 수백만 개를 분 단위로 처리", "입력": "기술자 8개",
             "출력": "예측 logS", "판정": f"logS ≥ {sol['판정_기준'].split('>= ')[-1]}",
             "성능": f"MAE {sol['평가']['MAE_log단위']:.3f} · R² {sol['평가']['R2']:.3f}",
             "처리량": "행렬 연산 (250만 개 2분)"},
            {"모델": "D-MPNN 앙상블 (Chemprop)", "종류": "구조 그래프에서 활성을 직접 학습. 표현을 배우는 모델", "입력": "분자 그래프",
             "출력": "예측 pIC50", "판정": f"pIC50 ≥ {act['임계값']}",
             "성능": f"RMSE {g['RMSE']:.3f} · R² {g['R2']:.3f} (골격 분할)",
             "처리량": speed("D-MPNN")},
            {"모델": "ECFP4 + 부스팅 (scikit-learn)", "종류": "고정 지문 모델. 표현이 달라 D-MPNN 과 합의에 쓰고 강화학습 점수 함수에도 씀",
             "입력": "지문 2048비트", "출력": "예측 pIC50", "판정": f"pIC50 ≥ {act['임계값']}",
             "성능": f"RMSE {sm['성능']['ECFP4+부스팅']['RMSE']:.3f} · R² {sm['성능']['ECFP4+부스팅']['R2']:.3f} (골격 분할)",
             "처리량": "트리 추론 (빠름)"},
            {"모델": "ADMET-AI (다중작업)", "종류": "독성·흡수 41종을 추가 학습 없이 한 번에 예측", "입력": "SMILES",
             "출력": "41개 엔드포인트", "판정": f"관문 {len(adm['관문_기준'])}개 전부 통과",
             "성능": "사전학습 가중치 (추가 학습 없음)", "처리량": speed("ADMET")},
            ({"모델": "GNINA (Docker)", "종류": "수용체 구조로 결합 자세와 세기를 직접 채점",
              "입력": "수용체 구조 + 리간드 3D", "출력": "affinity·CNNscore",
              "판정": dock_rule(),
              "성능": f"재도킹 RMSD {jread(EXP/'docking_meta.json')['재도킹_검증']['최저_RMSD_A']} Å",
              "처리량": speed("도킹")}
             if (EXP / "docking_meta.json").exists() else None),
            {"모델": "Open3DAlign (RDKit)", "종류": "도킹보다 싼 리간드 기반 3D 비교로 도킹 대상을 좁힘", "입력": "3D 좌표",
             "출력": "부피 겹침", "판정": "순위 보조", "성능": "도킹과 별개의 리간드 기반 지표",
             "처리량": speed("Open3DAlign")}
            if shp else None,
            {"모델": "REINVENT4 생성 RNN", "종류": "ChEMBL 밖 구조를 만들어 탐색 범위를 넓힘", "입력": "없음 / 전이학습 SMILES",
             "출력": "새 SMILES", "판정": "동일 관문 재적용",
             "성능": f"신규율 {gen['생성_결과']['focused']['신규율_%']:.1f}% (전이학습)",
             "처리량": "생성 전용"}
            if gen else None,
        ]
        rows = [r for r in rows if r]
        MODEL_CITES = [("RDKit", ("rdkit", "lipinski", "bemis")), ("MLP", ("esol", "sklearn")),
                       ("D-MPNN", ("dmpnn", "chemprop")), ("ECFP4", ("ecfp", "sklearn")),
                       ("ADMET-AI", ("admetai",)), ("GNINA", ("gnina",)),
                       ("Open3DAlign", ("open3dalign",)), ("REINVENT4", ("reinvent4",))]
        for r in rows:
            for key, refs in MODEL_CITES:
                if key in r["모델"]:
                    r["모델"] = f"{r['모델']} {cite(*refs)}"
                    break
        # 열이 너무 많으면 표가 읽히지 않는다. 입력과 출력을 한 칸에 합치고
        # 그 자리에 실측 처리량을 넣는다. 처리량이 모델 배치 순서의 근거이기 때문이다.
        for r in rows:
            r["입출력"] = f"{r['입력']} → {r['출력']}"
        return rows, [("모델", "모델"), ("종류", "선정 이유"), ("입출력", "입력 → 출력"),
                      ("판정", "판정 기준"), ("성능", "성능"), ("처리량", "실측 처리량")], \
            ("사용한 모델과 각각의 판정 기준. 실측 처리량이 배치 순서의 근거다 — "
             "싼 계산을 앞에 두고 비싼 계산을 뒤에 두어야 전체가 감당된다.")

    if kind == "stage_counts":
        key = jread(EXP / "key_numbers.json")
        rows = [{"단계": k, "남은 후보 수": f"{v:,}"} for k, v in key["단계별_후보_수"].items()]
        return rows, [("단계", "단계"), ("남은 후보 수", "남은 후보 수")], \
            "단계별로 남은 후보 수. 원자료는 experiment/counts.csv 와 각 단계의 meta JSON 이다."

    if kind == "final_candidates":
        rows = cread(EXP / "final_candidates.csv")
        out = []
        for r in rows:
            out.append({
                "rank": r["rank"], "id": r["id"],
                "src": SOURCE_KO.get(r.get("source", ""), r.get("source", "")),
                "pIC50": f"{float(r['pIC50_pred']):.2f}",
                "logS": f"{float(r['pred_logS']):.2f}",
                "QED": f"{float(r['QED']):.2f}" if r.get("QED") else "",
                "hERG": f"{float(r['hERG']):.2f}" if r.get("hERG") else "",
                "DILI": f"{float(r['DILI']):.2f}" if r.get("DILI") else "",
                "shape": f"{float(r['shape_tanimoto_3d']):.2f}" if r.get("shape_tanimoto_3d") else "",
            })
        return out, [("rank", "순위"), ("id", "ID"), ("src", "출처"), ("pIC50", "예측 pIC50"),
                     ("logS", "예측 logS"), ("QED", "QED"), ("hERG", "hERG"),
                     ("DILI", "DILI"), ("shape", "3D 겹침")], \
            "최종 후보. 모든 값은 예측값이며 실험 측정값이 아니다. hERG·DILI 는 낮을수록 유리하다."

    if kind == "final_structures":
        sf = jread(EXP / "structure_features.json") or {}
        rows = []
        for r in sf.get("ChEMBL_최종후보", []):
            warn = r.get("반응성_경고") or []
            rows.append({"rank": r["순위"], "id": r["id"],
                         "sub": ", ".join(r.get("확인된_부분구조", [])) or "—",
                         "warn": ", ".join(warn) if warn else "없음",
                         "smiles": r["smiles"]})
        return rows, [("rank", "순위"), ("id", "ID"), ("sub", "확인된 부분구조"),
                      ("warn", "반응성 경고"), ("smiles", "SMILES")], \
            ("최종 후보의 구조. 부분구조는 RDKit SMARTS 매칭으로 실제 확인된 것만 적었다 "
             "(목록에 없는 작용기는 확인하지 않았다는 뜻이다).")

    if kind == "docking":
        dm = jread(EXP / "docking_meta.json")
        rows = cread(EXP / "docking" / "docking_results.csv")
        if not dm or not rows:
            return [], [], ""
        # 이전 관문에서 도킹했지만 현재 도킹 대상이 아닌 분자는 표에 넣지 않는다.
        src_of = {r["id"]: r.get("source", "") for r in cread(EXP / "docking_shortlist.csv")}
        rows = [r for r in rows if r["id"] in src_of]
        rows.sort(key=lambda r: float(r["affinity_kcal_per_mol"]))
        ref = dm["재도킹_검증"].get("crizotinib_affinity")
        out = []
        for r in rows[:12]:
            out.append({
                "id": r["id"],
                "src": SOURCE_KO.get(src_of[r["id"]], src_of[r["id"]]),
                "aff": f"{float(r['affinity_kcal_per_mol']):.2f}",
                "cnns": f"{float(r['CNNscore']):.2f}",
                "cnna": f"{float(r['CNNaffinity']):.2f}",
            })
        cap = (f"GNINA 도킹 결과 상위 12개 (affinity 낮을수록 선호). 공결정 리간드 crizotinib 재도킹 값은 "
               f"{ref} kcal/mol, 재도킹 RMSD {dm['재도킹_검증'].get('최저_RMSD_A')} Å 이다.")
        return out, [("id", "ID"), ("src", "출처"), ("aff", "affinity (kcal/mol)"),
                     ("cnns", "CNNscore"), ("cnna", "CNNaffinity")], cap

    if kind == "generated_summary":
        gs = jread(EXP / "generated_screen_meta.json")
        if not gs:
            return [], [], ""
        name = {"chembl_표본": "ChEMBL 표본", "prior": "REINVENT 사전학습",
                "focused": "REINVENT ALK 전이학습"}
        rows = []
        for k, v in gs["출처별_집계"].items():
            rows.append({
                "출처": name.get(k, k),
                "입력": f"{v.get('신규_분자', v.get('표본_분자', 0)):,}",
                "용해도 통과": f"{v.get('용해도_통과', 0):,}",
                "활성 통과": f"{v.get('pIC50_7.0_이상', 0):,}",
                "최종 통과율": f"{v.get('최종_통과율_%', 0):.2f}%",
                "최고 pIC50": f"{v.get('pIC50_최대', 0):.2f}" if v.get("pIC50_최대") else "",
            })
        return rows, [("출처", "출처"), ("입력", "입력 분자"), ("용해도 통과", "용해도 통과"),
                      ("활성 통과", "활성 통과"), ("최종 통과율", "최종 통과율"),
                      ("최고 pIC50", "최고 예측 pIC50")], \
            "같은 관문·같은 임계값을 적용한 출처별 비교."

    return [], [], ""


# ---------------------------------------------------------------- 조판
SOURCE_KO = {"REINVENT_RL": "강화학습 생성", "ChEMBL": "ChEMBL", "ZINC": "ZINC"}


def to_pdf(docx_path):
    """docx 를 PDF 로 바꾼다. Word(Windows) → LibreOffice → docx2pdf 순으로 시도한다.
    성공하면 PDF 경로를, 변환기가 하나도 없으면 None 을 돌려준다."""
    import shutil
    import subprocess
    docx_path = Path(docx_path).resolve()
    pdf = docx_path.with_suffix(".pdf")
    if pdf.exists():
        pdf.unlink()
    if sys.platform == "win32":                      # Microsoft Word: 쪽 번호·목차가 가장 정확하다
        ps = ("$w=New-Object -ComObject Word.Application;$w.Visible=$false;"
              "try{$d=$w.Documents.Open('%s');$d.Repaginate();"
              "$d.ExportAsFixedFormat('%s',17);$d.Close(0)}finally{$w.Quit()}" % (docx_path, pdf))
        try:
            subprocess.run(["powershell", "-NoProfile", "-Command", ps], check=True,
                           capture_output=True, timeout=300)
        except Exception:
            pass
        if pdf.exists():
            return pdf
    for exe in ("soffice", "libreoffice"):           # LibreOffice
        if shutil.which(exe):
            try:
                subprocess.run([exe, "--headless", "--convert-to", "pdf", "--outdir",
                                str(docx_path.parent), str(docx_path)], check=True,
                               capture_output=True, timeout=300)
            except Exception:
                pass
            if pdf.exists():
                return pdf
    try:                                             # docx2pdf (Word 필요)
        from docx2pdf import convert
        convert(str(docx_path), str(pdf))
    except Exception:
        pass
    return pdf if pdf.exists() else None


DESKTOP_PDF_NAME = "딥러닝_보고서.pdf"


def desktop_dir():
    """바탕화면 폴더를 찾는다. 특정 PC 의 경로를 적지 않고 현재 사용자 계정에서 찾는다.
    OneDrive 로 옮겨진 바탕화면과 영문 Windows 를 모두 본다. 없으면 None."""
    home = Path.home()
    cands = [Path(os.environ[k]) for k in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial")
             if os.environ.get(k)]
    cands = [c / "Desktop" for c in cands] + [home / "Desktop", home / "바탕 화면"]
    for c in cands:
        if c.is_dir():
            return c
    return None


def copy_to_desktop(pdf):
    """완성된 PDF 를 바탕화면에 '딥러닝_보고서.pdf' 로도 둔다. 저장소 안의
    report/final.pdf 는 그대로 남는다. 바탕화면이 없으면 조용히 건너뛴다."""
    import shutil
    d = desktop_dir()
    if d is None:
        return None
    dest = d / DESKTOP_PDF_NAME
    try:
        shutil.copyfile(pdf, dest)
    except OSError as e:
        print(f"  ! 바탕화면 복사 실패: {e}")
        return None
    return dest


def pdf_pages(pdf):
    try:
        import fitz
        return len(fitz.open(str(pdf)))
    except Exception:
        try:
            from pypdf import PdfReader
            return len(PdfReader(str(pdf)).pages)
        except Exception:
            import re as _re                         # 라이브러리가 없으면 PDF 안의 쪽 객체를 센다
            data = Path(pdf).read_bytes()
            n = len(_re.findall(rb"/Type\s*/Page[^s]", data))
            return n or None


def load_doc():
    """본문을 읽는다. report/sections/0.md ~ 8.md (절마다 파일 하나)가 있으면 그것을 쓰고,
    없으면 report/sections.json 을 쓴다. 파일을 절별로 나누면 한 번에 쓰는 양이 작아 도구 호출이 덜 깨진다."""
    d = OUT / "sections"
    files = sorted(d.glob("[0-8].md")) if d.is_dir() else []
    if files:
        heads = {h[0]: h for h, *_ in SECTIONS}
        secs = []
        for f in files:
            body = f.read_text(encoding="utf-8").strip()
            body = re.sub(r"^#+\s.*\n+", "", body)          # 제목 줄을 쓴 경우 지운다
            secs.append({"heading": heads[f.stem], "body": body})
        return {"title": "ALK 비소세포폐암 가상 스크리닝 — 딥러닝 모델 기반 후보 도출",
                "subtitle": f"본문 작성 모델: {MODEL} · 생성일 {date.today().isoformat()} · "
                            f"계산·조판: 저장소 code/ 및 report/typeset.py",
                "sections": secs}
    return jread(OUT / "sections.json")


def typeset():
    sys.path.insert(0, str(OUT))
    from typeset import Builder  # noqa: PLC0415

    doc = load_doc()
    if doc is None:
        sys.exit("본문이 없다. report/sections/0.md ~ 8.md 를 쓴다 (python report/build_report.py --brief 로 작업 지시서를 본다).")
    # 구조는 코드가 정한다: 절 9개, 절별 그림·표는 SECTIONS 를 따른다. 작성자(모델)가 쓴 것은 본문뿐이다.
    # 작성자가 그림·표를 빼거나 다른 걸 넣거나 절을 바꿔 써도 여기서 바로잡는다.
    by_no = {}
    for s in doc.get("sections", []):
        m = re.match(r"\s*(\d+)\s*[.)]", s.get("heading", ""))
        if m:
            by_no[m.group(1)] = s
    fixed, miss = [], []
    for heading, budget, figures, tables in SECTIONS:
        s = by_no.get(heading[0])
        body = (s or {}).get("body", "").strip()
        if len(body) < 80:
            miss.append(heading)
        fixed.append({"heading": heading, "body": body, "figures": figures, "tables": tables})
    if miss:
        sys.exit("본문이 비었거나 너무 짧은 절: " + ", ".join(miss) +
                 "\n(sections.json 의 각 절 body 를 채운다. 그림·표는 조판기가 자동으로 넣는다)")
    doc = {**doc, "sections": fixed}
    figs = jread(FIG / "figure_index.json") or {"그림": []}
    capmap = {Path(f["파일"]).name: f for f in figs["그림"]}

    # 인용 번호: 문서에 나오는 순서(본문 → 그 절의 표)대로 1부터 다시 매기고, 인용된 문헌만 싣는다.
    tabs = {}
    order = []

    def scan(txt):
        for g in CITE_RE.findall(str(txt or "")):
            for n in re.split(r"[,\s]+", g):
                if n and 1 <= int(n) <= len(REFS) and int(n) not in order:
                    order.append(int(n))

    for s in doc["sections"]:
        scan(s.get("body"))
        for t in s.get("tables", []):
            tabs[t] = table_data(t)
            for r in tabs[t][0]:
                for v in r.values():
                    scan(v)
    newno = {old: i + 1 for i, old in enumerate(order)}

    def ren(txt):
        def sub(m):
            nums = sorted({newno[int(n)] for n in re.split(r"[,\s]+", m.group(1))
                           if n and int(n) in newno})
            return "[" + ",".join(map(str, nums)) + "]" if nums else ""
        return CITE_RE.sub(sub, str(txt))

    b = Builder()
    b.title(doc["title"], doc.get("subtitle", ""))
    for s in doc["sections"]:
        b.heading(s["heading"])
        if s.get("body"):
            b.body(ren(s["body"]))
        for t in s.get("tables", []):
            rows, cols, cap = tabs[t]
            if rows:
                rows = [{k: ren(v) for k, v in r.items()} for r in rows]
                if t == "final_structures":
                    b.table(rows, cols, cap, widths=[0.5, 1.2, 1.7, 0.65, 2.25], small=("smiles",))
                elif t == "final_candidates":
                    b.table(rows, cols, cap, widths=[0.5, 1.15, 1.0, 0.65, 0.65, 0.5, 0.5, 0.5, 0.55])
                else:
                    b.table(rows, cols, cap)
        # 그림은 한 장씩 쌓지 않고 조판기에 맡긴다. 넓은 그림은 한 줄을 다 쓰고,
        # 나머지는 2장씩 나란히 놓여 쪽수가 준다.
        items = []
        for fname in s.get("figures", []):
            name = Path(fname).name
            meta = capmap.get(name, {})
            items.append((name, meta.get("설명", meta.get("제목", name))))
        if items:
            b.figures(items)
    if order:
        b.references([(newno[o], REFS[o - 1]["citation"], REFS[o - 1]["url"]) for o in order])
    path = b.save(OUT / "final.docx")
    print(f"  -> {path}  (그림 {b.fig_n}개 · 표 {b.tab_n}개 · 참고문헌 {len(order)}건)")
    return path


def brief():
    """작업 지시서: 절마다 글자 수 상한, 함께 놓일 그림·표 번호, 인용 번호표, 사실 묶음을 출력한다.
    OpenCode 에서 작성자(모델)가 이 출력만 읽고 sections.json 의 body 를 쓰면 된다."""
    verify()
    fb = build_facts()
    for heading, budget, figures, tables in SECTIONS:
        print("=" * 70)
        print(f"## {heading}   (본문 {budget}자 이하)")
        figs = ", ".join(f"그림 {FIG_NO[f]}({FIG_LABEL[f]})" for f in figures) or "없음"
        print(f"- 이 절에 조판기가 자동으로 넣는 그림: {figs}")
        print(f"- 자동으로 넣는 표: {tables or '없음'}  (그림·표를 직접 그리거나 본문에 표를 쓰지 않는다)")
        print(f"- 본문에서 그림을 가리킬 때는 위 번호만 쓴다")
        print(ref_table(heading).strip() or "- 이 절은 인용하지 않는다")
        print("\n[사실 묶음]\n" + facts_for(heading, fb))
        print()


def check():
    """써 놓은 본문(report/sections/0.md ~ 8.md)을 점검한다. 문제를 출력하고, 있으면 종료 코드 1."""
    doc = load_doc()
    if doc is None:
        sys.exit("본문이 없다. report/sections/0.md ~ 8.md 를 쓴다.")
    verify()
    fb = build_facts()
    skill = SKILL.read_text(encoding="utf-8")
    bad, total = 0, 0
    by_no = {re.match(r"\s*(\d+)", s["heading"]).group(1): s for s in doc["sections"]
             if re.match(r"\s*(\d+)", s.get("heading", ""))}
    for heading, budget, figures, tables in SECTIONS:
        body = by_no.get(heading[0], {}).get("body", "")
        n = len(re.sub(r"\s", "", body))
        total += n
        probs = find_problems(body, facts_for(heading, fb) + skill, heading)
        if n > budget * 1.1:
            probs.append(f"본문 {n}자로 상한 {budget}자를 넘는다. 설명을 줄이고 [번호] 인용으로 대신한다")
        print(f"{heading}: {n}자 / {budget}자" + ("  OK" if not probs else ""))
        for p in probs:
            print("   ! " + p)
        bad += len(probs)
    print(f"본문 합계 {total:,}자 (공백 제외), 문제 {bad}건")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brief", action="store_true", help="작성자용 작업 지시서(절별 상한·그림·인용 번호표·사실)")
    ap.add_argument("--check", action="store_true", help="써 놓은 본문 점검")
    ap.add_argument("--dry", action="store_true", help="API 없이 사실 묶음만 출력")
    ap.add_argument("--typeset-only", action="store_true",
                    help="써 놓은 본문만 조판 (report/final.pdf + 바탕화면 딥러닝_보고서.pdf)")
    a = ap.parse_args()

    if a.brief:
        brief()
        return
    if a.check:
        return check()
    if a.dry:
        verify()
        print(build_facts())
        return
    if not a.typeset_only:
        print("[보고서] Solar Pro 4 로 본문 생성")
        generate()
    print("[보고서] 조판")
    docx = typeset()
    pdf = to_pdf(docx)
    if pdf is None:
        sys.exit("PDF 변환기가 없다. Microsoft Word 또는 LibreOffice(soffice)를 설치한 뒤 "
                 "python report/build_report.py --typeset-only 를 다시 실행한다. "
                 f"(조판본 {docx} 는 남겨 두었다)")
    n = pdf_pages(pdf)
    if not os.environ.get("KEEP_DOCX"):              # 최종 산출물은 PDF 하나다
        Path(docx).unlink()
    print(f"  -> {pdf}" + (f"  ({n}쪽)" if n else ""))
    dest = copy_to_desktop(pdf)
    if dest:
        print(f"  -> {dest}  (바탕화면 사본)")
    if n and n > 20:
        print("  ! 20쪽을 넘었다. 절별 본문을 줄여 다시 조판한다")


if __name__ == "__main__":
    sys.exit(main())
