"""
11_figures.py — 보고서에 들어갈 그림을 matplotlib / RDKit 으로 만든다.

입력 : experiment/*.csv, experiment/*.json  (앞 단계 산출물)
출력 : experiment/figures/fig1..fig8*.png
        experiment/figures/figure_index.json  그림별 제목·설명·원자료 경로

보고서는 이 JSON 의 설명과 경로를 그대로 인용한다. 그림을 새로 만들면 설명도 함께 갱신된다.
"""

import json
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
import pandas as pd
from matplotlib import font_manager
from rdkit import Chem, RDLogger
from rdkit.Chem import Draw
from rdkit.Chem import rdFingerprintGenerator as rfg

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
FIG = EXP / "figures"
FIG.mkdir(exist_ok=True)

# --- 한글 폰트 ---
for name in ["Malgun Gothic", "맑은 고딕", "NanumGothic", "AppleGothic"]:
    if any(f.name == name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = name
        break
plt.rcParams["axes.unicode_minus"] = False  # 음수 부호를 ASCII 하이픈으로
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["font.size"] = 9

C = {"chembl": "#2b7a9b", "prior": "#9aa5ad", "focused": "#c75b39",
     "actives": "#3f7d4e", "accent": "#1f3b4d", "warn": "#b3472f",
     "gen": "#c75b39"}

INDEX = []


def jload(name):
    p = EXP / name
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def cload(name, **kw):
    p = EXP / name
    return pd.read_csv(p, encoding="utf-8-sig", **kw) if p.exists() else None


def save(fig, name, title, desc, sources):
    path = FIG / name
    fig.savefig(path)
    plt.close(fig)
    INDEX.append({"파일": f"experiment/figures/{name}", "제목": title,
                  "설명": desc, "원자료": sources})
    print(f"  [그림] {name}")


# ----------------------------------------------------------------------------
def fig_funnel():
    # 전체 스크리닝을 돌렸으면 그 수를 쓴다 (표본이 아니라 배포 파일 전체가 출발점이다).
    full = cload("counts_full.csv")
    counts = full if full is not None else cload("counts.csv")
    sol = (jload("solubility_full_meta.json") if full is not None
           else jload("solubility_metrics.json"))
    act = jload("alk_pred_meta.json")
    adm = jload("admet_meta.json")
    shp = jload("shape_meta.json")
    if counts is None or sol is None or act is None:
        return

    stages, vals, notes = [], [], []
    for _, r in counts.iterrows():
        stages.append(r.stage)
        vals.append(int(r.n))
    notes = (["ChEMBL 37 배포 파일 전체", "RDKit 파싱 성공", "Lipinski 위반 ≤ 1"]
             if full is not None else
             ["ChEMBL 37 배포 파일", "sha256 고정 규칙", "RDKit 파싱·중복 제거",
              "Lipinski 위반 ≤ 1", "Bemis-Murcko 골격당 ≤ 3"])
    stages.append("용해도 logS ≥ -4")
    vals.append(sol["적용_결과"]["통과"])
    notes.append("MLP 회귀")
    stages.append(f"ALK pIC50 ≥ {act['임계값']}")
    vals.append(act["통과"])
    notes.append("D-MPNN 앙상블")
    if "골격_중복_제거_후" in act:
        stages.append("신뢰도 관문 + 골격 대표")
        vals.append(act["골격_중복_제거_후"])
        notes.append("학습범위 안 · seed 일치")
    if adm:
        stages.append("ADMET 9개 관문 전부 통과")
        vals.append(adm["결과"]["전_항목_통과"])
        notes.append(f"후보 {adm['결과']['입력']:,}개 전부 계산")
    pre = jload("docking_prefilter_meta.json")
    if pre:
        stages.append("도킹 전 화학 관문")
        vals.append(pre["도킹_대상"])
        notes.append("독성 강화·QED·골격·3D 형태")
    elif shp:
        stages.append("3D 중첩 계산 완료")
        vals.append(shp["결과"]["계산_성공"])
        notes.append("crizotinib 기준")

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    y = np.arange(len(stages))[::-1]
    n_rule = len(counts)          # 규칙 단계 (파일에서 읽은 만큼)
    colors = ([C["accent"]] * n_rule
              + [C["focused"]] * (len(stages) - n_rule))
    ax.barh(y, vals, color=colors, height=0.62)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{s}" for s in stages])
    ax.set_xscale("log")
    ax.set_xlabel("후보 수 (로그 눈금)")
    for yy, v, n in zip(y, vals, notes):
        ax.text(v * 1.15, yy, f"{v:,}  ·  {n}", va="center", fontsize=8, color="#333")
    ax.set_xlim(1, max(vals) * 40)
    ax.set_title("후보 축소 흐름 — 각 단계에서 무엇이 몇 개를 걸렀는가", loc="left")
    save(fig, "fig1_funnel.png", "후보 축소 흐름(퍼널)",
         "ChEMBL 37 배포 파일 전체를 출발점으로 단계별로 남은 후보 수. 표본이 아니라 "
         "전체를 파싱해 규칙에 걸리는 분자를 실제로 제거했다. 가로축은 로그 눈금이다.",
         ["experiment/counts_full.csv", "experiment/solubility_full_meta.json",
          "experiment/alk_pred_meta.json", "experiment/admet_meta.json",
          "experiment/docking_prefilter_meta.json"])


def fig_gnn():
    m = jload("alk_gnn_metrics.json")
    p = cload("alk_gnn_test_predictions.csv")
    if m is None or p is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))

    ax = axes[0]
    ax.scatter(p.pIC50_true, p.pIC50_pred_ensemble, s=12, alpha=0.55,
               color=C["chembl"], edgecolor="none")
    lo = min(p.pIC50_true.min(), p.pIC50_pred_ensemble.min()) - 0.3
    hi = max(p.pIC50_true.max(), p.pIC50_pred_ensemble.max()) + 0.3
    ax.plot([lo, hi], [lo, hi], color=C["accent"], lw=1, ls="--")
    s = m["분할별_성능"]["scaffold_balanced"]["D-MPNN_앙상블_3seed"]
    ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
    ax.set_xlabel("실측 pIC50 (ChEMBL)")
    ax.set_ylabel("예측 pIC50 (앙상블)")
    ax.set_title(f"(a) 골격 분할 테스트셋  n={len(p)}\nRMSE {s['RMSE']} · MAE {s['MAE']} · R² {s['R2']}",
                 fontsize=9, loc="left")

    ax = axes[1]
    labels, gnn, rf = [], [], []
    for how, ko in [("scaffold_balanced", "골격 분할\n(처음 보는 계열)"), ("random", "무작위 분할")]:
        d = m["분할별_성능"][how]
        labels.append(ko)
        gnn.append(d["D-MPNN_앙상블_3seed"]["R2"])
        rf.append(d["대조군_RandomForest_기술자6"]["R2"])
    x = np.arange(len(labels)); w = 0.36
    ax.bar(x - w / 2, gnn, w, label="D-MPNN 앙상블", color=C["focused"])
    ax.bar(x + w / 2, rf, w, label="RF + 기술자 6개", color=C["prior"])
    for xi, v in zip(x - w / 2, gnn):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
    for xi, v in zip(x + w / 2, rf):
        ax.text(xi, v + 0.012, f"{v:.3f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_ylabel("테스트 R²")
    ax.set_ylim(0, max(gnn + rf) * 1.28)
    ax.legend(fontsize=8, frameon=False)
    ax.set_title("(b) 분할 방식·모델별 비교", fontsize=9, loc="left")

    fig.suptitle("ALK 활성 예측 모델(D-MPNN)의 성능", x=0.01, ha="left", fontsize=10)
    save(fig, "fig2_gnn.png", "ALK 활성 예측 모델 성능",
         "(a) 골격 분할 테스트셋의 실측-예측 산점도. (b) 분할 방식과 모델별 R² 비교. "
         "무작위 분할이 높게 나오는 것은 같은 계열이 학습·테스트에 섞이기 때문이며, "
         "후보 선별에는 보수적인 골격 분할 모델을 썼다.",
         ["experiment/alk_gnn_test_predictions.csv", "experiment/alk_gnn_metrics.json"])


def fig_solubility():
    m = jload("solubility_metrics.json")
    t = cload("solubility_test_predictions.csv")
    s = cload("solubility.csv")
    if m is None or t is None or s is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))

    ax = axes[0]
    ax.scatter(t.logS_true, t.logS_pred, s=14, alpha=0.6, color=C["chembl"], edgecolor="none")
    lo, hi = min(t.logS_true.min(), t.logS_pred.min()) - 0.5, max(t.logS_true.max(), t.logS_pred.max()) + 0.5
    ax.plot([lo, hi], [lo, hi], ls="--", lw=1, color=C["accent"])
    e = m["평가"]
    ax.set_xlabel("실측 logS (ESOL)"); ax.set_ylabel("예측 logS")
    ax.set_title(f"(a) 골격 분리 평가셋  n={e['평가']}\nMAE {e['MAE_log단위']:.3f} · R² {e['R2']}",
                 fontsize=9, loc="left")

    ax = axes[1]
    ax.hist(s.pred_logS, bins=60, color=C["chembl"], alpha=0.85)
    cut = m["판정_기준"]
    ax.axvline(-4, color=C["warn"], lw=1.4)
    ax.text(-4, ax.get_ylim()[1] * 0.92, "  임계 logS = -4", color=C["warn"], fontsize=8)
    r = m["적용_결과"]
    ax.set_xlabel("예측 logS (골격별 대표 후보)")
    ax.set_ylabel("후보 수")
    ax.set_title(f"(b) 후보 {r['입력_후보']:,}개 → 통과 {r['통과']:,}개", fontsize=9, loc="left")

    fig.suptitle("용해도 예측 모델(MLP)과 후보 분포", x=0.01, ha="left", fontsize=10)
    save(fig, "fig3_solubility.png", "용해도 예측과 후보 분포",
         "(a) ESOL 평가셋의 실측-예측 산점도. (b) 후보의 예측 logS 분포와 판정 임계선. "
         f"MAE {e['MAE_log단위']:.3f} log 단위이므로 임계선 근처의 판정은 불확실하다.",
         ["experiment/solubility_test_predictions.csv", "experiment/solubility.csv"])


def fig_admet():
    m = jload("admet_meta.json")
    g = cload("admet_gate.csv")
    if m is None or g is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.6),
                             gridspec_kw={"width_ratios": [1, 1.15]})

    ax = axes[0]
    eps = [e["엔드포인트"] for e in m["관문_기준"]]
    rate = [e["통과_수"] / m["결과"]["입력"] * 100 for e in m["관문_기준"]]
    dirs = [e["방향"] for e in m["관문_기준"]]
    cols = {"해로움": C["warn"], "경보": "#9a7b2f", "이로움": C["actives"]}
    y = np.arange(len(eps))[::-1]
    ax.barh(y, rate, color=[cols[d] for d in dirs], height=0.65)
    ax.set_yticks(y); ax.set_yticklabels(eps, fontsize=8)
    ax.set_xlabel("통과율 (%)"); ax.set_xlim(0, 112)
    for yy, v in zip(y, rate):
        ax.text(v + 1.5, yy, f"{v:.0f}%", va="center", fontsize=8)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in cols.values()]
    ax.legend(handles, [f"{k}(값↑=나쁨)" if k == "해로움" else
                        ("경보(1=문제구조)" if k == "경보" else "이로움(값↑=좋음)")
                        for k in cols], fontsize=7, frameon=False, loc="lower right")
    ax.set_title(f"(a) 관문별 통과율 — 대상 {m['결과']['입력']}개", fontsize=9, loc="left")

    ax = axes[1]
    passed = g[g.admet_all_pass == 1].sort_values("pIC50_pred", ascending=False).head(15)
    show = ["hERG", "DILI", "AMES", "ClinTox", "Carcinogens_Lagunin",
            "HIA_Hou", "Bioavailability_Ma", "QED"]
    show = [c for c in show if c in passed.columns]
    if len(passed) and show:
        mat = passed[show].to_numpy(dtype=float)
        im = ax.imshow(mat.T, cmap="RdYlGn_r", vmin=0, vmax=1, aspect="auto")
        ax.set_yticks(range(len(show))); ax.set_yticklabels(show, fontsize=7.5)
        ax.set_xticks(range(len(passed)))
        ax.set_xticklabels(passed.id, rotation=90, fontsize=6)
        ax.grid(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.set_label("예측 확률 / 값", fontsize=7)
        cb.ax.tick_params(labelsize=7)
        ax.set_title(f"(b) 전 항목 통과 후보 상위 {len(passed)}개", fontsize=9, loc="left")
    else:
        ax.axis("off")
        ax.set_title("(b) 전 항목 통과 후보 없음", fontsize=9, loc="left")

    fig.suptitle("ADMET-AI 안전 관문", x=0.01, ha="left", fontsize=10)
    save(fig, "fig4_admet.png", "ADMET 관문 통과율과 후보별 값",
         "(a) 엔드포인트별 통과율. 색은 값이 큰 쪽이 해로운지 이로운지를 나타낸다. "
         "(b) 전 항목을 통과한 후보의 주요 예측값. 초록이 유리한 방향이다.",
         ["experiment/admet_gate.csv", "experiment/admet_meta.json"])


def fig_expansion():
    m = jload("generated_screen_meta.json")
    g = cload("generated_screen.csv")
    c = cload("alk_pred_candidates.csv")
    if m is None or g is None or c is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.3))

    ax = axes[0]
    labels = ["ChEMBL 표본", "REINVENT\n사전학습", "REINVENT\nALK 전이학습"]
    keys = ["chembl_표본", "prior", "focused"]
    vals = [m["출처별_집계"][k]["최종_통과율_%"] for k in keys]
    cols = [C["chembl"], C["prior"], C["focused"]]
    ax.bar(labels, vals, color=cols, width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.03 + 0.05, f"{v:.2f}%", ha="center", fontsize=8.5)
    ax.set_ylabel("입력 대비 최종 통과율 (%)")
    ax.set_ylim(0, max(vals) * 1.3)
    ax.set_title("(a) 같은 관문을 통과한 비율", fontsize=9, loc="left")

    ax = axes[1]
    bins = np.linspace(3, 10, 50)
    ax.hist(c.pIC50_pred, bins=bins, density=True, alpha=0.65,
            color=C["chembl"], label="ChEMBL 후보")
    for tag, col, lab in [("prior", C["prior"], "사전학습 생성"),
                          ("focused", C["focused"], "ALK 전이학습 생성")]:
        v = g[(g.source == tag) & g.pIC50_pred.notna()].pIC50_pred
        if len(v):
            ax.hist(v, bins=bins, density=True, histtype="step", lw=1.6,
                    color=col, label=lab)
    ax.axvline(7.0, color=C["warn"], lw=1.2, ls="--")
    ax.text(7.03, ax.get_ylim()[1] * 0.9, "임계 7.0", color=C["warn"], fontsize=8)
    ax.set_xlabel("예측 pIC50"); ax.set_ylabel("밀도")
    ax.legend(fontsize=7.5, frameon=False)
    ax.set_title("(b) 예측 활성 분포", fontsize=9, loc="left")

    fig.suptitle("탐색 공간 확장 — 생성 분자와 ChEMBL 표본 비교", x=0.01, ha="left", fontsize=10)
    save(fig, "fig5_expansion.png", "생성 분자와 ChEMBL 표본의 관문 통과 비교",
         "(a) 같은 세 관문을 통과한 비율. (b) 예측 pIC50 분포. "
         "전이학습 모델이 활성 쪽으로 분포를 옮겼다는 뜻이며, 활성 자체의 증거는 아니다.",
         ["experiment/generated_screen.csv", "experiment/generated_screen_meta.json",
          "experiment/alk_pred_candidates.csv"])


def fig_chemspace():
    g = cload("generated_screen.csv")
    c = cload("alk_pred_candidates.csv")
    a = cload("alk_activity_dataset.csv")
    if g is None or c is None or a is None:
        return
    from sklearn.decomposition import PCA

    rng = np.random.default_rng(13)
    gen = rfg.GetMorganGenerator(radius=2, fpSize=1024)

    def fps(smis, n):
        smis = list(smis)
        if len(smis) > n:
            smis = [smis[i] for i in rng.choice(len(smis), n, replace=False)]
        out = []
        for s in smis:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            arr = np.zeros(1024, dtype=np.int8)
            fp = gen.GetFingerprint(m)
            from rdkit import DataStructs
            DataStructs.ConvertToNumpyArray(fp, arr)
            out.append(arr)
        return np.array(out, dtype=float)

    sets = [
        ("ChEMBL 후보", fps(c.smiles, 1500), C["chembl"], 6),
        ("사전학습 생성", fps(g[g.source == "prior"].smiles, 1500), C["prior"], 6),
        ("ALK 전이학습 생성", fps(g[g.source == "focused"].smiles, 1500), C["focused"], 6),
        ("ALK 활성 분자(학습)", fps(a[a.pIC50 >= 8].smiles, 700), C["actives"], 10),
    ]
    sets = [s for s in sets if len(s[1])]
    X = np.vstack([s[1] for s in sets])
    p = PCA(n_components=2, random_state=13).fit(X)
    ev = p.explained_variance_ratio_

    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    i = 0
    for name, arr, col, size in sets:
        z = p.transform(arr)
        ax.scatter(z[:, 0], z[:, 1], s=size, alpha=0.45 if name != "ALK 활성 분자(학습)" else 0.8,
                   color=col, label=f"{name} (n={len(arr)})", edgecolor="none",
                   zorder=3 if name == "ALK 활성 분자(학습)" else 2)
        i += 1
    ax.set_xlabel(f"PC1 ({ev[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({ev[1]*100:.1f}%)")
    ax.legend(fontsize=7.5, frameon=False, loc="best")
    ax.set_title("화학 공간 지도 (ECFP4 → PCA)", loc="left", fontsize=10)
    save(fig, "fig6_chemspace.png", "화학 공간 지도",
         "ECFP4 지문을 PCA 로 2차원에 투영했다. 전이학습 생성 분자가 ALK 활성 분자 쪽으로 "
         "모이는지, 사전학습 생성 분자가 ChEMBL 과 다른 영역을 덮는지 확인한다.",
         ["experiment/generated_screen.csv", "experiment/alk_pred_candidates.csv",
          "experiment/alk_activity_dataset.csv"])


def fig_shape():
    s = cload("shape_similarity.csv")
    if s is None or not len(s):
        return
    fig, ax = plt.subplots(figsize=(5.0, 3.4))
    sc = ax.scatter(s.shape_tanimoto_3d, s.pIC50_pred, c=s.morgan_tanimoto_2d,
                    cmap="viridis", s=26, edgecolor="none")
    cb = fig.colorbar(sc, ax=ax, fraction=0.04)
    cb.set_label("2D 구조 유사도 (ECFP4)", fontsize=8)
    cb.ax.tick_params(labelsize=7)
    ax.set_xlabel("crizotinib 과의 3D 부피 겹침 (Tanimoto)")
    ax.set_ylabel("예측 pIC50")
    ax.set_title("공결정 리간드와의 3D 중첩도 vs 예측 활성 (보조 지표)", loc="left", fontsize=10)
    save(fig, "fig9_shape.png", "3D 중첩도와 예측 활성",
         "PDB 2XP2 의 공결정 리간드(crizotinib)에 Open3DAlign 으로 정렬한 뒤의 부피 겹침. "
         "2D 유사도가 낮은데 3D 겹침이 높은 후보는 골격이 다르면서 형태가 닮은 분자다.",
         ["experiment/shape_similarity.csv"])


def fig_docking():
    """현재 도킹 대상 251개를 출처(ChEMBL·ZINC·REINVENT 강화학습)별로 나눠 보여준다.
    예전 관문에서 도킹한 분자는 섞지 않는다."""
    m = jload("docking_meta.json")
    d = cload("docking/docking_results.csv")
    sl = cload("docking_shortlist.csv")
    if m is None or d is None or sl is None or not len(d) or "source" not in sl.columns:
        return
    ref = m["재도킹_검증"].get("crizotinib_affinity")
    rmsd = m["재도킹_검증"].get("최저_RMSD_A")
    d = d.assign(id=d["id"].astype(str))
    sl = sl.assign(id=sl["id"].astype(str))[["id", "source"]]
    d = d.merge(sl, on="id", how="inner")            # 현재 대상 251개만
    name = {"REINVENT_RL": "REINVENT 강화학습", "ChEMBL": "ChEMBL", "ZINC": "ZINC"}
    col = {"REINVENT_RL": C["gen"], "ChEMBL": C["chembl"], "ZINC": C["actives"]}
    order = ["ChEMBL", "ZINC", "REINVENT_RL"]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.4),
                             gridspec_kw={"width_ratios": [1.05, 1]})

    # (a) 상위 후보만 보여준다. 251개를 모두 적으면 이름이 겹쳐 읽을 수 없다.
    ax = axes[0]
    top = d.sort_values("affinity_kcal_per_mol").head(12)
    rows = [(r.id, r.affinity_kcal_per_mol, col[r.source]) for _, r in top.iterrows()]
    y = np.arange(len(rows))[::-1]
    ax.barh(y, [r[1] for r in rows], color=[r[2] for r in rows], height=0.72)
    for yy, (_, v, _) in zip(y, rows):
        ax.text(v + 0.15, yy, f"{v:.2f}", va="center", ha="left", fontsize=6.5, color="white")
    if ref is not None:
        ax.axvline(ref, color=C["warn"], lw=1.4, ls="--")
        ax.text(ref - 0.08, y[0] + 0.6, f"crizotinib {ref:.2f}", color=C["warn"],
                fontsize=7, ha="right", va="center")
    ax.set_yticks(y)
    ax.set_yticklabels([r[0] for r in rows], fontsize=7)
    ax.set_xlim(min(r[1] for r in rows) - 1.3, 0)
    ax.set_xlabel("GNINA affinity (kcal/mol) — 낮을수록 선호")
    ax.set_title("(a) 결합이 강한 순 상위 12개", fontsize=9, loc="left")
    handles = [Patch(facecolor=col[k], label=name[k]) for k in order]
    ax.legend(handles=handles, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2),
              ncol=3, frameon=False, handlelength=1.2, columnspacing=1.0)

    # (b) 세 출처의 분포를 겹쳐 본다. 어느 출처가 기준선을 넘는지가 핵심이다.
    ax = axes[1]
    bins = np.linspace(-10, -2.5, 22)
    for k in order:
        v = d[d.source == k].affinity_kcal_per_mol
        if len(v):
            ax.hist(v, bins=bins, color=col[k], alpha=0.7, label=f"{name[k]} (n={len(v)})")
    if ref is not None:
        ax.axvline(ref, color=C["warn"], lw=1.4, ls="--")
        ax.text(ref - 0.1, ax.get_ylim()[1] * 0.55, f"crizotinib {ref:.2f}", color=C["warn"],
                fontsize=7, rotation=90, ha="right", va="center")
    ax.set_xlabel("affinity (kcal/mol)")
    ax.set_ylabel("후보 수")
    ax.legend(fontsize=7, frameon=False, loc="upper right")
    ax.set_title("(b) 출처별 결합 점수 분포", fontsize=9, loc="left")

    sub = f"재도킹 검증 RMSD {rmsd:.2f} Å" if rmsd is not None else "재도킹 검증 실패"
    fig.suptitle(f"GNINA 도킹 결과 (현재 대상 {len(d)}개) — {sub}",
                 x=0.01, ha="left", fontsize=10)
    save(fig, "fig7_docking.png", "GNINA 도킹 결과",
         "(a) 결합이 강한 상위 12개. 막대 색은 출처다. 붉은 점선은 공결정 리간드 crizotinib 을 "
         "같은 조건으로 다시 도킹한 점수이며, 이 설정이 결정 구조를 RMSD 0.46 Å 로 재현했다. "
         "(b) ChEMBL·ZINC·REINVENT 강화학습 세 출처의 점수 분포. 세 출처는 같은 관문을 거쳤다.",
         ["experiment/docking/docking_results.csv", "experiment/docking_shortlist.csv",
          "experiment/docking_meta.json"])


def fig_sources():
    """세 출처를 같은 관문에 태웠을 때의 비교."""
    m = jload("merged_sources_meta.json")
    if m is None:
        return
    res = m["ADMET_결과"]
    names = {"ChEMBL": "ChEMBL 37\n(논문 보고)", "ZINC": "ZINC20\n(구매 카탈로그)",
             "REINVENT_RL": "REINVENT 강화학습\n(만들어 간 분자)"}
    order = [k for k in ["ChEMBL", "ZINC", "REINVENT_RL"] if k in res]
    cols = {"ChEMBL": C["chembl"], "ZINC": C["accent"], "REINVENT_RL": C["focused"]}

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    ax = axes[0]
    vals = [res[k]["대상"] for k in order]
    ax.bar(range(len(order)), vals, color=[cols[k] for k in order], width=0.6)
    for i, v in enumerate(vals):
        ax.text(i, v * 1.1, f"{v:,}", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([names[k] for k in order], fontsize=7.5)
    ax.set_ylabel("ADMET 대상 수 (로그)")
    ax.set_title("(a) 같은 관문까지 올라온 수", fontsize=9, loc="left")

    ax = axes[1]
    rates = [res[k]["통과율_%"] for k in order]
    ax.bar(range(len(order)), rates, color=[cols[k] for k in order], width=0.6)
    for i, v in enumerate(rates):
        ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", fontsize=8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([names[k] for k in order], fontsize=7.5)
    ax.set_ylabel("ADMET 9개 전부 통과 비율 (%)")
    ax.set_ylim(0, max(rates) * 1.3)
    ax.set_title("(b) 통과율", fontsize=9, loc="left")

    fig.suptitle("세 출처를 같은 관문으로 비교", x=0.01, y=1.0,
                 ha="left", fontsize=10)
    save(fig, "fig12_sources.png", "세 출처 비교",
         "ChEMBL 은 논문에 보고된 분자, ZINC 는 구매 가능한 카탈로그, REINVENT 강화학습은 "
         "점수 함수를 보고 만들어 간 분자다. 세 출처 모두 용해도·두 활성 모델 합의·신뢰도 "
         "관문을 통과한 분자만 ADMET 대상이 되었다. 생성 분자의 통과율이 높은 것은 점수 "
         "함수에 QED 와 경보 구조 회피를 넣었기 때문이며, 활성 자체의 증거는 아니다.",
         ["experiment/merged_sources_meta.json"])


def fig_confidence():
    """신뢰도 관문 — 예측값이 학습 범위를 넘을 때 seed 가 엇갈린다."""
    d = cload("confidence_sample.csv")
    act = jload("alk_pred_meta.json")
    if d is None or act is None or "신뢰도_관문" not in act:
        return
    g = act["신뢰도_관문"]
    tmax, smax = g["학습범위_상한"], g["표준편차_상한"]

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2),
                             gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axes[0]
    ok = (d.pIC50_pred <= tmax) & (d.pIC50_sd <= smax)
    ax.scatter(d.pIC50_pred[ok], d.pIC50_sd[ok], s=6, alpha=0.35,
               color=C["chembl"], edgecolor="none", label=f"관문 통과 (n={int(ok.sum()):,})")
    ax.scatter(d.pIC50_pred[~ok], d.pIC50_sd[~ok], s=12, alpha=0.8,
               color=C["warn"], edgecolor="none", label=f"관문 탈락 (n={int((~ok).sum()):,})")
    ax.axvline(tmax, color=C["accent"], lw=1.2, ls="--")
    ax.axhline(smax, color=C["accent"], lw=1.2, ls="--")
    ax.text(tmax, ax.get_ylim()[1]*0.96, f" 학습 최대 {tmax}", fontsize=7,
            color=C["accent"], va="top")
    ax.text(ax.get_xlim()[0], smax, f" seed 표준편차 {smax}", fontsize=7,
            color=C["accent"], va="bottom")
    ax.set_xlabel("예측 pIC50 (3-seed 평균)")
    ax.set_ylabel("seed 간 표준편차")
    ax.legend(fontsize=7, frameon=False, loc="upper left")
    ax.set_title("(a) 학습 범위를 벗어날수록 seed 가 엇갈린다", fontsize=9, loc="left", pad=14)

    ax = axes[1]
    over = d.pIC50_pred > tmax
    ax.boxplot([d.pIC50_sd[~over], d.pIC50_sd[over]], tick_labels=["10.0 이하", "10.0 초과"],
               widths=0.5, showfliers=False,
               medianprops=dict(color=C["warn"], lw=1.6))
    ax.set_ylabel("seed 간 표준편차")
    ax.set_title("(b) 예측값 구간별 불일치", fontsize=9, loc="left", pad=14)
    for i, sel in enumerate([~over, over]):
        med = d.pIC50_sd[sel].median()
        ax.annotate(f"중앙값 {med:.2f}", xy=(i + 1, med), xytext=(i + 1.28, med),
                    fontsize=7.5, va="center", color=C["accent"],
                    arrowprops=dict(arrowstyle="-", lw=0.6, color=C["accent"]))

    fig.suptitle("신뢰도 관문 — 세 seed 의 불일치가 외삽을 가려낸다",
                 x=0.01, y=1.0, ha="left", fontsize=10)
    save(fig, "fig10_confidence.png", "신뢰도 관문",
         f"표본 {len(d):,}개. 학습 데이터의 pIC50 최대값은 {tmax} 이다. 그보다 큰 값을 내는 분자는 "
         f"세 seed 가 크게 엇갈린다(중앙값 {d.pIC50_sd[over].median():.2f} 대 "
         f"{d.pIC50_sd[~over].median():.2f}). 이 관문으로 범위 밖 "
         f"{g['범위_밖이라_버림']:,}개와 seed 불일치 {g['세_seed_가_엇갈려_버림']:,}개를 뺐다.",
         ["experiment/confidence_sample.csv", "experiment/alk_pred_meta.json"])


def fig_prefilter():
    """도킹 전 화학 관문 — 어떤 기준이 몇 개를 걸렀는가."""
    m = jload("docking_prefilter_meta.json")
    if m is None:
        return
    steps = m["단계별_생존"]
    names = [s["기준"] for s in steps]
    vals = [s["남은_수"] for s in steps]

    fig, ax = plt.subplots(figsize=(7.2, 2.9))
    y = np.arange(len(names))[::-1]
    ax.barh(y, vals, color=[C["accent"]] + [C["chembl"]] * (len(names) - 2) + [C["focused"]],
            height=0.6)
    for yy, v in zip(y, vals):
        ax.text(v * 1.08, yy, f"{v:,}", va="center", fontsize=8, color="#333")
    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8)
    ax.set_xscale("log")
    ax.set_xlim(100, max(vals) * 4)
    ax.set_xlabel("남은 후보 수 (로그 눈금)")
    ax.set_title("도킹 전 화학 관문 — 개수가 아니라 기준으로 줄였다",
                 loc="left", fontsize=10)
    cut = m["기준"][-1]["저해제_분포"]
    save(fig, "fig11_prefilter.png", "도킹 전 화학 관문",
         f"GNINA 는 분자당 17~24초라 ADMET 통과분 {vals[0]:,}개를 전부 도킹하면 "
         f"약 {vals[0]*17/3600:.0f}~{vals[0]*24/3600:.0f}시간이 걸린다. 마지막 기준인 3D 형태 겹침 문턱은 "
         f"실제 ALK 저해제 {cut['표본_수']}개를 같은 방법으로 공결정 리간드에 겹쳐 본 분포에서 "
         f"가져왔다(중앙값 {cut['중앙값']}, 75분위 {cut['75분위']}).",
         ["experiment/docking_prefilter_meta.json"])


def fig_final_structures():
    f = cload("final_candidates.csv")
    if f is None or not len(f):
        return
    top = f.head(10)
    mols, legends = [], []
    for _, r in top.iterrows():
        m = Chem.MolFromSmiles(r.smiles)
        if m is None:
            continue
        mols.append(m)
        legends.append(f"{r.id}\npIC50 {r.pIC50_pred:.2f} · logS {r.pred_logS:.2f}")
    from rdkit.Chem.Draw import rdMolDraw2D
    opts = rdMolDraw2D.MolDrawOptions()
    opts.legendFontSize = 34          # 보고서에서 줄어들어도 읽히게 라벨을 크게 둔다
    opts.legendFraction = 0.2
    img = Draw.MolsToGridImage(mols, legends=legends, molsPerRow=5,
                               subImgSize=(330, 300), drawOptions=opts, returnPNG=False)
    path = FIG / "fig8_final_structures.png"
    img.save(path)
    INDEX.append({"파일": f"experiment/figures/{path.name}",
                  "제목": "최종 후보 구조",
                  "설명": "최종 후보 10개의 2D 구조. 각 구조 아래의 pIC50 과 logS 는 예측값이다. 후보별 SMILES 는 표 5 에 있다.",
                  "원자료": ["experiment/final_candidates.csv"]})
    print(f"  [그림] {path.name}")


def main():
    print("[11] 그림 생성")
    for fn in [fig_funnel, fig_gnn, fig_solubility, fig_admet,
               fig_expansion, fig_chemspace, fig_docking, fig_final_structures,
               fig_shape, fig_confidence, fig_prefilter, fig_sources]:
        try:
            fn()
        except Exception as e:
            print(f"  ! {fn.__name__} 실패: {type(e).__name__}: {e}")
    (FIG / "figure_index.json").write_text(
        json.dumps({"그림": INDEX}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {FIG/'figure_index.json'} ({len(INDEX)}개)")


if __name__ == "__main__":
    sys.exit(main())
