"""
27_references.py — 보고서 참고문헌 목록을 만든다.

질문   : 보고서에서 모델·데이터·방법을 어떤 문헌으로 대신 설명할 수 있는가?
방법   : 아래 DOI 목록을 Crossref(공개 API)에서 조회해 저자·제목·학술지·권호·쪽수를 가져온다.
         기억에 의존해 서지 정보를 쓰지 않는다. DOI 가 없는 소프트웨어·문서는 URL 만 둔다.
출력   : experiment/references.json   (번호 순서가 보고서 인용 번호의 기본 순서다)

참고문헌을 넣는 이유: 방법 설명을 본문에 길게 쓰는 대신 [번호] 로 인용해 본문을 줄이기 위해서다.
보고서는 실제로 인용된 문헌만 첫 인용 순서대로 다시 번호를 매겨 싣는다 (build_report.py).
"""
import json
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "experiment" / "references.json"

# (키, DOI, 보고서에서 쓰는 곳 — 모델에게 주는 한 줄 설명)
BY_DOI = [
    ("opentargets", "10.1093/nar/gkac1046", "Open Targets 플랫폼 (질병-타겟 연관 점수)"),
    ("kwak2010", "10.1056/NEJMoa1006448", "ALK 재배열 비소세포폐암에서 crizotinib 의 효과"),
    ("crizotinib_sbdd", "10.1021/jm2007613", "PDB 2XP2 (ALK-crizotinib 공결정 구조)의 원 논문"),
    ("chembl", "10.1093/nar/gkad1004", "ChEMBL 데이터베이스"),
    ("lipinski", "10.1016/S0169-409X(96)00423-1", "Lipinski 5 규칙 (Ro5)"),
    ("bemis", "10.1021/jm9602928", "Bemis-Murcko 골격"),
    ("esol", "10.1021/ci034243x", "ESOL 용해도 데이터와 모델"),
    ("dmpnn", "10.1021/acs.jcim.9b00237", "D-MPNN (방향성 메시지 전달 신경망)"),
    ("chemprop", "10.1021/acs.jcim.3c01250", "Chemprop 패키지"),
    ("ecfp", "10.1021/ci100050t", "ECFP 원형 지문"),
    ("admetai", "10.1093/bioinformatics/btae416", "ADMET-AI"),
    ("open3dalign", "10.1007/s10822-011-9462-9", "Open3DAlign 3D 정렬"),
    ("gnina", "10.1186/s13321-021-00522-2", "GNINA 1.0 도킹"),
    ("reinvent4", "10.1186/s13321-024-00812-5", "REINVENT 4 생성 모델"),
    ("zinc20", "10.1021/acs.jcim.0c00675", "ZINC20 구매 가능한 화합물 카탈로그"),
    ("qed", "10.1038/nchem.1243", "QED (약물 유사성 점수)"),
    ("pains", "10.1021/jm901137j", "PAINS 경보 구조"),
    ("brenk", "10.1002/cmdc.200700139", "BRENK 경보 구조"),
]
# DOI 가 없는 것. 서지 정보는 출판처 페이지에서 확인한 값이다.
MANUAL = [
    ("sklearn", "Pedregosa F, Varoquaux G, Gramfort A, Michel V, Thirion B, Grisel O, et al. "
                "Scikit-learn: Machine Learning in Python. Journal of Machine Learning Research. "
                "2011;12:2825-2830.",
     "https://jmlr.org/papers/v12/pedregosa11a.html", "scikit-learn (MLP, HistGradientBoosting)"),
    ("rdkit", "RDKit: Open-source cheminformatics software. https://www.rdkit.org",
     "https://www.rdkit.org", "RDKit (규칙 필터, 부분구조, 지문)"),
    ("solar", "Upstage. Solar Pro 4 model documentation (512K context, reasoning_effort). Upstage Console.",
     "https://console.upstage.ai/docs/models/solar-pro-4", "본문을 쓴 Solar Pro 4"),
]


def fetch(doi):
    req = urllib.request.Request("https://api.crossref.org/works/" + doi,
                                 headers={"User-Agent": "reference-builder/1.0"})
    return json.loads(urllib.request.urlopen(req, timeout=40).read().decode("utf-8"))["message"]


def fmt_authors(authors):
    names = []
    for a in authors[:6]:
        ini = "".join(w[0] for w in a.get("given", "").replace("-", " ").split())
        names.append(f"{a.get('family', '')} {ini}".strip())
    return ", ".join(names) + (", et al" if len(authors) > 6 else "")


def main():
    refs = []
    for key, doi, purpose in BY_DOI:
        m = fetch(doi)
        title = " ".join((m.get("title") or [""])[0].replace("─", "—").split()).rstrip(".")
        year = ((m.get("published-print") or m.get("published") or m.get("issued"))
                ["date-parts"][0][0])
        jour = (m.get("container-title") or [""])[0]
        vol, issue = m.get("volume", ""), m.get("issue", "")
        page = m.get("page") or m.get("article-number") or ""
        loc = f"{vol}" + (f"({issue})" if issue else "") + (f":{page}" if page else "")
        text = f"{fmt_authors(m.get('author', []))}. {title}. {jour}. {year};{loc}."
        refs.append({"key": key, "citation": text, "url": f"https://doi.org/{doi}",
                     "doi": doi, "용도": purpose})
        time.sleep(0.3)
        print(f"  {key}: {text[:90]}")
    for key, text, url, purpose in MANUAL:
        refs.append({"key": key, "citation": text, "url": url, "doi": None, "용도": purpose})
    OUT.write_text(json.dumps({
        "설명": "Crossref 에서 DOI 로 조회한 서지 정보. 번호는 이 목록의 순서(1부터)다.",
        "참고문헌": refs}, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"-> {OUT} ({len(refs)}건)")


if __name__ == "__main__":
    main()
