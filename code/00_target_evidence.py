"""
00_target_evidence.py — 질병 → 타겟 → 구조 근거를 공개 DB에서 직접 받아 저장한다.

입력 : 없음 (질병/타겟 식별자는 아래 상수)
출력 : experiment/target_evidence.json   (사람이 URL을 열어 대조할 수 있는 근거 모음)
        data/raw_cache/*.json            (원응답 — 재현/감사용)

근거는 세 곳에서 서로 교차 확인한다.
  1) Open Targets Platform : 질병(비소세포폐암) ↔ 타겟(ALK) 연관 근거와 점수
  2) UniProt               : 사람 ALK 단백질(Q9UM73)의 기능·길이
  3) RCSB PDB              : 공결정 구조와 결합 리간드

인터넷이 끊겨 있으면 data/raw_cache 의 원응답을 그대로 읽어 동일 결과를 만든다.
"""

import json
import sys

# Windows 콘솔(cp949)에서도 한글/기호가 깨지지 않게 한다.
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
CACHE = ROOT / "data" / "raw_cache"
EXP.mkdir(exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

# --- 식별자 (보고서에 그대로 인용되는 값) ---------------------------------
DISEASE_NAME = "비소세포폐암 (non-small cell lung carcinoma)"
DISEASE_EFO = "MONDO_0005233"
TARGET_SYMBOL = "ALK"
TARGET_ENSEMBL = "ENSG00000171094"
TARGET_UNIPROT = "Q9UM73"
TARGET_CHEMBL = "CHEMBL4247"
PDB_ID = "2XP2"          # ALK 키나아제 도메인 + crizotinib 공결정
PDB_LIGAND = "VGH"       # 2XP2 의 결합 리간드 화학성분 ID

TIMEOUT = 60


def cached_get(name, fn):
    """원응답을 data/raw_cache 에 남기고, 있으면 그대로 재사용한다."""
    p = CACHE / f"{name}.json"
    if p.exists():
        print(f"  [cache] {name}")
        return json.loads(p.read_text(encoding="utf-8"))
    print(f"  [fetch] {name}")
    data = fn()
    p.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return data


def open_targets():
    q = """
    query ($efo: String!, $ensg: String!) {
      disease(efoId: $efo) {
        id name description
        associatedTargets(BFilter: "ALK", page: {index: 0, size: 5}) {
          count
          rows { target { id approvedSymbol } score datatypeScores { id score } }
        }
      }
      target(ensemblId: $ensg) {
        id approvedSymbol approvedName biotype
        proteinIds { id source }
        functionDescriptions
      }
    }"""
    r = requests.post(
        "https://api.platform.opentargets.org/api/v4/graphql",
        json={"query": q, "variables": {"efo": DISEASE_EFO, "ensg": TARGET_ENSEMBL}},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def uniprot():
    r = requests.get(
        f"https://rest.uniprot.org/uniprotkb/{TARGET_UNIPROT}.json",
        params={"fields": "accession,protein_name,gene_names,length,cc_function,ft_domain,cc_disease"},
        timeout=TIMEOUT,
    )
    r.raise_for_status()
    return r.json()


def rcsb_entry():
    r = requests.get(f"https://data.rcsb.org/rest/v1/core/entry/{PDB_ID}", timeout=TIMEOUT)
    r.raise_for_status()
    return r.json()


def rcsb_polymer():
    r = requests.get(
        f"https://data.rcsb.org/rest/v1/core/polymer_entity/{PDB_ID}/1", timeout=TIMEOUT
    )
    r.raise_for_status()
    return r.json()


def rcsb_ligand():
    r = requests.get(
        f"https://data.rcsb.org/rest/v1/core/chemcomp/{PDB_LIGAND}", timeout=TIMEOUT
    )
    r.raise_for_status()
    return r.json()


def chembl_target():
    r = requests.get(
        f"https://www.ebi.ac.uk/chembl/api/data/target/{TARGET_CHEMBL}.json", timeout=TIMEOUT
    )
    r.raise_for_status()
    return r.json()


def main():
    print("[00] 타겟 근거 수집")
    ot = cached_get("opentargets_alk_nsclc", open_targets)
    up = cached_get("uniprot_Q9UM73", uniprot)
    pdb = cached_get(f"rcsb_entry_{PDB_ID}", rcsb_entry)
    poly = cached_get(f"rcsb_polymer_{PDB_ID}", rcsb_polymer)
    lig = cached_get(f"rcsb_chemcomp_{PDB_LIGAND}", rcsb_ligand)
    ct = cached_get("chembl_target_CHEMBL4247", chembl_target)

    # --- Open Targets 연관 점수 추출 ---
    assoc = ot["data"]["disease"]["associatedTargets"]["rows"]
    row = next((r for r in assoc if r["target"]["id"] == TARGET_ENSEMBL), None)
    overall = row["score"] if row else None
    datatypes = {d["id"]: round(d["score"], 4) for d in row["datatypeScores"]} if row else {}

    # --- UniProt 기능 문장 ---
    func = ""
    for c in up.get("comments", []):
        if c["commentType"] == "FUNCTION":
            func = c["texts"][0]["value"]
            break
    disease_names = [
        c["disease"]["diseaseId"]
        for c in up.get("comments", [])
        if c["commentType"] == "DISEASE" and "disease" in c
    ]

    # --- 구조 정보 ---
    poly_src = poly.get("entity_src_gen", [{}])
    organism = poly_src[0].get("pdbx_gene_src_scientific_name") if poly_src else None
    mutation = poly.get("entity_poly", {}).get("rcsb_mutation_count", 0)

    evidence = {
        "질문": "어떤 질병의 어떤 단백질을 대상으로 하는가?",
        "질병": {
            "이름": DISEASE_NAME,
            "하위유형": "ALK 유전자 재배열(ALK-rearranged) 비소세포폐암",
            "EFO_ID": DISEASE_EFO,
            "Open_Targets_URL": f"https://platform.opentargets.org/disease/{DISEASE_EFO}",
            "설명": (ot["data"]["disease"].get("description") or "")[:400],
        },
        "타겟": {
            "기호": TARGET_SYMBOL,
            "이름": ot["data"]["target"]["approvedName"],
            "Ensembl": TARGET_ENSEMBL,
            "UniProt": TARGET_UNIPROT,
            "UniProt_URL": f"https://www.uniprot.org/uniprotkb/{TARGET_UNIPROT}",
            "아미노산_길이": up["sequence"]["length"],
            "UniProt_기능": func,
            "UniProt_질환_주석": disease_names,
            "ChEMBL_ID": TARGET_CHEMBL,
            "ChEMBL_URL": f"https://www.ebi.ac.uk/chembl/target_report_card/{TARGET_CHEMBL}/",
            "ChEMBL_단백질_종류": ct.get("target_type"),
            "조절_방향": "억제 (ALK 융합 단백질의 구성적 키나아제 활성을 낮춘다)",
        },
        "연관_근거": {
            "Open_Targets_종합점수": overall,
            "근거유형별_점수": datatypes,
            "Open_Targets_연관_URL": (
                f"https://platform.opentargets.org/evidence/{TARGET_ENSEMBL}/{DISEASE_EFO}"
            ),
        },
        "구조": {
            "PDB_ID": PDB_ID,
            "PDB_URL": f"https://www.rcsb.org/structure/{PDB_ID}",
            "제목": pdb["struct"]["title"],
            "실험법": pdb["exptl"][0]["method"],
            "분해능_A": pdb.get("rcsb_entry_info", {}).get("resolution_combined", [None])[0],
            "유래_생물종": organism,
            "변이_개수": mutation,
            "wild_type_여부": "변이 0개 → wild type 키나아제 도메인" if mutation == 0 else f"변이 {mutation}개 포함",
            "공결정_리간드_ID": PDB_LIGAND,
            "공결정_리간드_이름": lig["chem_comp"]["name"],
            "공결정_리간드_SMILES": lig.get("rcsb_chem_comp_descriptor", {}).get("SMILES_stereo"),
            "공결정_리간드_InChIKey": lig.get("rcsb_chem_comp_descriptor", {}).get("InChIKey"),
        },
        "한_줄_요약": (
            f"{DISEASE_NAME} › ALK 수용체 티로신 키나아제(ALK 재배열로 구성적 활성화) › "
            f"억제 › https://platform.opentargets.org/evidence/{TARGET_ENSEMBL}/{DISEASE_EFO} › PDB {PDB_ID}"
        ),
        "한계": (
            "Open Targets 점수는 문헌·유전체 근거의 집계이지 약효의 보증이 아니다. "
            f"PDB {PDB_ID}는 wild type 키나아제 도메인이므로 L1196M 등 내성 변이 특이적 결합은 이 구조만으로 판단할 수 없다."
        ),
    }

    out = EXP / "target_evidence.json"
    out.write_text(json.dumps(evidence, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {out}")
    print("  Open Targets 종합점수:", overall)
    print("  구조:", PDB_ID, "| 리간드:", PDB_LIGAND, "| 변이수:", mutation)


if __name__ == "__main__":
    sys.exit(main())
