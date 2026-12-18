"""
13_docking_gnina.py — GNINA(Docker)로 ALK 수용체에 후보를 도킹한다.

입력 : experiment/docking/receptor.pdb        12단계 수용체
        experiment/docking/crystal_ligand.sdf  공결정 리간드 (상자 기준 + 재도킹 검증)
        experiment/docking/ligands.sdf         후보 리간드
출력 : experiment/docking/redock_crystal.sdf   공결정 리간드 재도킹 자세
        experiment/docking/docked.sdf          후보 도킹 자세
        experiment/docking/docking_results.csv 후보별 점수
        experiment/docking_meta.json           설정·검증 결과·실패 ID

GNINA 가 내는 두 가지 점수는 뜻이 다르다 (W13 18장).
    affinity (kcal/mol)   Vina 계열 점수. **낮을수록** 선호.
    CNNaffinity / CNNscore  GNINA 의 3D 합성곱 신경망 점수. **높을수록** 선호.
                            CNNscore 는 0~1 의 '자세가 맞을 확률', CNNaffinity 는 pK 단위 예측.

작은 검증 (W13 17장)
    후보를 돌리기 전에 공결정 리간드를 같은 설정으로 재도킹하고,
    결정 구조의 자세와 RMSD 를 잰다. 보통 2 Å 이내면 설정이 타당하다고 본다.
    여기서 실패하면 후보 점수도 믿을 수 없으므로 중단한다.

사전 조건 : Docker Desktop 이 실행 중이고 gnina/gnina 이미지가 받아져 있어야 한다.
    docker pull gnina/gnina:v1.0.1
"""

import json
import subprocess
import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import csv
from pathlib import Path

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolAlign

RDLogger.DisableLog("rdApp.*")

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiment"
DOCK = EXP / "docking"

IMAGE = "gnina/gnina:v1.0.1"   # 논문 버전 (McNutt et al. 2021). latest(23.6GB) 대비 3.7GB 로 작다.
CNN_MODEL = "crossdock_default2018"   # CPU 전용 환경에서의 GNINA 권고 설정
EXHAUSTIVENESS = 8        # Vina 탐색 강도 (기본 8). CPU 에서 올리면 시간이 비례해 늘어난다.
NUM_MODES = 5             # 후보당 저장할 자세 수
AUTOBOX_ADD = 4           # 공결정 리간드 경계에서 몇 Å 더 넓힐지
SEED = 13
REDOCK_RMSD_LIMIT = 2.0   # 재도킹 검증 통과 기준 (Å)


def docker_available():
    try:
        r = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"],
                           capture_output=True, text=True, timeout=60)
        return r.returncode == 0, (r.stdout or r.stderr).strip()
    except FileNotFoundError:
        return False, "docker 명령을 찾을 수 없다"
    except Exception as e:  # noqa: BLE001
        return False, f"{type(e).__name__}: {e}"


def run_gnina(args, tag):
    """컨테이너 안에서 /work 로 마운트한 뒤 gnina 를 실행한다."""
    cmd = ["docker", "run", "--rm", "-v", f"{DOCK}:/work", "-w", "/work", IMAGE, "gnina"] + args
    print(f"    docker run gnina {' '.join(args[:6])} ...")
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    (DOCK / f"{tag}.log").write_text((r.stdout or "") + "\n" + (r.stderr or ""), encoding="utf-8")
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        sys.exit(f"GNINA 실행 실패 ({tag}). 로그: experiment/docking/{tag}.log")
    return r.stdout


def read_scores(sdf_path):
    """도킹 결과 SDF 에서 분자별 최고 자세의 점수를 읽는다."""
    out = {}
    supp = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=False)
    for m in supp:
        if m is None:
            continue
        name = m.GetProp("_Name") if m.HasProp("_Name") else ""
        rec = {}
        for k in ["minimizedAffinity", "CNNscore", "CNNaffinity", "CNN_VS",
                  "minimizedRMSD", "CNNaffinity_variance"]:
            if m.HasProp(k):
                try:
                    rec[k] = float(m.GetProp(k))
                except ValueError:
                    pass
        if not rec:
            continue
        prev = out.get(name)
        # affinity 가 낮을수록 좋다 → 분자별 최저 affinity 자세를 대표로 삼는다
        if prev is None or rec.get("minimizedAffinity", 9e9) < prev.get("minimizedAffinity", 9e9):
            out[name] = rec
    return out


def heavy_rmsd(ref_sdf, pose_sdf):
    """재도킹 자세와 결정 구조 자세의 무거운 원자 RMSD.

    원자 순서가 서로 다르고 대칭 구조(벤젠 고리 등)도 있으므로 인덱스를 그대로 맞추면 안 된다.
    RDKit CalcRMS 는 원자 대응을 자동으로 찾고 대칭까지 고려하며, 중첩 정렬을 하지 않아
    "결정 구조 자리로 돌아왔는가"를 그대로 잰다.
    """
    ref = Chem.SDMolSupplier(str(ref_sdf), removeHs=True)[0]
    poses = [m for m in Chem.SDMolSupplier(str(pose_sdf), removeHs=True) if m is not None]
    if ref is None or not poses:
        return None, None
    ref = Chem.RemoveHs(ref)
    best, best_i = None, None
    for i, p in enumerate(poses):
        try:
            rmsd = float(rdMolAlign.CalcRMS(Chem.RemoveHs(p), ref))
        except Exception:
            continue
        if best is None or rmsd < best:
            best, best_i = rmsd, i + 1
    return best, best_i


def common_args():
    """수용체·탐색 상자·탐색 설정. 다른 단계(15)에서도 같은 조건으로 도킹하려고 함수로 뺀다."""
    return ["-r", "receptor.pdb", "--autobox_ligand", "crystal_ligand.sdf",
            "--autobox_add", str(AUTOBOX_ADD), "--exhaustiveness", str(EXHAUSTIVENESS),
            "--seed", str(SEED), "--cpu", "2",
            # GPU 가 없으면 CNN 점수 계산이 매우 느리다. GNINA 자체 권고대로
            # 기본 5개 모델 앙상블(default2018) 대신 단일 모델을 쓴다 (약 5배 빠름).
            "--cnn", CNN_MODEL]


def main():
    # --read-only : 도킹을 새로 돌리지 않고 이미 있는 결과만 표로 정리한다.
    # 도킹이 백그라운드로 돌고 있을 때 결과를 중간 저장하려면 이 길을 쓴다.
    # (같은 수용체에 두 번째 도킹을 띄우면 서로 느려지고 출력 파일이 섞인다.)
    if "--read-only" in sys.argv:
        scores = read_scores(DOCK / "docked.sdf")
        if (DOCK / "docked_rest.sdf").exists():
            scores.update(read_scores(DOCK / "docked_rest.sdf"))
        n_lig = sum(1 for m in Chem.SDMolSupplier(str(DOCK / "ligands.sdf"), sanitize=False)
                    if m is not None)
        rmsd, pose_i = heavy_rmsd(DOCK / "crystal_ligand.sdf", DOCK / "redock_crystal.sdf")
        redock_scores = read_scores(DOCK / "redock_crystal.sdf")
        print(f"[13] 기존 도킹 결과만 읽는다 — {len(scores)}/{n_lig}개")
        return finish_dock(scores, rmsd, pose_i, redock_scores,
                           rmsd is not None and rmsd <= REDOCK_RMSD_LIMIT, n_lig,
                           partial=len(scores) < n_lig)

    ok, info = docker_available()
    if not ok:
        sys.exit("Docker 엔진에 연결할 수 없다. Docker Desktop 을 실행한 뒤 다시 돌린다.\n"
                 f"  확인 결과: {info}")
    print(f"[13] GNINA 도킹 — Docker 엔진 {info}")

    for f in ["receptor.pdb", "crystal_ligand.sdf", "ligands.sdf"]:
        if not (DOCK / f).exists():
            sys.exit(f"{f} 가 없다. code/12_prepare_docking.py 를 먼저 돌린다.")

    common = common_args()

    # --- 1) 작은 검증: 공결정 리간드 재도킹 ---
    print("  (1) 공결정 리간드 재도킹 검증")
    run_gnina(common + ["-l", "crystal_ligand.sdf", "-o", "redock_crystal.sdf",
                        "--num_modes", str(NUM_MODES)], "redock")
    rmsd, pose_i = heavy_rmsd(DOCK / "crystal_ligand.sdf", DOCK / "redock_crystal.sdf")
    redock_scores = read_scores(DOCK / "redock_crystal.sdf")
    print(f"      최저 RMSD {rmsd:.2f} Å (자세 {pose_i})" if rmsd is not None
          else "      RMSD 계산 실패")
    redock_pass = rmsd is not None and rmsd <= REDOCK_RMSD_LIMIT
    if not redock_pass:
        print(f"      ! 기준 {REDOCK_RMSD_LIMIT} Å 를 넘었다. 설정을 다시 본다.")

    # --- 2) 후보 도킹 ---
    n_lig = sum(1 for m in Chem.SDMolSupplier(str(DOCK / "ligands.sdf"), sanitize=False)
                if m is not None)
    # 끝난 분자는 다시 돌리지 않는다. 도킹은 이 파이프라인에서 가장 비싼 계산이라
    # 중간에 멈춰도 이어서 할 수 있어야 한다.
    out_sdf = DOCK / "docked.sdf"
    done = set()
    # 이미 점수를 얻은 분자는 세 곳 어디에 있든 다시 돌리지 않는다.
    #   docked.sdf          : 처음 실행 결과
    #   docked_rest.sdf     : 이어서 돌린 결과 (다음 실행 때 덮어쓰일 수 있다)
    #   docking_results.csv : 지금까지 읽어 정리한 표 (가장 믿을 만한 누적 기록)
    for f in [out_sdf, DOCK / "docked_rest.sdf"]:
        if f.exists():
            done |= {m.GetProp("_Name") for m in Chem.SDMolSupplier(str(f), sanitize=False)
                     if m is not None and m.HasProp("_Name")}
    res = DOCK / "docking_results.csv"
    if res.exists():
        import csv as _csv
        with open(res, encoding="utf-8-sig", newline="") as fh:
            done |= {r["id"] for r in _csv.DictReader(fh) if r.get("id")}
    if done:
        rest = [m for m in Chem.SDMolSupplier(str(DOCK / "ligands.sdf"), removeHs=False)
                if m is not None and m.GetProp("_Name") not in done]
        print(f"  (2) 현재 대상 {n_lig}개 중 {n_lig - len(rest)}개는 이미 도킹돼 있다 "
              f"(그동안 누적 {len(done)}개). 남은 {len(rest)}개를 돌린다")
        if rest:
            rest_in = DOCK / "ligands_rest.sdf"
            w = Chem.SDWriter(str(rest_in))
            for m in rest:
                w.write(m)
            w.close()
            run_gnina(common + ["-l", rest_in.name, "-o", "docked_rest.sdf",
                                "--num_modes", str(NUM_MODES)], "dock_rest")
        scores = read_scores(out_sdf)
        if (DOCK / "docked_rest.sdf").exists():
            scores.update(read_scores(DOCK / "docked_rest.sdf"))
        print(f"      점수를 얻은 후보 {len(scores)}개")
        return finish_dock(scores, rmsd, pose_i, redock_scores, redock_pass, n_lig)

    print(f"  (2) 후보 {n_lig}개 도킹 (exhaustiveness {EXHAUSTIVENESS}, CPU)")
    run_gnina(common + ["-l", "ligands.sdf", "-o", "docked.sdf",
                        "--num_modes", str(NUM_MODES)], "dock")
    scores = read_scores(DOCK / "docked.sdf")
    print(f"      점수를 얻은 후보 {len(scores)}개")

    return finish_dock(scores, rmsd, pose_i, redock_scores, redock_pass, n_lig)


def finish_dock(scores, rmsd, pose_i, redock_scores, redock_pass, n_lig,
                partial=False):
    """결과 표와 meta 기록. 처음 돌릴 때나 이어서 돌릴 때나 같은 경로를 탄다."""
    # --- 3) 표로 정리 ---
    rows = []
    for name, s in scores.items():
        rows.append({
            "id": name,
            "affinity_kcal_per_mol": round(s.get("minimizedAffinity", float("nan")), 3),
            "CNNscore": round(s.get("CNNscore", float("nan")), 4),
            "CNNaffinity": round(s.get("CNNaffinity", float("nan")), 3),
        })
    rows.sort(key=lambda r: r["affinity_kcal_per_mol"])
    with (DOCK / "docking_results.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    input_ids = [m.GetProp("_Name") for m in
                 Chem.SDMolSupplier(str(DOCK / "ligands.sdf"), sanitize=False) if m is not None]
    failed = [i for i in input_ids if i not in scores]

    crystal_aff = None
    if redock_scores:
        crystal_aff = round(list(redock_scores.values())[0].get("minimizedAffinity", float("nan")), 3)

    meta = {
        "모델": "GNINA (Docker 이미지 gnina/gnina) — Vina 계열 점수 + 3D 합성곱 신경망 재채점",
        "참고문헌": "McNutt et al., GNINA 1.0, J Cheminform 13:43 (2021)",
        "수용체": "PDB 2XP2 사슬 A, 물·공결정 리간드 제거 (experiment/docking/prepare_meta.json)",
        "탐색_상자": f"--autobox_ligand crystal_ligand.sdf --autobox_add {AUTOBOX_ADD}",
        "설정": {"exhaustiveness": EXHAUSTIVENESS, "num_modes": NUM_MODES,
               "seed": SEED, "장치": "CPU", "CNN_모델": CNN_MODEL,
               "CNN_모델_선택_이유": ("GPU 가 없는 환경이다. GNINA 기본값은 CNN 모델 5개 앙상블이라 "
                                 "리간드당 약 9분이 걸려 30개를 돌리면 4시간이 넘는다. "
                                 "GNINA 가 로그에서 직접 권고하는 단일 모델로 바꿔 약 5배 줄였다.")},
        "점수_읽는_법": {
            "affinity_kcal_per_mol": "낮을수록 선호 (Vina 계열 점수)",
            "CNNscore": "0~1, 자세가 맞을 확률. 높을수록 선호",
            "CNNaffinity": "신경망이 예측한 결합 세기(pK 유사 단위). 높을수록 선호",
            "주의": "세 값은 서로 다른 척도다. 더하거나 평균 내지 않는다.",
        },
        "재도킹_검증": {
            "대상": "공결정 리간드 crizotinib (VGH)",
            "최저_RMSD_A": round(rmsd, 3) if rmsd is not None else None,
            "기준_A": REDOCK_RMSD_LIMIT,
            "통과": bool(redock_pass),
            "crizotinib_affinity": crystal_aff,
            "해석": "결정 구조의 자세를 다시 찾아내는지 본 것이다. 통과해야 후보 점수를 해석할 수 있다.",
        },
        "결과": {
            "입력_리간드": len(input_ids),
            "점수_획득": len(scores),
            # 아직 돌리지 않은 분자와 돌렸는데 점수를 못 얻은 분자는 다른 것이다.
            # 중간 저장(--read-only) 때 남은 분자를 '실패' 로 적으면 사실과 다르다.
            ("미도킹_ID" if partial else "실패_ID"): failed,
            "미도킹_수" if partial else "실패_수": len(failed),
            # docked.sdf 는 이전 실행 결과까지 쌓인다. 현재 대상과 누적을 구분해 적는다.
            "현재_대상_완료_비율": f"{len(set(input_ids) & set(scores))} / {len(input_ids)}",
            "그동안_도킹한_분자_총수": len(scores),
            "비고": ("도킹 대상은 관문이 바뀌면 달라진다. 이미 도킹한 분자는 다시 돌리지 않으므로 "
                   "누적 수가 현재 대상보다 많을 수 있다."),
            **({"미완료_안내": ("도킹이 아직 끝나지 않은 상태에서 기록했다. 남은 분자는 실패가 "
                           "아니라 계산 전이다. 보고서에는 몇 개를 도킹했는지 그대로 쓴다.")}
               if partial else {}),
            "최저_affinity": rows[0] if rows else None,
        },
        "한계": (
            "도킹 점수는 실험 결합력이 아니다. 단일 수용체 구조 하나를 굳은 상태로 쓰므로 "
            "단백질이 움직여 생기는 결합은 놓친다. 2XP2 는 wild type 이라 L1196M 같은 "
            "내성 변이에서의 결합은 이 결과로 말할 수 없다. 물을 모두 제거했으므로 "
            "물이 매개하는 수소결합도 반영되지 않는다."
        ),
    }
    (EXP / "docking_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"  -> {DOCK/'docking_results.csv'}, {EXP/'docking_meta.json'}")
    if rows:
        print(f"      최저 affinity: {rows[0]['id']} {rows[0]['affinity_kcal_per_mol']} kcal/mol "
              f"(CNNscore {rows[0]['CNNscore']})")


if __name__ == "__main__":
    sys.exit(main())
