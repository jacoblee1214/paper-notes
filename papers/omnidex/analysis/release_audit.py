"""OmniDex 공개 데이터(Hugging Face willfny/OmniDex, STD 1.0.0과 공유 자산 r1)의 파일 목록만으로 하는 점검.

데이터 본체(약 6.6 TB)는 받지 않는다. 받는 것은 카드·매니페스트와 tar 묶음마다 붙은 `.files.jsonl` 파일 목록(합계 약 81 MB)뿐이다.
파일이 data/hf/에 있으면 그것을 쓰고, 없으면 고정 리비전(SNAPSHOT)의 같은 경로에서 받는다.

V12  공개 범위: 묶음 수와 바이트(구성 요소별), 보기 수, 알려진 이상 장면
V13  물체: 충돌 자산 학습/시험 폴더의 고유 물체 이름 수, 이름 형식으로 본 출처(ShapeNet 합성 ID, OmniObject3D 범주_번호, 그 밖), 두 폴더의 겹침과 겹친 물체의 파일 SHA-256 비교
V14  seed 파지: 물체별 seed 파일 수, 200 B 이하 파일(빈 배열로 보이는 것) 수, 충돌 자산과의 대응
V15  받침: 공유 받침 자산의 물체 수
V16  시험 정답 파일: 장면 파일 수, 그룹별 수, 크기 분포(4 KB 미만 비율)
V17  학습 정답 파일: 41개 목록의 처음·끝 줄(바이트 범위 요청 1.2 KB씩)로 본 그룹 이름과 장면 번호 범위
V18  관측 묶음: 시험 관측 묶음 하나의 장면 수와 바이트로 학습·시험 관측 장면 수를 추정(묶음 크기가 거의 같으므로 바이트 비례)
실행: python3 analysis/release_audit.py      (표준 라이브러리 + numpy, 네트워크가 필요할 수 있음, 수십 초)
결과: analysis/release_audit_results.json
"""
import collections
import json
import re
import statistics
import urllib.request
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HF = ROOT / "data" / "hf"
OUT = ROOT / "analysis" / "release_audit_results.json"
REPO = "https://huggingface.co/datasets/willfny/OmniDex"
SNAPSHOT = "da2e830e1034de91c84b8fd0ded9336af55a75ba"  # 데이터 카드에 적힌 고정 리비전

FILES = {
    "std_1.0.0_release.json": "std/1.0.0/release.json",
    "std_1.0.0_manifests_known_source_anomalies.json": "std/1.0.0/manifests/known_source_anomalies.json",
    "std_1.0.0_validation_validation_report.json": "std/1.0.0/validation/validation_report.json",
    "configs_std.json": "configs/std.json",
    "assets_r1_collision_test_part-000000.tar.zst.files.jsonl": "assets/r1/collision/test/part-000000.tar.zst.files.jsonl",
    "assets_r1_collision_train_part-000000.tar.zst.files.jsonl": "assets/r1/collision/train/part-000000.tar.zst.files.jsonl",
    "assets_r1_collision_train_part-000001.tar.zst.files.jsonl": "assets/r1/collision/train/part-000001.tar.zst.files.jsonl",
    "assets_r1_visual_test_part-000000.tar.zst.files.jsonl": "assets/r1/visual/test/part-000000.tar.zst.files.jsonl",
    "assets_r1_supports_part-000000.tar.zst.files.jsonl": "assets/r1/supports/part-000000.tar.zst.files.jsonl",
    "std_1.0.0_grasp_seeds_train_part-000000.tar.zst.files.jsonl": "std/1.0.0/grasp_seeds/train/part-000000.tar.zst.files.jsonl",
    "std_1.0.0_grasp_seeds_test_part-000000.tar.zst.files.jsonl": "std/1.0.0/grasp_seeds/test/part-000000.tar.zst.files.jsonl",
    "obs_test_0.jsonl": "std/1.0.0/test/observations/part-000000.tar.files.jsonl",
    **{f"ann_test_{i}.jsonl": f"std/1.0.0/test/annotations/part-00000{i}.tar.zst.files.jsonl" for i in range(4)},
}


def fetch(local, remote, byte_range=None):
    path = HF / local
    if path.exists() and path.stat().st_size > 0:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(f"{REPO}/resolve/{SNAPSHOT}/{remote}")
    if byte_range:
        req.add_header("Range", f"bytes={byte_range[0]}-{byte_range[1]}")
    with urllib.request.urlopen(req, timeout=60) as r:
        path.write_bytes(r.read())
    return path


def jsonl(local):
    with open(fetch(local, FILES[local]), encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def source_of(name):
    if re.fullmatch(r"\d{8}_[0-9a-f]{30,32}", name):
        return "ShapeNet형 ID (범주8자리_해시)"
    if re.fullmatch(r"[a-z_]+_\d{3}", name):
        return "OmniObject3D형 이름 (범주_번호)"
    return "그 밖 (Google Scanned Objects형 제품명 등)"


def v12():
    rel = json.loads(fetch("std_1.0.0_release.json", FILES["std_1.0.0_release.json"]).read_text(encoding="utf-8"))
    comp = collections.defaultdict(lambda: [0, 0])
    for s in rel["shards"]:
        comp[s["component"]][0] += 1
        comp[s["component"]][1] += s["bytes"]
    cfg = json.loads(fetch("configs_std.json", FILES["configs_std.json"]).read_text(encoding="utf-8"))
    anom = json.loads(fetch("std_1.0.0_manifests_known_source_anomalies.json", FILES["std_1.0.0_manifests_known_source_anomalies.json"]).read_text(encoding="utf-8"))
    val = json.loads(fetch("std_1.0.0_validation_validation_report.json", FILES["std_1.0.0_validation_validation_report.json"]).read_text(encoding="utf-8"))
    return dict(archive_count=rel["archive_count"], archive_bytes=rel["archive_bytes"], archive_TB=rel["archive_bytes"] / 1e12,
                components={k: dict(archives=v[0], GB=v[1] / 1e9) for k, v in sorted(comp.items())},
                scope=rel["publication_scope"], license=rel["license"], views_per_scene=cfg["views_per_scene"],
                known_anomalies=len(anom), record_generation=val["checks"]["record_generation"]["status"],
                code_url_in_report=val["checks"]["public_code_url"]["url"],
                subsets_in_release="STD만 (Dmix, Dbox, Dgrid, Dshelf 묶음은 이 리비전에 없음)")


def objects_of(rows):
    c = collections.Counter()
    sha = {}
    for d in rows:
        name = d["archive_path"].split("/")[0]
        c[name] += 1
        sha[d["archive_path"]] = d["sha256"]
    return c, sha


def v13():
    te, te_sha = objects_of(jsonl("assets_r1_collision_test_part-000000.tar.zst.files.jsonl"))
    tr0, sha0 = objects_of(jsonl("assets_r1_collision_train_part-000000.tar.zst.files.jsonl"))
    tr1, sha1 = objects_of(jsonl("assets_r1_collision_train_part-000001.tar.zst.files.jsonl"))
    vt, _ = objects_of(jsonl("assets_r1_visual_test_part-000000.tar.zst.files.jsonl"))
    tr = set(tr0) | set(tr1)
    tr_sha = {**sha0, **sha1}
    overlap = sorted(tr & set(te))
    detail = []
    for o in overlap:
        keys = [k for k in te_sha if k.startswith(o + "/")]
        detail.append(dict(object=o, files=len(keys), identical_sha256=sum(tr_sha.get(k) == te_sha[k] for k in keys)))
    return dict(train_objects=len(tr), test_objects=len(te), union=len(tr | set(te)), overlap=len(overlap), overlap_detail=detail,
                overlap_share_of_test_pct=100 * len(overlap) / len(te), visual_test_objects=len(vt),
                visual_vs_collision_test_same=set(vt) == set(te),
                source_train=dict(collections.Counter(source_of(n) for n in tr)),
                source_test=dict(collections.Counter(source_of(n) for n in te)))


def v14():
    out = {}
    coll_tr = set(objects_of(jsonl("assets_r1_collision_train_part-000000.tar.zst.files.jsonl"))[0]) | \
        set(objects_of(jsonl("assets_r1_collision_train_part-000001.tar.zst.files.jsonl"))[0])
    coll_te = set(objects_of(jsonl("assets_r1_collision_test_part-000000.tar.zst.files.jsonl"))[0])
    for split, coll in (("train", coll_tr), ("test", coll_te)):
        rows = jsonl(f"std_1.0.0_grasp_seeds_{split}_part-000000.tar.zst.files.jsonl")
        ids = {d["archive_path"].removesuffix(".npy") for d in rows}
        sizes = [d["bytes"] for d in rows]
        out[split] = dict(seed_files=len(rows), tiny_le_200B=sum(s <= 200 for s in sizes), median_bytes=statistics.median(sizes),
                          in_collision_assets=len(ids & coll), seed_without_collision=len(ids - coll), collision_without_seed=len(coll - ids))
    return out


def v15():
    rows = jsonl("assets_r1_supports_part-000000.tar.zst.files.jsonl")
    names = sorted({d["archive_path"].split("/")[0] for d in rows})
    return dict(support_objects=len(names), names=names, paper_library=dict(tables=244, boxes=79, shelves=21))


def v16():
    groups = collections.Counter()
    sizes = []
    for i in range(4):
        for d in jsonl(f"ann_test_{i}.jsonl"):
            p = d["archive_path"].split("/")
            if len(p) == 2 and p[1].startswith("scene_") and p[1].endswith(".npy"):
                groups[p[0]] += 1
                sizes.append(d["bytes"])
    a = np.array(sizes)
    return dict(test_scene_files=int(a.size), groups=dict(sorted(groups.items())),
                bytes_percentiles={str(q): float(np.percentile(a, q)) for q in (5, 25, 50, 75, 95)},
                under_4KB=int((a < 4000).sum()), under_4KB_pct=float(100 * (a < 4000).mean()),
                table2_Dstd=dict(seen_K=62, unseen_K=163, test_K=225))


def v17():
    tree = json.loads((HF / "tree_std_1.0.0_train_annotations.json").read_text(encoding="utf-8")) if (HF / "tree_std_1.0.0_train_annotations.json").exists() else None
    if tree is None:
        with urllib.request.urlopen(f"https://huggingface.co/api/datasets/willfny/OmniDex/tree/{SNAPSHOT}/std/1.0.0/train/annotations", timeout=60) as r:
            tree = json.loads(r.read())
    parts = [(e["path"], e["size"]) for e in tree if e["path"].endswith(".files.jsonl")]
    rows, groups = [], set()
    for path, size in parts:
        n = Path(path).name.split(".")[0]
        h = fetch(f"rng/{n}_head", path, (0, 1200)).read_text(encoding="utf-8", errors="ignore")
        t = fetch(f"rng/{n}_tail", path, (size - 1200, size - 1)).read_text(encoding="utf-8", errors="ignore")
        a = re.findall(r'"archive_path": "([^"]+)"', h)
        b = re.findall(r'"archive_path": "([^"]+)"', t)
        first, last = (a[0] if a else None), (b[-1] if b else None)
        rows.append(dict(part=n, index_MB=size / 1e6, first=first, last=last))
        for x in (first, last):
            if x:
                groups.add(x.split("/")[0])
    total_mb = sum(s for _, s in parts) / 1e6
    mean_line = (HF / "ann_train_0.jsonl")
    est = None
    if mean_line.exists():
        n0 = sum(1 for _ in open(mean_line, encoding="utf-8"))
        est = total_mb * 1e6 / (mean_line.stat().st_size / n0)
    # 묶음 번호의 빈 곳과, 빈 번호 양옆 묶음이 같은 그룹이면 그 사이의 장면 번호 구간
    nums = sorted(int(r["part"].split("-")[1]) for r in rows)
    missing = [k for k in range(nums[0], nums[-1] + 1) if k not in nums]
    by_num = {int(r["part"].split("-")[1]): r for r in rows}
    gaps = []
    for k in missing:
        prev, nxt = by_num.get(k - 1), by_num.get(k + 1)
        if prev and nxt and prev["last"] and nxt["first"]:
            g0, s0 = prev["last"].split("/")[0], int(re.findall(r"\d+", prev["last"].split("/")[1])[0])
            g1, s1 = nxt["first"].split("/")[0], int(re.findall(r"\d+", nxt["first"].split("/")[1])[0])
            gaps.append(dict(missing_part=f"part-{k:06d}", before=prev["last"], after=nxt["first"],
                             same_group=g0 == g1, scene_numbers_between=(s1 - s0 - 1) if g0 == g1 else None))
    return dict(index_files=len(parts), index_total_MB=total_mb, groups_seen=sorted(groups), parts=rows,
                part_numbers_range=[nums[0], nums[-1]], missing_part_numbers=missing, missing_part_gaps=gaps,
                est_train_files_from_mean_line_length=est,
                note="학습 정답 파일 목록 전체(약 772 MB)는 받지 않았다. 처음·끝 줄로 그룹과 번호 범위만 보았다. 줄 길이 평균으로 낸 파일 수는 추정")


def v18():
    rows = jsonl("obs_test_0.jsonl")
    scenes = {"/".join(d["archive_path"].split("/")[:2]) for d in rows}
    nbytes = sum(d["bytes"] for d in rows)
    rel = json.loads(fetch("std_1.0.0_release.json", FILES["std_1.0.0_release.json"]).read_text(encoding="utf-8"))
    tot = collections.Counter()
    for s in rel["shards"]:
        tot[s["component"]] += s["bytes"]
    per_scene = nbytes / len(scenes)
    files_per_scene = collections.Counter()
    for d in rows:
        p = d["archive_path"].split("/")
        files_per_scene[p[-2] if p[-2] in ("rgb", "depth_gt", "label_gt") else p[-1]] += 1
    return dict(scenes_in_first_test_archive=len(scenes), MB_per_scene=per_scene / 1e6,
                files_per_scene={k: v / len(scenes) for k, v in files_per_scene.items()},
                est_test_scenes=tot["observations_test"] / per_scene, est_train_scenes=tot["observations_train"] / per_scene,
                table2_Dstd=dict(train_K=919, seen_K=62, train_plus_seen_K=981, unseen_K=163),
                note="추정. 관측 묶음마다 장면 크기가 같다고 둠")


def main():
    res = dict(source=f"{REPO} @ {SNAPSHOT}", V12_scope=v12(), V13_objects=v13(), V14_seeds=v14(), V15_supports=v15(), V16_test_annotations=v16(),
               V17_train_annotations=v17(), V18_observations=v18())
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in ("V12_scope", "V13_objects", "V14_seeds", "V15_supports", "V16_test_annotations", "V18_observations"):
        print(k, json.dumps(res[k], ensure_ascii=False)[:900])
    t17 = res["V17_train_annotations"]
    print("V17", t17["index_files"], round(t17["index_total_MB"]), t17["groups_seen"], t17["est_train_files_from_mean_line_length"])


if __name__ == "__main__":
    main()
