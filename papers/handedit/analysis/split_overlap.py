"""HandEdit Hugging Face 저장소의 파일 이름만으로 학습·시험 분할의 겹침을 센다.

데이터(tar 조각)는 받지 않는다. Hugging Face 파일 목록 API(tree)의 경로와 크기만 쓴다.
목록은 .scratch/ 아래에 캐시한다(.scratch는 gitignore). 캐시가 없으면 API로 다시 받는다.

출력: analysis/split_overlap_results.json
"""
from __future__ import annotations

import collections
import json
import os
import re
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SCRATCH = os.path.join(ROOT, ".scratch")
API = "https://huggingface.co/api/datasets/HandEdit/HandEdit/tree/main/"
HF_SHA_NOTE = "dataset sha 64cdc95524c1b063d0a29d6b51452523068f72a8 (lastModified 2026-09-12)"


def _ls(path: str, recursive: bool = True) -> list[dict]:
    out, url = [], API + path + ("?recursive=true" if recursive else "")
    while url:
        for _ in range(6):
            try:
                resp = urllib.request.urlopen(url, timeout=90)
                break
            except Exception as exc:  # 네트워크가 잠깐 끊기면 다시 시도
                err = exc
                time.sleep(8)
        else:
            raise err
        out += json.load(resp)
        link, url = resp.headers.get("Link", ""), None
        if 'rel="next"' in link:
            url = link.split(";")[0].strip("<> ")
    return out


def load_lists() -> tuple[dict, list]:
    p1 = os.path.join(SCRATCH, "hf_shard_names.json")
    p2 = os.path.join(SCRATCH, "hf_egodex_train_paths.json")
    if os.path.exists(p1) and os.path.exists(p2):
        return json.load(open(p1)), json.load(open(p2))
    names: dict = {}
    for top in ["test/Hand/sequence_shards", "test/Hand-Arm/sequence_shards",
                "train/Hand-Arm/sequence_shards", "train/Hand/sequence_shards"]:
        names[top] = {}
        for d in [x["path"] for x in _ls(top, False) if x["type"] == "directory"]:
            if d.endswith("/egodex"):
                continue
            files = [x for x in _ls(d) if x["type"] == "file"]
            names[top][d.split("/")[-1]] = [[x["path"].split("/")[-1], x.get("size", 0)] for x in files]
    eg = [[x["path"].split("egodex/", 1)[1], x.get("size", 0)]
          for x in _ls("train/Hand/sequence_shards/egodex") if x["type"] == "file"]
    names["train/Hand/sequence_shards"]["egodex"] = [[p.split("/")[-1], s] for p, s in eg]
    os.makedirs(SCRATCH, exist_ok=True)
    json.dump(names, open(p1, "w"))
    json.dump(eg, open(p2, "w"))
    return names, eg


RE_HOI4D = re.compile(r"(ZY\d+)_+H(\d+)_+C(\d+)_+N(\d+)_+S(\d+)_+s(\d+)_+T(\d+)")
RE_HOCAP = re.compile(r"subject_(\d+)_+(\d{8})_(\d{6})")
RE_ARCTIC = re.compile(r"__(s\d\d)__([a-z]+_(?:use|grab)_\d\d(?:_retake)?)_view(\d)")
RE_OAK = re.compile(r"scene_(\d+)__([AO]\d+)\+\+seq__([0-9a-f]+)__([\d-]+)")
RE_EMB = re.compile(r"(?:^|___)\d{6}__([a-z0-9]+(?:_[a-z0-9]+)?)__")
RE_EGO_TEST = re.compile(r"^(part\d|extra)___(.+)___(\d+)\.tar$")


def parse(name: str) -> tuple[str, dict] | None:
    m = RE_HOI4D.search(name)
    if m:
        zy, h, c, n, s, lay, t = m.groups()
        return "HOI4D", {"seq": f"{zy}_H{h}_C{c}_N{n}_S{s}_s{lay}_T{t}", "object": f"C{c}_N{n}",
                         "room": f"S{s}", "category": f"C{c}"}
    m = RE_HOCAP.search(name)
    if m:
        sub, day, tm = m.groups()
        return "HO-Cap", {"seq": f"subject_{sub}_{day}_{tm}", "subject": f"subject_{sub}"}
    m = RE_ARCTIC.search(name)
    if m:
        sub, seq, view = m.groups()
        return "ARCTIC", {"seq": f"{sub}/{seq}", "subject": sub, "object": seq.split("_")[0]}
    m = RE_OAK.search(name)
    if m:
        scene, prim, h, ts = m.groups()
        return "OakInk2", {"seq": f"scene_{scene}/{h}/{ts}", "scene": f"scene_{scene}"}
    m = RE_EGO_TEST.match(name)
    if m:
        part, task, idx = m.groups()
        return "EgoDex", {"seq": f"{part}/{task}/{idx}", "task": task}
    return None


def main() -> None:
    names, egodex_train = load_lists()
    sizes = {}
    for top, d in names.items():
        for emb, files in d.items():
            sizes[f"{top}/{emb}"] = {"files": len(files), "GB": round(sum(s for _, s in files) / 1e9, 2)}
    # 분할별로 (출처, 키) 집합을 만든다
    split_rows: dict[str, list[tuple[str, dict, str]]] = collections.defaultdict(list)
    unparsed = collections.Counter()
    for top, d in names.items():
        split = top.split("/")[0] + "/" + top.split("/")[1]
        for emb, files in d.items():
            if top.startswith("train/Hand/") and emb == "egodex":
                continue
            for fname, _ in files:
                r = parse(fname)
                if r is None:
                    unparsed[split] += 1
                    continue
                m = RE_EMB.search(fname)
                split_rows[split].append((r[0], r[1], m.group(1) if m else emb))
    for path, _ in egodex_train:
        emb, part, task, idx = path.split("/")
        split_rows["train/Hand"].append(("EgoDex", {"seq": f"{part}/{task}/{idx[:-4]}", "task": task}, emb))

    def keyset(split: str, src: str, field: str) -> set:
        return {k[field] for s, k, _ in split_rows[split] if s == src and field in k}

    out: dict = {"note": HF_SHA_NOTE, "sizes": sizes, "unparsed": dict(unparsed)}
    comp = {}
    for split in sorted(split_rows):
        c = collections.Counter(s for s, _, _ in split_rows[split])
        comp[split] = {"shards_by_source": dict(c),
                       "distinct_seq_by_source": {src: len(keyset(split, src, "seq")) for src in c}}
    out["composition"] = comp

    overlap = {}
    fields = {"HOI4D": ["seq", "object", "room"], "HO-Cap": ["seq", "subject"], "ARCTIC": ["seq", "subject", "object"],
              "OakInk2": ["seq", "scene"], "EgoDex": ["seq", "task"]}
    for test_split, train_split in [("test/Hand", "train/Hand"), ("test/Hand-Arm", "train/Hand-Arm"),
                                    ("test/Hand-Arm", "train/Hand")]:
        o = {}
        for src, fl in fields.items():
            te_all = keyset(test_split, src, "seq")
            if not te_all:
                continue
            o[src] = {}
            for f in fl:
                te, tr = keyset(test_split, src, f), keyset(train_split, src, f)
                inter = te & tr
                o[src][f] = {"test": len(te), "train": len(tr), "shared": len(inter),
                             "test_share_pct": round(100 * len(inter) / len(te), 1) if te else None,
                             "examples": sorted(inter)[:5]}
        overlap[f"{test_split} vs {train_split}"] = o
    out["overlap"] = overlap

    # 같은 원천 시퀀스가 같은 몸체로 학습·시험 양쪽에 있는지
    def emb_norm(e: str) -> str:
        e = e.lower().replace("schunk_svh", "svh").replace("schunk_hand", "svh").replace("orcahand", "orca")
        e = e.split("_")[0]
        return {"brainco": "revo2", "schunk": "svh"}.get(e, e)

    same_pair = {}
    for test_split, train_split in [("test/Hand", "train/Hand"), ("test/Hand-Arm", "train/Hand-Arm")]:
        te = {(s, k["seq"], emb_norm(e)) for s, k, e in split_rows[test_split]}
        tr = {(s, k["seq"], emb_norm(e)) for s, k, e in split_rows[train_split]}
        same_pair[f"{test_split} vs {train_split}"] = {"test_pairs": len(te), "shared_pairs": len(te & tr),
                                                      "examples": sorted(te & tr)[:5]}
    out["same_sequence_same_embodiment"] = same_pair
    out["test_embodiment_dirs"] = {t: sorted(names[t].keys()) for t in names if t.startswith("test")}
    out["train_embodiment_dirs"] = {t: sorted(names[t].keys()) for t in names if t.startswith("train")}
    out["train_egodex_embodiments"] = sorted({p.split("/")[0] for p, _ in egodex_train})
    # 분할을 합친 원천 시퀀스 수와, 시퀀스당 조각(= 몸체) 수
    union = collections.defaultdict(set)
    shard_n = collections.Counter()
    for split, rows_ in split_rows.items():
        for src, k, _ in rows_:
            union[src].add(k["seq"])
            shard_n[src] += 1
    out["union_by_source"] = {src: {"distinct_seq": len(v), "shards": shard_n[src],
                                    "shards_per_seq": round(shard_n[src] / len(v), 2)} for src, v in union.items()}
    n_seq = sum(len(v) for v in union.values())
    n_sh = sum(shard_n.values())
    out["union_total"] = {"distinct_seq": n_seq, "shards": n_sh, "shards_per_seq": round(n_sh / n_seq, 2)}
    total = sum(v["GB"] for v in sizes.values())
    out["bytes_per_instance_if_200M_KB"] = round(total * 1e9 / 200e6 / 1e3, 1)
    out["mean_shard_MB"] = round(total * 1e9 / n_sh / 1e6, 1)
    out["total_GB"] = round(total, 1)
    json.dump(out, open(os.path.join(HERE, "split_overlap_results.json"), "w"), ensure_ascii=False, indent=1)
    print(json.dumps({k: out[k] for k in ["composition", "overlap", "same_sequence_same_embodiment", "total_GB", "unparsed"]},
                     ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
