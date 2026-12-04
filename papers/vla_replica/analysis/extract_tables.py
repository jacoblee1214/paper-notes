#!/usr/bin/env python3
"""논문 부록 G의 장면별 이진 결과(표 G.1-G.9)를 paper/paper.txt에서 읽어 JSON으로 저장.

입력: paper/paper.txt (arXiv:2605.20774v2, pdftotext -layout)
출력: analysis/paper_tables.json
  - orig[policy][split][task] = [장면 5개 x 라운드 3개의 이진값] (결측은 None)
  - repro[policy][split][task] = [장면 5개의 이진값] (결측은 None)
  - overall[policy][split] = {runs: [라운드1, 라운드2, 라운드3], avg: 보고된 평균}
  - avg_reported[policy][split][task] = 부록 표의 Avg. 열 값
  - main4[...], main5[...] = 본문 표 4, 5의 평균·표준편차 (표 4/5 텍스트에서 읽음)
실행: python3 analysis/extract_tables.py
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
TXT = os.path.join(HERE, "..", "paper", "paper.txt")

NAMES = ["Bread on Plate", "Bowl on Coaster", "Stack Block", "Fold Towel", "Open Oven",
         "Erase Whiteboard", "Pepper N Times", "Lift Bowl N Times", "Press Button N Times",
         "N Blocks into Box"]
POLICY_BY_TABLE = {"G.1": "ACT", "G.2": "pi0", "G.3": "pi0.5", "G.4": "SmolVLA",
                   "G.5": "DiT-D", "G.6": "DiT-F", "G.7": "X-VLA", "G.8": "MolmoAct2",
                   "G.9": "GR00T"}
ALIAS_MAIN = {"ACT": "ACT", "DiT-D": "DiT-D", "DiT-F": "DiT-F", "SmolVLA": "SmolVLA",
              "X-VLA": "X-VLA", "pi0": "pi0", "pi0.5": "pi0.5", "MolmoAct2": "MolmoAct2",
              "GR00T": "GR00T"}
POLICIES = ["ACT", "DiT-D", "DiT-F", "SmolVLA", "X-VLA", "pi0", "pi0.5", "MolmoAct2", "GR00T"]
# 본문 표 4/5의 행 이름(표 순서: 본문 과제 번호)
MAIN_TASKS_ID = ["Bread on Plate", "Bowl on Coaster", "Stack Block", "N Blocks into Box",
                 "Fold Towel", "Open Oven", "Erase Whiteboard", "Pepper N Times",
                 "Lift Bowl N Times", "Press Button N Times"]
MAIN_TASKS_OOD = ["Bread on Plate", "Bowl on Coaster", "Stack Block", "N Blocks into Box",
                  "Fold Towel", "Pepper N Times", "Lift Bowl N Times", "Press Button N Times"]


def bits(tok):
    return [int(c) if c in "01" else None for c in tok]


def parse_line(line):
    """한 줄에서 (이름, 토큰5, avg) 조각 목록을 돌려준다."""
    pos = []
    for n in NAMES:
        for m in re.finditer(re.escape(n), line):
            pos.append((m.start(), n))
    pos.sort()
    out = []
    for i, (s, n) in enumerate(pos):
        e = pos[i + 1][0] if i + 1 < len(pos) else len(line)
        seg = line[s + len(n):e].split()
        toks = [t for t in seg]
        out.append((n, toks))
    return out


def parse_v1():
    """v1(paper_v1.txt)의 부록 G 표: 장면별 단일 시행 이진값(5 장면) 읽기."""
    lines = open(os.path.join(HERE, "..", "paper", "paper_v1.txt"), encoding="utf-8").read().split("\n")
    start = next(i for i, l in enumerate(lines) if "Table G.1:" in l)
    end = next(i for i, l in enumerate(lines) if re.match(r"^H\s+License", l))
    out = {}
    cur = None
    seen_orig = {}
    for l in lines[start:end]:
        m = re.search(r"Table (G\.\d):", l)
        if m:
            cur = POLICY_BY_TABLE[m.group(1)]
            out[cur] = {"orig": {}, "repro": {}}
            seen_orig = {}
            continue
        if cur is None:
            continue
        for k, (n, toks) in enumerate(parse_line(l)):
            if len(toks) < 6:
                continue
            vals = [bits(t)[0] for t in toks[:5]]
            if all(v is None for v in vals):
                continue
            key = "ID" if k == 0 else "OOD"
            if (key, n) in seen_orig:
                out[cur]["repro"].setdefault(key, {})[n] = vals
            else:
                seen_orig[(key, n)] = True
                out[cur]["orig"].setdefault(key, {})[n] = vals
    return out


def main():
    lines = open(TXT, encoding="utf-8").read().split("\n")
    start = next(i for i, l in enumerate(lines) if "Table G.1:" in l)
    end = next(i for i, l in enumerate(lines) if re.match(r"^H\s+License", l))
    orig, repro, overall, avg_rep = {}, {}, {}, {}
    cur = None
    block_seen = {}
    for l in lines[start:end]:
        m = re.search(r"Table (G\.\d):", l)
        if m:
            cur = POLICY_BY_TABLE[m.group(1)]
            for d in (orig, repro, overall, avg_rep):
                d.setdefault(cur, {})
            continue
        if cur is None:
            continue
        mr = re.search(r"Run 1/2/3:\s*([\d.]+)\s*/\s*([\d.]+)\s*/\s*([\d.]+)\s+([\d.]+)"
                       r"(?:.*?Run 1/2/3:\s*([\d.]+)\s*/\s*([\d.]+)\s*/\s*([\d.]+)\s+([\d.]+))?", l)
        if mr:
            g = mr.groups()
            overall[cur]["ID"] = {"runs": [float(x) for x in g[0:3]], "avg": float(g[3])}
            if g[4]:
                overall[cur]["OOD"] = {"runs": [float(x) for x in g[4:7]], "avg": float(g[7])}
            continue
        parts = parse_line(l)
        if not parts:
            # 재현 환경 'Overall' 줄: 평균만 있음
            if l.strip().startswith("Overall"):
                nums = re.findall(r"\d\.\d+", l)
                if len(nums) == 2:
                    overall[cur].setdefault("repro", {})["ID"] = float(nums[0])
                    overall[cur]["repro"]["OOD"] = float(nums[1])
            continue
        for k, (n, toks) in enumerate(parts):
            if len(toks) < 6:
                continue
            sc, av = toks[:5], toks[5]
            if len(sc[0]) == 3:
                target, key = orig, "ID" if k == 0 else "OOD"
                vals = [b for t in sc for b in bits(t)]
                # 결측 행(N/A)은 모두 비트가 None
                if all(v is None for v in vals):
                    continue
                target[cur].setdefault(key, {})[n] = vals
                avg_rep[cur].setdefault(key, {})[n] = float(av)
            else:
                key = "ID" if k == 0 else "OOD"
                vals = [b for t in sc for b in bits(t)]
                if all(v is None for v in vals):
                    continue
                repro[cur].setdefault(key, {})[n] = vals
    # 본문 표 4, 5
    main4, main5 = {}, {}
    for tab, tasks, store in (("Table 4:", MAIN_TASKS_ID, main4), ("Table 5:", MAIN_TASKS_OOD, main5)):
        i0 = next(i for i, l in enumerate(lines) if l.lstrip("\x0c ").startswith(tab))
        rows = []
        for l in lines[i0:i0 + 20]:
            if re.match(r"^\d+\s", l.lstrip("\x0c")) or l.lstrip().startswith("Average"):
                rows.append(l)
        for idx, l in enumerate(rows):
            cells = re.findall(r"(\d\.\d+)\s*±\s*(\d\.\d+)", l)
            assert len(cells) == 9, (l, len(cells))
            name = tasks[idx] if idx < len(tasks) else "Overall"
            for p, (mu, sd) in zip(POLICIES, cells):
                store.setdefault(p, {})[name] = [float(mu), float(sd)]
    v1 = parse_v1()
    json.dump({"v1": v1, "orig": orig, "repro": repro, "overall": overall, "avg_reported": avg_rep,
               "main4": main4, "main5": main5}, open(os.path.join(HERE, "paper_tables.json"), "w"),
              ensure_ascii=False, indent=1)
    for p in orig:
        print(p, {s: len(orig[p].get(s, {})) for s in ("ID", "OOD")},
              {s: len(repro[p].get(s, {})) for s in ("ID", "OOD")})


if __name__ == "__main__":
    main()
