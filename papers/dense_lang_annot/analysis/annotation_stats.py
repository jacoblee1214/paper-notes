"""공개 주석 표본의 글자 수준 통계 (DeMiAn MolmoBot 주석, Hugging Face PEARLS-Lab/DeMiAn_data, CC BY 4.0).

받은 파일: molmobot-captions/FrankaPickAndPlaceColorOmniCamConfig.jsonl (45.1 MB, 23,185 궤적, revision 3b70fe1a),
           molmobot-captions/prompts.json, manifest.json, README.md  ->  data/molmobot-captions/ (gitignore)
다시 받기:
  B=https://huggingface.co/datasets/PEARLS-Lab/DeMiAn_data/resolve/3b70fe1aa36bf087109b774a3281f28fd2cd501b/molmobot-captions
  curl -L -o data/molmobot-captions/FrankaPickAndPlaceColorOmniCamConfig.jsonl $B/FrankaPickAndPlaceColorOmniCamConfig.jsonl

영상은 받지 않았으므로 환각(영상과 다른 서술)은 잴 수 없습니다. 여기서는 글만으로 잴 수 있는 것을 셉니다.
  S1 측면별 길이(단어, 문장)와 프롬프트 문장 상한 준수, 본문 3절의 "두 문장 상한" 기준 비율
  S2 정확히 같은 문장의 중복 비율
  S3 arm_pose(agent_arm_state)에 동작 동사가 들어간 비율 (프롬프트는 "동작은 서술하지 말 것")
  S4 과제 문장의 색 단어가 physical_motion(current_action) 주석에 모두 들어간 비율, 과제에 없는 색 단어가 나온 비율
  S5 reasoning(reasoning-short)이 성공·완료를 단정하는 비율
실행: python3 analysis/annotation_stats.py   (표준 라이브러리, 약 3초)
"""
import json
import re
import statistics as st
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
D = ROOT / "data" / "molmobot-captions"
F = D / "FrankaPickAndPlaceColorOmniCamConfig.jsonl"
if not F.exists():
    raise SystemExit(f"{F} 이 없습니다. 위 docstring의 curl로 받으세요.")

prompts = json.loads((D / "prompts.json").read_text(encoding="utf-8"))["prompts"]
ASPECT = {"current_action": "physical_motion", "environment-simple": "scene_composition",
          "agent_arm_state": "arm_pose", "reasoning-short": "reasoning"}
CAP = {}
for k in ASPECT:
    m = re.search(r"under (\d+) sentences", prompts[k]["constraint"])
    CAP[k] = int(m.group(1)) if m else None

SENT = re.compile(r"[^.!?]+[.!?]+(?=\s|$)")
WORD = re.compile(r"[A-Za-z']+")
MOTION = re.compile(r"\b(reach|grasp|lift|lower|mov|plac|retract|pick|put|carr|releas|descend|extend|rotat|push|pull|drop|grab)\w*\b", re.I)
COLORS = ["red", "blue", "green", "yellow", "white", "black", "orange", "purple", "pink", "brown", "gray", "grey",
          "silver", "gold", "beige", "tan", "teal", "cyan", "magenta", "violet", "maroon", "navy"]
COLOR_RE = re.compile(r"\b(" + "|".join(COLORS) + r")\b", re.I)
SUCCESS = re.compile(r"\b(success\w*|complet\w*)\b", re.I)


def n_sent(t):
    s = SENT.findall(t.strip())
    return max(1, len(s)) if t.strip() else 0


recs = [json.loads(l) for l in F.open(encoding="utf-8")]
out = {"file": F.name, "n_records": len(recs), "revision": "3b70fe1aa36bf087109b774a3281f28fd2cd501b",
       "caps_from_prompts_json": CAP, "aspects": {}}
for k, name in ASPECT.items():
    txt = [r["captions"].get(k, "") for r in recs]
    ns = [n_sent(t) for t in txt]
    nw = [len(WORD.findall(t)) for t in txt]
    dup = Counter(txt)
    a = {"paper_name": name, "words_mean": round(st.mean(nw), 1), "words_median": st.median(nw),
         "words_p95": sorted(nw)[int(0.95 * len(nw))], "sent_hist": dict(sorted(Counter(min(s, 8) for s in ns).items())),
         "frac_le2_sentences": round(sum(s <= 2 for s in ns) / len(ns), 4),
         "cap_under": CAP[k], "frac_strictly_under_cap": round(sum(s < CAP[k] for s in ns) / len(ns), 4),
         "frac_le_cap": round(sum(s <= CAP[k] for s in ns) / len(ns), 4),
         "frac_exact_duplicate": round(sum(c for c in dup.values() if c > 1) / len(txt), 4),
         "n_distinct": len(dup), "empty": sum(1 for t in txt if not t.strip())}
    out["aspects"][k] = a

# S3
arm = [r["captions"]["agent_arm_state"] for r in recs]
out["S3_arm_pose_with_motion_verb"] = round(sum(bool(MOTION.search(t)) for t in arm) / len(arm), 4)
out["S3_arm_pose_motion_verbs_top"] = Counter(m.group(1).lower() for t in arm for m in MOTION.finditer(t)).most_common(8)

# S4
all_in, extra, has_color = 0, 0, 0
for r in recs:
    tc = {c.lower().replace("grey", "gray") for c in COLOR_RE.findall(r["task_description"])}
    if not tc:
        continue
    has_color += 1
    cc = {c.lower().replace("grey", "gray") for c in COLOR_RE.findall(r["captions"]["current_action"])}
    all_in += tc <= cc
    extra += bool(cc - tc)
out["S4_color"] = {"tasks_with_color_word": has_color, "frac_all_task_colors_in_physical_motion": round(all_in / has_color, 4),
                   "frac_extra_color_in_physical_motion": round(extra / has_color, 4)}

# S5
rs = [r["captions"]["reasoning-short"] for r in recs]
out["S5_reasoning_asserts_success_or_completion"] = round(sum(bool(SUCCESS.search(t)) for t in rs) / len(rs), 4)
out["task_types"] = dict(Counter(r["task_type"] for r in recs))
out["houses"] = len({r["house"] for r in recs})

(ROOT / "analysis" / "annotation_stats_results.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps(out, ensure_ascii=False, indent=1))
