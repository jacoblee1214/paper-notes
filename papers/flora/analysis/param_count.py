"""공개 모델 설정으로 파라미터 수·시각 토큰·다운로드 크기를 정적으로 다시 계산한다 (코드·가중치 실행 없음).

입력 값의 출처 (2026-12-17 확인)
  - Qwen/Qwen3.5-9B config.json, revision c202236235762e1c871ad0ccb60c8ee5ba337b9a (Flora-TempSeg의 기반 모델)
  - NVlabs/Flora 커밋 8a75bf46f9181848ba8c022bcef40eb69e3d5a05 의 captioner/config.json, rewarder/config.json,
    tempseg/adapter_config.json, tempseg/batch_utils/vendor/tempseg_fp32_loader.py (텐서 496개, 원소 86,556,672개 단언)
  - Hugging Face API의 safetensors 파라미터 수와 파일 크기 (TempSeg dc50e5e0…, Captioner 95afc201…, Rewarder 0c0e03a6…)
실행: python3 analysis/param_count.py  → analysis/param_count_results.json  (표준 라이브러리만)
"""
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "analysis" / "param_count_results.json"

Q9 = dict(hidden=4096, inter=12288, layers=32, heads=16, kv=4, head_dim=256, lin_k_heads=16, lin_v_heads=32,
          lin_k_dim=128, lin_v_dim=128, full_every=4, gate=True)
Q27 = dict(hidden=5120, inter=17408, layers=64, heads=24, kv=4, head_dim=256, lin_k_heads=16, lin_v_heads=48,
           lin_k_dim=128, lin_v_dim=128, full_every=4, gate=True)
HF = {  # safetensors 파라미터 수(자료형별)와 저장소 전체 크기(GB, 1e9 바이트)
    "Qwen3.5-9B": {"params": {"BF16": 9653100528, "F32": 3840}, "GB": 19.33},
    "Flora-TempSeg": {"params": None, "GB": 0.37, "adapter_GB": 0.35},
    "Flora-Captioner": {"params": {"F32": 27356728560, "U8": 0}, "GB": 109.45},
    "Flora-Rewarder": {"params": {"BF16": 27781417200, "F32": 10752, "U8": 1024}, "GB": 55.59},
}
LORA_R, LORA_ALPHA = 32, 64
LOADER_ASSERT = {"tensors": 496, "elements": 86556672}


def proj_shapes(c, full):
    """LoRA를 거는 선형층의 (입력, 출력) 크기. Qwen3.5 하이브리드: 3층 Gated DeltaNet + 1층 게이트 전체 어텐션."""
    h = c["hidden"]
    mlp = [("gate_proj", h, c["inter"]), ("up_proj", h, c["inter"]), ("down_proj", c["inter"], h)]
    if full:
        q_out = c["heads"] * c["head_dim"] * (2 if c["gate"] else 1)
        att = [("q_proj", h, q_out), ("k_proj", h, c["kv"] * c["head_dim"]), ("v_proj", h, c["kv"] * c["head_dim"]),
               ("o_proj", c["heads"] * c["head_dim"], h)]
    else:
        kd, vd = c["lin_k_heads"] * c["lin_k_dim"], c["lin_v_heads"] * c["lin_v_dim"]
        att = [("in_proj_qkv", h, 2 * kd + vd), ("in_proj_z", h, vd), ("in_proj_b", h, c["lin_v_heads"]),
               ("in_proj_a", h, c["lin_v_heads"]), ("out_proj", vd, h)]
    return att + mlp


def lora_count(c, r):
    tensors = elements = 0
    per_kind = {}
    for i in range(c["layers"]):
        full = (i + 1) % c["full_every"] == 0
        n = sum(r * (a + b) for _, a, b in proj_shapes(c, full))
        per_kind.setdefault("full" if full else "linear", n)
        tensors += 2 * len(proj_shapes(c, full))
        elements += n
    return tensors, elements, per_kind


def mtp_layer_params(c):
    """MTP 1층: [임베딩·은닉 RMSNorm 2개] → fc(2h→h) → 게이트 전체 어텐션 디코더 층 1개 → 마지막 RMSNorm."""
    h = c["hidden"]
    att = sum(a * b for _, a, b in proj_shapes(c, True)[:4]) + 2 * c["head_dim"]  # q_norm, k_norm
    mlp = 3 * h * c["inter"]
    norms = 5 * h  # pre_fc_norm_embedding, pre_fc_norm_hidden, input_layernorm, post_attention_layernorm, norm
    return 2 * h * h + att + mlp + norms


def visual_tokens(width, height, frames, patch=16, merge=2, tpatch=2):
    per_pair = (width // (patch * merge)) * (height // (patch * merge))
    return per_pair, per_pair * math.ceil(frames / tpatch)


def main():
    t, e, per = lora_count(Q9, LORA_R)
    rew_total = HF["Flora-Rewarder"]["params"]["BF16"] + HF["Flora-Rewarder"]["params"]["F32"]
    cap_total = HF["Flora-Captioner"]["params"]["F32"]
    lin_layers27 = Q27["layers"] - Q27["layers"] // Q27["full_every"]
    gdn_fp32 = lin_layers27 * (2 * Q27["lin_v_heads"] + Q27["lin_v_dim"])  # A_log, dt_bias, 게이트 RMSNorm 가중치
    mosaics = {"768x576 (4시점, 64프레임)": visual_tokens(768, 576, 64), "1152x288 (3시점, 64프레임)": visual_tokens(1152, 288, 64),
               "최대 (14,336 상한)": (14336 // 32, 14336)}
    tempseg_dl = HF["Qwen3.5-9B"]["GB"] + HF["Flora-TempSeg"]["GB"]
    res = {
        "lora": {"rank": LORA_R, "alpha": LORA_ALPHA, "tensors": t, "elements": e, "per_layer": per,
                 "loader_assert": LOADER_ASSERT, "match": (t, e) == (LOADER_ASSERT["tensors"], LOADER_ASSERT["elements"]),
                 "fp32_MB": round(e * 4 / 1e6, 1), "share_of_base_percent": round(100 * e / sum(HF["Qwen3.5-9B"]["params"].values()), 3)},
        "mtp": {"computed_one_layer": mtp_layer_params(Q27), "rewarder_minus_captioner": rew_total - cap_total,
                "match": mtp_layer_params(Q27) == rew_total - cap_total,
                "note": "Rewarder는 BF16+F32 합(U8 1,024개 제외), Captioner는 F32 전체. config의 mtp_num_hidden_layers는 1과 0"},
        "rewarder_fp32_elements": {"computed_gdn": gdn_fp32, "hf_reported": HF["Flora-Rewarder"]["params"]["F32"],
                                   "match": gdn_fp32 == HF["Flora-Rewarder"]["params"]["F32"]},
        "visual_tokens": {k: {"per_frame_pair": v[0], "clip": v[1]} for k, v in mosaics.items()},
        "cell_pixels_384x288": 384 * 288,
        "downloads_GB": {"TempSeg 경로 (Qwen3.5-9B + 어댑터)": round(tempseg_dl, 2), "Captioner (F32)": HF["Flora-Captioner"]["GB"],
                         "Captioner를 BF16으로 저장했을 때 (추정)": round(cap_total * 2 / 1e9, 1),
                         "주석 파이프라인 합 (README '약 130 GB')": round(tempseg_dl + HF["Flora-Captioner"]["GB"], 1),
                         "Rewarder (README '56 GB')": HF["Flora-Rewarder"]["GB"]},
        "bf16_weight_GiB": {"9B": round(sum(HF["Qwen3.5-9B"]["params"].values()) * 2 / 2**30, 1),
                            "27B (Rewarder)": round(rew_total * 2 / 2**30, 1)},
        "this_mac": {"memory_GiB": 24, "cuda": False},
    }
    OUT.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
