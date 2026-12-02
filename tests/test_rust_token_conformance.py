"""Rust tokenizer ↔ Python encoder 一致性回归测试。

背景：自对弈/推理现在由 Rust 生成 token（`libriichi.rinshan_encode_debug` 走
同一份 `state/rinshan_tokens.rs` 代码），训练数据却由 Python `GameEncoder` 从
Annotation 编码。两套编码器必须逐 token 一致，否则会出现「训练/推理输入分布
不同」的隐性 bug。

测试做法：取一局真实天凤牌谱，对每个座位：
  1. Python: MjaiSimulator 解析 → Annotation → GameEncoder
  2. Rust  : libriichi.rinshan_encode_debug(events, seat)
比较每个决策点的 tokens / pad_mask / candidate_mask / belief / candidates。

需要：已安装支持 token 协议的 libriichi（含 `rinshan_encode_debug`）+
一份真实天凤 mjai JSONL 样本（环境变量 `RINSHAN_RAW_SAMPLE` 指定路径）。
任一缺失时 skip（CI/新机器不阻塞）。
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest

import os

pytest.importorskip("libriichi")
pytest.importorskip("orjson")

RAW_SAMPLE = Path(os.environ.get("RINSHAN_RAW_SAMPLE", ""))
GAME_ID = os.environ.get("RINSHAN_RAW_GAME_ID", "2024042100gm-00a9-0000-5add9377")

pytestmark = pytest.mark.skipif(
    not hasattr(__import__("libriichi"), "rinshan_encode_debug"),
    reason="installed libriichi does not expose the Rinshan token protocol",
)
pytestmark = pytest.mark.skipif(
    not os.environ.get("RINSHAN_RAW_SAMPLE") or not RAW_SAMPLE.is_file(),
    reason="RINSHAN_RAW_SAMPLE is not set or the sample file does not exist",
)


def _load_game():
    with RAW_SAMPLE.open(encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("log_id") == GAME_ID:
                return d["events"]
    pytest.skip(f"game {GAME_ID} not found in sample")


def _normalize_events(events):
    """Rinshan mjai → libriichi mjai 事件（仅测试用）。"""
    from rinshan.self_play.libriichi_agent import _convert_pai_fields_for_lr

    out = []
    for e in events:
        e2 = _convert_pai_fields_for_lr(e)
        t = e2.get("type")
        if t == "ryuukyoku":
            e2["type"] = "ryukyoku"
        if t == "kakan":
            cons = list(e2.get("consumed") or [])
            while len(cons) < 3:
                cons.append(e2.get("pai"))
            e2["consumed"] = cons
        if t in ("hora", "ryuukyoku"):
            for k in ("scores", "tenpai_hands", "is_tsumo", "final_scores", "final_pts", "pai"):
                e2.pop(k, None)
        out.append(e2)
    return out


def test_rust_tokenizer_matches_python_encoder():
    import libriichi
    from rinshan.data.encoder import GameEncoder
    from rinshan.engine.simulator import MjaiSimulator

    events = _load_game()
    encoder = GameEncoder()
    # 注意：必须**先**解析 raw events，再做 libriichi 转换。转换函数对无需翻译
    # 的事件返回原 dict，后续 pop(scores/tenpai_hands) 会原地修改 raw events，
    # 导致 MjaiSimulator 丢失九种九牌识别所需的 tenpai_hands 字段。
    all_anns = MjaiSimulator().parse_game(events, game_id=GAME_ID)
    lr_events = _normalize_events(events)

    for seat in range(4):
        anns = [a for a in all_anns if a.player_id == seat]
        py = []
        for a in anns:
            enc = encoder.encode(a)
            py.append(
                {
                    "tokens": enc["tokens"].tolist(),
                    "candidate_mask": enc["candidate_mask"].int().tolist(),
                    "pad_mask": enc["pad_mask"].int().tolist(),
                    "belief_tokens": enc["belief_tokens"].tolist(),
                    "belief_pad_mask": enc["belief_pad_mask"].int().tolist(),
                    "candidates": list(a.action_candidates),
                }
            )
        rs = json.loads(
            libriichi.rinshan_encode_debug(json.dumps(lr_events), seat)
        )
        assert len(py) == len(rs), (
            f"seat {seat}: decision count mismatch python={len(py)} rust={len(rs)}"
        )
        for i, (p, r) in enumerate(zip(py, rs)):
            assert p["tokens"] == r["tokens"], f"seat {seat} decision {i}: tokens differ"
            assert p["candidate_mask"] == r["candidate_mask"]
            assert p["pad_mask"] == r["pad_mask"]
            assert p["belief_tokens"] == r["belief_tokens"], (
                f"seat {seat} decision {i}: belief differ"
            )
            assert p["belief_pad_mask"] == r["belief_pad_mask"]
            assert p["candidates"] == r["candidates"], (
                f"seat {seat} decision {i}: candidates differ "
                f"python={p['candidates']} rust={r['candidates']}"
            )


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(pytest.main([__file__, "-v"]))
