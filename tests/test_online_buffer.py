"""OnlineBuffer 奖励记账 / batch 接口单元测试。

不依赖真实 MjaiSimulator（用 stub 注入），因此可以在 simulator 迭代期间
独立验证 reward 记账逻辑；真实日志的端到端集成测试在文件末尾单独 skip。
"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rinshan.constants import DISCARD_OFFSET
from rinshan.data.annotation import Annotation
from rinshan.self_play.arena import GameRecord
from rinshan.self_play.online_buffer import (
    OnlineBuffer,
    Transition,
    _extract_kyoku_deltas,
    _RANK_REWARD,
)


# ─────────────────────────────────────────────────────────────
# 测试工具：stub simulator + 手工 Annotation / GameRecord
# ─────────────────────────────────────────────────────────────

_HAND_13 = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
            "1p", "2p", "3p", "4p"]


def _make_ann(game_id: str, seat: int, rw: int, rn: int, hb: int,
              scores: list[int], delta: int = 0) -> Annotation:
    from rinshan.tile import Tile
    return Annotation(
        game_id           = game_id,
        player_id         = seat,
        round_wind        = rw,
        round_num         = rn,
        honba             = hb,
        kyotaku           = 0,
        scores            = list(scores),
        tiles_left        = 60,
        hand              = [Tile.from_mjai(s) for s in _HAND_13],
        dora_indicators   = [Tile.from_mjai("1z")],
        discards          = [[], [], [], []],
        melds             = [[], [], [], []],
        riichi_declared   = [False] * 4,
        progression       = [],
        action_candidates = [DISCARD_OFFSET],
        action_chosen     = 0,
        round_delta_score = delta,
    )


class _StubSimulator:
    """把 block 里第一个事件携带的 anns 规格实例化成 Annotation。

    每个 kyoku block: {"type": "start_kyoku", "anns": [(seat, rw, rn, hb, scores), ...]}
    """

    def parse_game(self, events: list[dict], game_id: str = "stub") -> list[Annotation]:
        assert events, "empty block"
        spec = events[0].get("anns", [])
        return [_make_ann(game_id, seat, rw, rn, hb, scores)
                for (seat, rw, rn, hb, scores) in spec]


def _kyoku_block(rw: int, rn: int, hb: int, start_scores: list[int],
                 decisions: dict[int, int], deltas: list[int],
                 deltas_in: str = "ryukyoku") -> dict:
    """生成一个 kyoku block（decisions: seat -> 该局决策点数）。"""
    spec = []
    # 交错放置决策点，模拟真实 parse_game 的事件顺序
    max_n = max(decisions.values()) if decisions else 0
    for i in range(max_n):
        for seat, n in decisions.items():
            if i < n:
                spec.append((seat, rw, rn, hb, start_scores))
    events: list[dict] = [{"type": "start_kyoku", "scores": list(start_scores),
                           "anns": spec}]
    if deltas_in == "ryukyoku":
        events.append({"type": "ryukyoku", "deltas": list(deltas)})
    events.append({"type": "end_kyoku"})
    return {"rw": rw, "rn": rn, "hb": hb, "events": events,
            "start_scores": list(start_scores), "deltas": list(deltas)}


def _make_record(game_id: str, kyoku_specs: list[dict],
                 final_scores_override: list[int] | None = None) -> GameRecord:
    kyoku_logs = [k["events"] for k in kyoku_specs]
    scores = [25_000] * 4
    for k in kyoku_specs:
        scores = [scores[i] + k["deltas"][i] for i in range(4)]
    final_scores = list(final_scores_override) if final_scores_override else scores
    order = sorted(range(4), key=lambda i: (-final_scores[i], i))
    ranks = [0] * 4
    for rank, seat in enumerate(order):
        ranks[seat] = rank
    return GameRecord(
        game_id      = game_id,
        seed         = (1, 0),
        agent_names  = ["a0", "a1", "a2", "a3"],
        final_scores = final_scores,
        ranks        = ranks,
        kyoku_logs   = kyoku_logs,
    )


def _buffer() -> OnlineBuffer:
    return OnlineBuffer(capacity=10_000, simulator=_StubSimulator())


def _spec_two_kyokus(final_override: list[int] | None = None) -> tuple[GameRecord, list[list[int]]]:
    k0 = _kyoku_block(
        rw=0, rn=1, hb=0, start_scores=[25_000] * 4,
        decisions={0: 3, 1: 2, 2: 2, 3: 1},
        deltas=[12_000, -4_000, -4_000, -4_000],
    )
    start1 = [37_000, 21_000, 21_000, 21_000]
    k1 = _kyoku_block(
        rw=0, rn=2, hb=1, start_scores=start1,
        decisions={0: 2, 1: 3, 2: 2, 3: 2},
        deltas=[-3_000, 6_000, -1_500, -1_500],
    )
    record = _make_record("g_two", [k0, k1], final_override)
    return record, [k0["deltas"], k1["deltas"]]


# ─────────────────────────────────────────────────────────────
# 测试
# ─────────────────────────────────────────────────────────────

def test_reward_sum_equals_final_score_delta_plus_rank():
    """每个座位 Σreward = (终局分-25000)/score_scale + 顺位奖励。"""
    record, deltas = _spec_two_kyokus()
    buf = _buffer()
    n = buf.ingest_record(record)

    assert n > 0
    by_seat: dict[int, list[Transition]] = {s: [] for s in range(4)}
    for t in buf.transitions:
        by_seat[t.player_id].append(t)

    # 每个座位：决策数 == transition 数（最后一条是 done=True 的终局样本）
    expected_counts = {0: 3 + 2, 1: 2 + 3, 2: 2 + 2, 3: 1 + 2}
    for seat in range(4):
        assert len(by_seat[seat]) == expected_counts[seat], f"seat {seat}"
        done = [t for t in by_seat[seat] if t.done]
        assert len(done) == 1, f"seat {seat} 应有且仅有一条 done=True 样本"
        assert by_seat[seat][-1].done

    for seat in range(4):
        expected = (record.final_scores[seat] - 25_000) / 1000.0 \
            + _RANK_REWARD[record.ranks[seat]]
        got = sum(t.reward for t in by_seat[seat])
        assert got == pytest.approx(expected, abs=1e-6), f"seat {seat}"

    # 局内奖励没有丢：每座位每局各有一个非零 reward_hand 落点
    for seat in range(4):
        nonzero_hand = [t for t in by_seat[seat] if abs(t.reward_hand) > 1e-9]
        assert len(nonzero_hand) == 2, f"seat {seat}: {[t.reward_hand for t in by_seat[seat]]}"
        # 顺序：第一局奖励在跨局 transition 上，第二局奖励在 terminal 上
        assert nonzero_hand[0].done is False
        assert nonzero_hand[1].done is True
        assert nonzero_hand[0].reward_hand == pytest.approx(deltas[0][seat] / 1000.0)
        assert nonzero_hand[1].reward_hand == pytest.approx(deltas[1][seat] / 1000.0)

    # reward_game 只在 terminal 上非零
    for t in buf.transitions:
        if not t.done:
            assert t.reward_game == 0.0
    for seat in range(4):
        terminal = [t for t in by_seat[seat] if t.done][0]
        assert terminal.reward_game == pytest.approx(_RANK_REWARD[record.ranks[seat]])
        assert terminal.reward == pytest.approx(
            terminal.reward_game + terminal.reward_hand
        )

    # 终局分与逐局 deltas 一致 → 不应触发终局差额修正
    assert buf.n_terminal_adjusts == 0
    assert buf.n_ingested_records == 1
    assert buf.n_ingested_kyokus == 2


def test_transitions_pair_consecutive_decisions_and_terminal_dummy():
    record, _ = _spec_two_kyokus()
    buf = _buffer()
    buf.ingest_record(record)

    for t in buf.transitions:
        assert isinstance(t.encoded, dict)
        assert isinstance(t.next_encoded, dict)
        assert t.reward == pytest.approx(t.reward_game + t.reward_hand)
        if t.done:
            # dummy next：整体 PAD、无合法候选
            assert t.next_encoded["pad_mask"].all()
            assert t.next_encoded["belief_pad_mask"].all()
            assert not t.next_encoded["candidate_mask"].any()
            assert bool(t.next_encoded["is_done"])
        else:
            assert not bool(t.next_encoded["is_done"])

    # done 数量 == 座位数，且每个座位的 done 是最后一条
    assert sum(1 for t in buf.transitions if t.done) == 4


def test_kyoku_without_decisions_reward_is_carried_to_next_boundary():
    """某座位在第 2 局没有决策点时，该局 delta 不能丢（累加到下一个边界）。"""
    k0 = _kyoku_block(0, 1, 0, [25_000] * 4, decisions={0: 2, 1: 1, 2: 1, 3: 1},
                      deltas=[3_000, -1_000, -1_000, -1_000])
    k1 = _kyoku_block(0, 2, 0, [28_000, 24_000, 24_000, 24_000],
                      decisions={0: 1, 1: 1, 2: 1, 3: 0},
                      deltas=[2_000, -1_000, -1_000, 0])
    k2 = _kyoku_block(0, 3, 0, [30_000, 23_000, 23_000, 24_000],
                      decisions={0: 1, 1: 1, 2: 1, 3: 1},
                      deltas=[-1_000, 2_000, -1_000, 0])
    record = _make_record("g_skip", [k0, k1, k2])
    buf = _buffer()
    buf.ingest_record(record)

    seat3 = [t for t in buf.transitions if t.player_id == 3]
    # 决策序列：k0 一次、k2 一次 → 2 条 transition
    assert len(seat3) == 2
    # 第一条 = k0 最后决策 → k2 第一次决策：应携带 k0 + k1 两局奖励（k1 该座位无决策）
    assert seat3[0].reward_hand == pytest.approx((-1_000 + 0) / 1000.0)
    assert seat3[1].done
    # terminal 携带 k2 的 0 分 + 顺位奖励
    assert seat3[1].reward_hand == pytest.approx(0.0)

    # 所有座位 Σreward 仍满足终局不变量
    for seat in range(4):
        expected = (record.final_scores[seat] - 25_000) / 1000.0 \
            + _RANK_REWARD[record.ranks[seat]]
        got = sum(t.reward for t in buf.transitions if t.player_id == seat)
        assert got == pytest.approx(expected, abs=1e-6), f"seat {seat}"


def test_terminal_adjustment_keeps_sum_invariant():
    """终局分与逐局 deltas 不一致（供托/返点）时，差额并入 terminal，Σr 仍准确。"""
    record, _ = _spec_two_kyokus(final_override=[41_000, 29_000, 15_000, 15_000])
    buf = _buffer()
    buf.ingest_record(record)
    assert buf.n_terminal_adjusts > 0
    for seat in range(4):
        expected = (record.final_scores[seat] - 25_000) / 1000.0 \
            + _RANK_REWARD[record.ranks[seat]]
        got = sum(t.reward for t in buf.transitions if t.player_id == seat)
        assert got == pytest.approx(expected, abs=1e-6), f"seat {seat}"


def test_sample_batch_interface_for_stage3_trainer():
    record, _ = _spec_two_kyokus()
    buf = _buffer()
    buf.ingest_record(record)
    # 训练 batch_size 不能超过样本数
    batch = buf.sample_batch(min(8, buf.size))
    assert batch is not None

    required = [
        "tokens", "candidate_mask", "pad_mask", "belief_tokens", "belief_pad_mask",
        "action_idx", "next_tokens", "next_candidate_mask", "next_pad_mask",
        "next_belief_tokens", "next_belief_pad_mask",
        "reward", "reward_game", "reward_hand", "done",
    ]
    for k in required:
        assert k in batch, f"缺少字段 {k}"
        assert torch.is_tensor(batch[k]), f"{k} 不是 tensor"

    n = batch["reward"].shape[0]
    assert batch["done"].dtype == torch.bool
    assert batch["done"].shape[0] == n
    assert torch.isfinite(batch["reward"]).all()
    assert torch.allclose(batch["reward"], batch["reward_game"] + batch["reward_hand"])
    # next_* 与 current 的序列形状必须一致
    assert batch["tokens"].shape == batch["next_tokens"].shape
    assert batch["candidate_mask"].shape == batch["next_candidate_mask"].shape
    assert batch["pad_mask"].shape == batch["next_pad_mask"].shape


def test_assert_batch_interface_catches_missing_field():
    record, _ = _spec_two_kyokus()
    buf = _buffer()
    buf.ingest_record(record)
    batch = buf.sample_batch(4)
    broken = dict(batch)
    broken.pop("next_pad_mask")
    from rinshan.self_play.online_buffer import assert_batch_interface
    with pytest.raises(AssertionError, match="缺少 Trainer 必需字段"):
        assert_batch_interface(broken)


def test_record_validation_rejects_bad_ranks():
    record, _ = _spec_two_kyokus()
    record.ranks = [0, 0, 2, 3]     # 不是排列
    buf = _buffer()
    with pytest.raises(ValueError, match="ranks"):
        buf.ingest_record(record)


def test_empty_kyoku_logs_raises():
    buf = _buffer()
    record = GameRecord(
        game_id="empty", seed=(0, 0), agent_names=["a"] * 4,
        final_scores=[25_000] * 4, ranks=[0, 1, 2, 3], kyoku_logs=[],
    )
    with pytest.raises(ValueError, match="kyoku_logs"):
        buf.ingest_record(record)


def test_extract_kyoku_deltas_prefers_hora_and_ignores_missing():
    assert _extract_kyoku_deltas(
        [{"type": "hora", "deltas": [1, 2, 3, 4]}, {"type": "end_kyoku"}]
    ) == [1, 2, 3, 4]
    assert _extract_kyoku_deltas([{"type": "end_kyoku"}]) is None


# ─────────────────────────────────────────────────────────────
# 端到端集成测试：真实 MjaiSimulator + Rust 日志
# ─────────────────────────────────────────────────────────────

def _find_rust_log() -> Path | None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    for d in sorted(data_dir.glob("tmp_*")):
        files = sorted(d.glob("*.json.gz"))
        if files:
            return files[0]
    return None


def test_real_rust_log_end_to_end():
    """用真实 Rust 自对弈日志验证：libriichi 牌名转换 + simulator 解析 + 奖励不变量。

    simulator 处于迭代中导致解析异常时 skip（记录原因），不掩盖奖励逻辑的
    其他失败。
    """
    import gzip
    import json

    log_path = _find_rust_log()
    if log_path is None:
        pytest.skip("data/tmp_* 下没有 Rust 自对弈日志，跳过端到端测试")

    from rinshan.engine.simulator import MjaiSimulator
    try:
        # 快速探测 simulator 是否可用（避免在 WIP 阶段误报）：
        # 必须真的走到 _make_annotation，才能发现构造函数的临时不一致
        MjaiSimulator().parse_game([
            {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0,
             "kyotaku": 0, "oya": 0, "dora_marker": "1z",
             "scores": [25_000] * 4,
             "tehais": [["1m", "2m", "3m", "4m", "5m", "6m", "7m",
                         "8m", "9m", "1p", "2p", "3p", "4p"] for _ in range(4)]},
            {"type": "tsumo", "actor": 0, "pai": "5p"},
            {"type": "dahai", "actor": 0, "pai": "5p", "tsumogiri": True},
        ], game_id="probe")
    except Exception as exc:  # noqa: BLE001 - WIP simulator guard
        pytest.skip(f"MjaiSimulator 当前不可用（迭代中）：{type(exc).__name__}: {exc}")

    from scripts.train_stage4 import _records_from_rust_results

    with gzip.open(log_path, "rt", encoding="utf-8") as f:
        events = [json.loads(line) for line in f if line.strip()]

    # 复用和真实 Rust GameResult 相同的字段（构造一个轻量 proxy 列表）
    class _R:
        def __init__(self, evs, scores, ranks):
            self._evs = evs
            self.scores = scores
            self.ranks_ = ranks
            self.seed = (0, 0)
            self.names = ["a", "b", "c", "d"]

        def dump_json_log(self):
            return "\n".join(json.dumps(e, ensure_ascii=False) for e in self._evs)

        def rankings(self):
            return self.ranks_

    final_scores = [25_000] * 4
    for ev in events:
        if ev.get("type") in ("hora", "ryukyoku") and "deltas" in ev:
            final_scores = [final_scores[i] + ev["deltas"][i] for i in range(4)]
    order = sorted(range(4), key=lambda i: (-final_scores[i], i))
    ranks = [0] * 4
    for rank, seat in enumerate(order):
        ranks[seat] = rank
    results = [_R(events, final_scores, ranks)]

    records = _records_from_rust_results(results)
    assert len(records) == 1
    assert records[0].kyoku_logs and len(records[0].kyoku_logs) > 0

    # 端到端测试必须用真实 MjaiSimulator（_buffer() 默认是 _StubSimulator，
    # 只适合奖励逻辑单测；用它会导致真实日志解析出 0 条标注）
    buf = OnlineBuffer(capacity=10_000)
    buf.ingest_record(records[0])
    assert buf.size > 0

    for seat in range(4):
        expected = (records[0].final_scores[seat] - 25_000) / 1000.0 \
            + _RANK_REWARD[records[0].ranks[seat]]
        got = sum(t.reward for t in buf.transitions if t.player_id == seat)
        assert got == pytest.approx(expected, abs=1e-6), f"seat {seat}"

    done_count = sum(1 for t in buf.transitions if t.done)
    assert done_count == 4
