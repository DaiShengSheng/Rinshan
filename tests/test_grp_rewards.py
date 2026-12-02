"""GRP 奖励管线测试：honba 唯一键、真实终局名次、奖励裁剪统计。

用 stub GRP（确定性输出）避免依赖真实训练权重；不启动 ProcessPool（沙箱
环境无法创建命名管道），单测里用串行 stub 替代。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts import train_grp
from scripts import fill_grp_rewards
from rinshan.constants import RANK_PTS_TENHOU
from rinshan.model.grp import RewardCalculator

# ─────────────────────────────────────────────────────────────
# 合成数据
# ─────────────────────────────────────────────────────────────

ROUNDS = [
    # (rw, rn, honba, kyotaku, start_scores, deltas) —— 每轮 4 家 delta 都非零
    (0, 1, 0, 0, [25000, 25000, 25000, 25000], [1000, -500, -700, 800]),
    (0, 1, 1, 0, [26000, 24500, 24300, 25800], [-1000, 2000, -600, -900]),
    (1, 2, 0, 1, [25000, 26500, 23700, 24900], [2000, -1000, -700, 300]),
    (1, 2, 1, 0, [27000, 25500, 23000, 25200], [500, 600, -800, 700]),
]
FINAL_RANKS = [0, 1, 3, 2]    # 终局分 27500/26100/22200/25900
GAME_ID = "smoke_game_0001"
N_ROUNDS = len(ROUNDS)


def _write_jsonl(path: Path, with_rank: bool = True, with_done: bool = True,
                 pid_filter=None) -> None:
    lines = []
    for (rw, rn, hb, kyotaku, scores, deltas) in ROUNDS:
        for pid in range(4):
            for act in range(2):
                d = {
                    "game_id": GAME_ID,
                    "player_id": pid,
                    "round_wind": rw,
                    "round_num": rn,
                    "honba": hb,
                    "kyotaku": kyotaku,
                    "scores": scores,
                    "tiles_left": 60 - act,
                    "round_delta_score": deltas[pid],
                    "is_done": with_done and (rw == 1 and rn == 2 and hb == 1
                                               and pid == 3 and act == 1),
                    "action_index": act,
                }
                if with_rank:
                    d["final_rank"] = FINAL_RANKS[pid]
                if pid_filter is None or pid in pid_filter:
                    lines.append(d)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for d in lines:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")


# ─────────────────────────────────────────────────────────────
# Stub GRP：确定性的「期望得分」= pts[prefix_len % 4]
# ─────────────────────────────────────────────────────────────

class _StubGRP(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, seqs):
        return torch.tensor([float(s.shape[0]) for s in seqs])

    def calc_matrix(self, lens):
        B = int(lens.shape[0])
        m = torch.zeros(B, 4, 4)
        for b, t in enumerate(lens.tolist()):
            m[b, :, int(t) % 4] = 1.0
        return m


def _stub_reward_calc() -> RewardCalculator:
    return RewardCalculator(_StubGRP(), platform="tenhou")


def _expected_round_rewards(final_rank: int) -> list[float]:
    """stub 口径下 T=4 局的逐局奖励（与 filler 的算法一致）。"""
    pts = torch.tensor(RANK_PTS_TENHOU, dtype=torch.float64)
    exp = pts[torch.tensor([1, 2, 3, 0])]              # prefix 1..4 → rank 1,2,3,0
    all_pts = torch.cat([exp, pts[final_rank].unsqueeze(0)])
    return (all_pts[1:] - all_pts[:-1]).tolist()


# ─────────────────────────────────────────────────────────────
# train_grp：轮次键 / 终局名次
# ─────────────────────────────────────────────────────────────

def test_train_grp_parse_keeps_honba_rounds_and_explicit_ranks(tmp_path: Path):
    path = tmp_path / "smoke.jsonl"
    _write_jsonl(path)
    games = train_grp._parse_one_file(path)
    g = games[GAME_ID]

    keys = sorted(g["rounds"].keys())
    assert keys == [(0, 1, 0), (0, 1, 1), (1, 2, 0), (1, 2, 1)]
    assert len({(rw, rn) for (rw, rn, hb) in keys}) == 2    # 旧口径只有 2 组
    assert g["final_ranks"] == FINAL_RANKS
    assert g["rank_source"] == "explicit"
    assert g["rank_mismatch"] is False
    assert g["has_done"] is True


def test_train_grp_parse_computes_ranks_from_deltas_when_missing(tmp_path: Path):
    path = tmp_path / "norank.jsonl"
    _write_jsonl(path, with_rank=False)
    g = train_grp._parse_one_file(path)[GAME_ID]
    assert g["rank_source"] == "computed"
    assert g["final_ranks"] == FINAL_RANKS
    assert len(g["rounds"]) == N_ROUNDS


def test_train_grp_rank_mismatch_is_reported(tmp_path: Path):
    path = tmp_path / "badrank.jsonl"
    _write_jsonl(path)
    # 篡改 0/1 号玩家的 final_rank（互换，仍是合法排列），制造显式 rank
    # 与逐局 deltas 推导不一致
    lines = path.read_text(encoding="utf-8").splitlines()
    out = []
    for line in lines:
        d = json.loads(line)
        if d["player_id"] in (0, 1):
            d["final_rank"] = 1 - d["final_rank"]
        out.append(json.dumps(d))
    path.write_text("\n".join(out) + "\n", encoding="utf-8")
    g = train_grp._parse_one_file(path)[GAME_ID]
    assert g["rank_mismatch"] is True
    assert g["rank_source"] == "explicit"        # 仍以显式 final_rank 为准
    assert g["final_ranks"] == [1, 0, 3, 2]


class _SerialPool:
    """ProcessPoolExecutor 的串行替身（沙箱下无法创建命名管道）。"""

    submit_count = 0

    def __init__(self, max_workers=None, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def submit(self, fn, *args, **kwargs):
        from concurrent.futures import Future
        type(self).submit_count += 1
        fut = Future()
        try:
            fut.set_result(fn(*args, **kwargs))
        except Exception as e:      # noqa: BLE001
            fut.set_exception(e)
        return fut


def test_build_grp_dataset_uses_honba_frames(tmp_path: Path, monkeypatch):
    _write_jsonl(tmp_path / "smoke.jsonl")
    monkeypatch.setattr(train_grp, "ProcessPoolExecutor", _SerialPool)
    _SerialPool.submit_count = 0

    seqs, ranks = train_grp.build_grp_dataset(tmp_path, limit=None, n_workers=1)
    assert len(seqs) == 1
    frames = seqs[0]
    assert frames.shape == (N_ROUNDS, 7), "honba 变体轮次没有被保留（应 4 帧而非 2 帧）"
    assert ranks[0].tolist() == FINAL_RANKS
    # grand_kyoku / honba 列（S2 = 1*4 + 2 - 1 = 5）
    assert frames[:, 0].tolist() == [0.0, 0.0, 5.0, 5.0]
    assert frames[:, 1].tolist() == [0.0, 1.0, 0.0, 1.0]
    # 第一帧的四家绝对分数
    assert frames[0, 3:].tolist() == [2.5, 2.5, 2.5, 2.5]

    # 第二次调用应命中带版本号的 cache，不再 submit 任务
    _SerialPool.submit_count = 0
    seqs2, ranks2 = train_grp.build_grp_dataset(tmp_path, limit=None, n_workers=1)
    assert _SerialPool.submit_count == 0, "GRP cache 未生效"
    assert len(seqs2) == 1 and ranks2[0].tolist() == FINAL_RANKS


# ─────────────────────────────────────────────────────────────
# fill_grp_rewards：奖励分组 / 终局名次 / 裁剪统计
# ─────────────────────────────────────────────────────────────

def test_fill_grp_rewards_assigns_each_honba_round_once(tmp_path: Path):
    in_path = tmp_path / "smoke.jsonl"
    out_path = tmp_path / "out" / "smoke.jsonl"
    _write_jsonl(in_path)

    stats = fill_grp_rewards._fill_file_impl(
        in_path, out_path, _stub_reward_calc(), reward_clip=1000.0,
    )
    assert stats.n_games == 1
    assert stats.n_lines == 4 * 4 * 2
    assert stats.n_rewards == 4 * N_ROUNDS          # 4 家 × 4 局
    assert stats.n_clipped == 0

    out_lines = [json.loads(x) for x in out_path.read_text(encoding="utf-8").splitlines()]
    groups: dict[tuple, list[dict]] = {}
    for d in out_lines:
        key = (d["player_id"], d["round_wind"], d["round_num"], d["honba"])
        groups.setdefault(key, []).append(d)
    assert len(groups) == 4 * N_ROUNDS, "每个 (player, round_wind, round_num, honba) 都应是独立奖励组"

    for pid in range(4):
        expected = _expected_round_rewards(FINAL_RANKS[pid])
        # 每局最后一个 action 的 grp_reward 依次等于预期奖励
        last_values = [
            groups[(pid, rw, rn, hb)][-1]["grp_reward"]
            for (rw, rn, hb, *_rest) in ROUNDS
        ]
        assert last_values == pytest.approx(expected, abs=1e-6), f"pid={pid}"
        # 奖励总和 = 终局得分点 - 首个前缀期望点（每个 reward 只记一次）
        assert sum(d["grp_reward"] for d in groups[(pid, 0, 1, 0)] + groups[(pid, 0, 1, 1)]
                   + groups[(pid, 1, 2, 0)] + groups[(pid, 1, 2, 1)]) == pytest.approx(
            sum(expected), abs=1e-6
        )

    # 每局只有最后一个 action 有非零 hand_reward / grp_reward
    for key, ds in groups.items():
        pid = key[0]
        last = ds[-1]
        rw, rn, hb = key[1:]
        delta = next(deltas[pid] for (rw2, rn2, hb2, _ky, _sc, deltas) in ROUNDS
                     if (rw2, rn2, hb2) == (rw, rn, hb))
        assert last["hand_reward"] == pytest.approx(delta / 1000.0)
        for d in ds[:-1]:
            assert d["grp_reward"] == 0.0
            assert d["hand_reward"] == 0.0

    # 同一 (round_wind, round_num) 的不同 honba 必须是不同的奖励值（未被合并）
    v0 = groups[(0, 0, 1, 0)][-1]["grp_reward"]
    v1 = groups[(0, 0, 1, 1)][-1]["grp_reward"]
    assert v0 != pytest.approx(v1)


def test_fill_grp_rewards_clip_stats_are_reported(tmp_path: Path):
    in_path = tmp_path / "smoke.jsonl"
    out_path = tmp_path / "out_clip" / "smoke.jsonl"
    _write_jsonl(in_path)

    stats = fill_grp_rewards._fill_file_impl(
        in_path, out_path, _stub_reward_calc(), reward_clip=50.0,
    )
    assert stats.n_clipped > 0
    assert 0.0 < stats.clip_ratio <= 1.0
    assert stats.max_abs > 50.0

    out_lines = [json.loads(x) for x in out_path.read_text(encoding="utf-8").splitlines()]
    assert max(abs(d["grp_reward"]) for d in out_lines) <= 50.0


def test_fill_grp_rewards_skips_games_without_rank(tmp_path: Path):
    in_path = tmp_path / "norank.jsonl"
    out_path = tmp_path / "out_norank" / "norank.jsonl"
    # 只有 3 个玩家 → 无法确定完整终局名次（既无完整 final_rank，也无法累加 4 家分数）
    _write_jsonl(in_path, with_rank=False, pid_filter={0, 1, 2})
    stats = fill_grp_rewards._fill_file_impl(
        in_path, out_path, _stub_reward_calc(), reward_clip=1000.0,
    )
    assert stats.n_games == 0
    assert stats.n_games_missing_rank == 1
    assert not out_path.exists()


def test_fill_grp_rewards_does_not_require_is_done(tmp_path: Path):
    in_path = tmp_path / "nodone.jsonl"
    out_path = tmp_path / "out_nodone" / "nodone.jsonl"
    _write_jsonl(in_path, with_done=False)
    stats = fill_grp_rewards._fill_file_impl(
        in_path, out_path, _stub_reward_calc(), reward_clip=1000.0,
    )
    # final_rank 存在 → 仍可填充（is_done 只影响 GRP 训练数据，不影响奖励填充）
    assert stats.n_games == 1


def test_resolve_final_ranks_prefers_explicit_and_detects_mismatch(tmp_path: Path):
    path = tmp_path / "smoke.jsonl"
    _write_jsonl(path)
    lines = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines()]
    ranks, n_mismatch = fill_grp_rewards._resolve_final_ranks(lines)
    assert ranks[GAME_ID].ranks == FINAL_RANKS
    assert ranks[GAME_ID].source == "explicit"
    assert n_mismatch == 0

    # 篡改为合法但不同的名次排列（0/1 互换）→ 交叉校验标记 mismatch，仍用显式值
    bad = [dict(d) for d in lines]
    for d in bad:
        if d["player_id"] in (0, 1):
            d["final_rank"] = 1 - d["final_rank"]
    ranks2, n_mismatch2 = fill_grp_rewards._resolve_final_ranks(bad)
    assert n_mismatch2 == 1
    assert ranks2[GAME_ID].ranks == [1, 0, 3, 2]
    assert ranks2[GAME_ID].source == "explicit"

    # 篡改为非法排列（重复名次）→ 回退到逐局 deltas 推导，并计入 mismatch
    invalid = [dict(d) for d in lines]
    for d in invalid:
        if d["player_id"] == 0:
            d["final_rank"] = 3
    ranks3, n_mismatch3 = fill_grp_rewards._resolve_final_ranks(invalid)
    assert n_mismatch3 == 1
    assert ranks3[GAME_ID].ranks == FINAL_RANKS
    assert ranks3[GAME_ID].source == "computed"
