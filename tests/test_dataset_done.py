"""MjaiDataset(stage=3) done 语义测试：每个 (game, player) 末条样本都 done。

旧实现只在 annotation.is_done（整个解析只有最后一条被标记）时落盘：
  - 3/4 玩家的终局 transition 丢失；
  - 其它玩家轨迹的末条样本被整条丢弃。
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rinshan.data import MjaiDataset, collate_fn
from rinshan.data.dataset import _DUMMY_NEXT_KEYS

HAND = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
        "1p", "2p", "3p", "4p"]


def _row(
    game_id: str,
    player_id: int,
    round_num: int = 1,
    grp_reward: float = 0.0,
    hand_reward: float = 0.0,
    is_done: bool = False,
) -> dict:
    return {
        "game_id": game_id,
        "player_id": player_id,
        "round_wind": 0,
        "round_num": round_num,
        "honba": 0,
        "kyotaku": 0,
        "scores": [25000, 25000, 25000, 25000],
        "tiles_left": 60,
        "hand": HAND,
        "dora_indicators": ["1z"],
        "discards": [[], [], [], []],
        "melds": [[], [], [], []],
        "riichi_declared": [False, False, False, False],
        "progression": [],
        "action_candidates": [37, 38, 39],
        "action_chosen": 0,
        "round_delta_score": 0,
        "final_delta_score": 0,
        "final_rank": 0,
        "grp_reward": grp_reward,
        "hand_reward": hand_reward,
        "is_done": is_done,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
        encoding="utf-8",
    )
    return path


def _two_round_rows(game_id: str = "g1", mark_one_done: bool = True) -> list[dict]:
    """2 局 × 每局 2 个决策点 × 4 玩家 = 16 条；最末一条按旧数据习惯标 is_done。"""
    rows = []
    for round_num in (1, 2):
        for step_i in (0, 1):
            for player in range(4):
                rows.append(_row(
                    game_id, player,
                    round_num=round_num,
                    grp_reward=round_num * 10.0 + step_i,
                ))
    if mark_one_done:
        rows[-1]["is_done"] = True
    return rows


def _samples(tmp_path: Path, rows: list[dict], name: str = "data.jsonl"):
    path = _write_jsonl(tmp_path / name, rows)
    ds = MjaiDataset([path], shuffle_files=False, shuffle_buffer=1, stage=3)
    return list(ds)


def test_every_game_player_last_sample_is_done(tmp_path: Path):
    rows = _two_round_rows()
    samples = _samples(tmp_path, rows)

    # 4 players × 4 决策点，一条都不能丢（旧实现会丢 3 个玩家的末条样本）
    assert len(samples) == len(rows)

    by_key = defaultdict(list)
    for s in samples:
        by_key[(s["game_id"], int(s["player_id"]))].append(s)
    assert len(by_key) == 4
    for key, traj in by_key.items():
        assert len(traj) == 4, key
        done = [s for s in traj if bool(s["done"].item())]
        assert len(done) == 1, f"{key} done 样本数={len(done)}"
        assert bool(traj[-1]["done"].item()), f"{key} 末条样本未标记 done"
        # reward 口径：同局内 reward_game 清零、跨局保留、末条保留
        rewards = [float(s["reward"].item()) for s in traj]
        assert sorted(rewards) == [0.0, 0.0, 11.0, 21.0], rewards

    # done 样本的 dummy next state 必须完全空白（Bellman target 只用 reward）
    for s in samples:
        for k in _DUMMY_NEXT_KEYS:
            assert k in s, k
        assert torch.allclose(
            s["reward"].float(), (s["reward_game"] + s["reward_hand"]).float()
        )
        if bool(s["done"].item()):
            assert not bool(s["next_candidate_mask"].any())
            assert bool(s["next_pad_mask"].all())
            assert s["next_tokens"].abs().sum().item() == 0
        else:
            assert int(s["next_candidate_mask"].sum().item()) == 3

    # collate 可用：done / next_* 字段进入 batch
    batch = collate_fn(samples[:3])
    assert batch["done"].dtype == torch.bool
    assert batch["done"].shape == (3,)
    assert batch["next_tokens"].shape[0] == 3
    assert batch["next_candidate_mask"].shape == (3, 32)


def test_all_done_samples_recovered_without_annotation_flag(tmp_path: Path):
    # 旧数据只有一条 is_done=True；甚至全部为 False 时也必须能从轨迹末尾恢复 done
    rows = _two_round_rows(mark_one_done=False)
    samples = _samples(tmp_path, rows, name="no_flag.jsonl")
    assert len(samples) == 16
    done_per_key = defaultdict(int)
    for s in samples:
        if bool(s["done"].item()):
            done_per_key[(s["game_id"], int(s["player_id"]))] += 1
    assert sorted(done_per_key.values()) == [1, 1, 1, 1]


def test_single_and_multi_game_trajectories(tmp_path: Path):
    rows = _two_round_rows("g1") + _two_round_rows("g2")
    rows.append(_row("g3", 0, round_num=1, grp_reward=5.0))  # 单条轨迹
    samples = _samples(tmp_path, rows, name="multi.jsonl")
    assert len(samples) == 16 + 16 + 1

    by_key = defaultdict(list)
    for s in samples:
        by_key[(s["game_id"], int(s["player_id"]))].append(s)
    assert len(by_key) == 9
    for key, traj in by_key.items():
        assert sum(1 for s in traj if bool(s["done"].item())) == 1, key
        assert bool(traj[-1]["done"].item()), key
