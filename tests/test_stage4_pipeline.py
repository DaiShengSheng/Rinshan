"""Stage4 生成线程 / 模型快照 / 主循环（CPU + stub 自对弈）集成测试。"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rinshan.constants import DISCARD_OFFSET, MODEL_CONFIGS
from rinshan.data.annotation import Annotation
from rinshan.model.full_model import RinshanModel
from rinshan.model.transformer import TransformerConfig
from rinshan.self_play.arena import GameRecord

import scripts.train_stage4 as s4
import rinshan.self_play.online_buffer as ob_module


# ─────────────────────────────────────────────────────────────
# 生成线程 / 快照
# ─────────────────────────────────────────────────────────────

def test_generation_job_returns_result():
    job = s4._GenerationJob(lambda: 42)
    assert job.result() == 42
    job.join(timeout=5.0)
    assert not job.alive


def test_generation_job_propagates_exception_with_traceback():
    def _boom():
        raise RuntimeError("simulated self-play crash")

    job = s4._GenerationJob(_boom)
    with pytest.raises(RuntimeError, match="simulated self-play crash") as exc_info:
        job.result()
    # 生成线程的 traceback 必须被带上来
    assert "Traceback" in str(exc_info.value)
    assert "_boom" in str(exc_info.value)


def test_eval_snapshot_sync_is_independent_copy():
    preset = "nano"
    model = RinshanModel(TransformerConfig(**MODEL_CONFIGS[preset]),
                         use_belief=True, use_aux=False)
    snap = s4._EvalModelSnapshot(preset, torch.device("cpu"))
    snap.sync_from(model)
    assert snap.sync_count == 1
    assert not snap.model.training

    # 修改训练模型不影响快照
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ref = snap.model.state_dict()
    for k, v in model.state_dict().items():
        assert not torch.equal(ref[k], v), f"快照与训练模型共享了参数 {k}"


def test_plain_state_dict_strips_compiled_prefix():
    model = RinshanModel(TransformerConfig(**MODEL_CONFIGS["nano"]),
                         use_belief=True, use_aux=False)

    class _Wrapper(torch.nn.Module):
        def __init__(self, inner):
            super().__init__()
            self._orig_mod = inner

    sd = s4._plain_state_dict(_Wrapper(model))
    assert not any(k.startswith("_orig_mod.") for k in sd)
    assert set(sd) == set(model.state_dict())


# ─────────────────────────────────────────────────────────────
# 主循环集成（stub 自对弈 + stub simulator，CPU，nano）
# ─────────────────────────────────────────────────────────────

_HAND_13 = ["1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
            "1p", "2p", "3p", "4p"]


def _make_ann(game_id: str, seat: int, rw: int, rn: int, hb: int,
              scores: list[int]) -> Annotation:
    from rinshan.tile import Tile
    return Annotation(
        game_id=game_id, player_id=seat, round_wind=rw, round_num=rn,
        honba=hb, kyotaku=0, scores=list(scores), tiles_left=60,
        hand=[Tile.from_mjai(s) for s in _HAND_13],
        dora_indicators=[Tile.from_mjai("1z")],
        discards=[[], [], [], []], melds=[[], [], [], []],
        riichi_declared=[False] * 4, progression=[],
        action_candidates=[DISCARD_OFFSET], action_chosen=0,
    )


class _StubSimulator:
    def parse_game(self, events, game_id="stub"):
        spec = events[0].get("anns", [])
        return [_make_ann(game_id, seat, rw, rn, hb, scores)
                for (seat, rw, rn, hb, scores) in spec]


def _fake_record(game_id: str = "fake_game") -> GameRecord:
    """两局：每座位每局 2 个决策点，delta 非零。"""
    k0 = {"type": "start_kyoku", "anns": [
        (0, 0, 1, 0, [25_000] * 4), (1, 0, 1, 0, [25_000] * 4),
        (2, 0, 1, 0, [25_000] * 4), (3, 0, 1, 0, [25_000] * 4),
        (0, 0, 1, 0, [25_000] * 4), (1, 0, 1, 0, [25_000] * 4),
        (2, 0, 1, 0, [25_000] * 4), (3, 0, 1, 0, [25_000] * 4),
    ]}
    k1 = {"type": "start_kyoku", "anns": [
        (0, 0, 2, 0, [30_000, 20_000, 20_000, 20_000]),
        (1, 0, 2, 0, [30_000, 20_000, 20_000, 20_000]),
        (2, 0, 2, 0, [30_000, 20_000, 20_000, 20_000]),
        (3, 0, 2, 0, [30_000, 20_000, 20_000, 20_000]),
        (0, 0, 2, 0, [30_000, 20_000, 20_000, 20_000]),
        (1, 0, 2, 0, [30_000, 20_000, 20_000, 20_000]),
        (2, 0, 2, 0, [30_000, 20_000, 20_000, 20_000]),
        (3, 0, 2, 0, [30_000, 20_000, 20_000, 20_000]),
    ]}
    return GameRecord(
        game_id=game_id, seed=(1, 0), agent_names=["a"] * 4,
        final_scores=[31_000, 23_000, 23_000, 23_000], ranks=[0, 1, 2, 3],
        kyoku_logs=[
            [k0, {"type": "ryukyoku", "deltas": [5_000, -5_000, 0, 0]},
             {"type": "end_kyoku"}],
            [k1, {"type": "ryukyoku", "deltas": [-4_000, 8_000, -2_000, -2_000]},
             {"type": "end_kyoku"}],
        ],
    )


def test_stage4_main_loop_with_stub_generation(tmp_path: Path, monkeypatch):
    # ── 兼容当前模型结构的 fake stage3 ckpt ──
    ckpt_dir = tmp_path / "ckpt"
    ckpt_dir.mkdir()
    model = RinshanModel(TransformerConfig(**MODEL_CONFIGS["nano"]),
                         use_belief=True, use_aux=False)
    torch.save({"model": model.state_dict()}, ckpt_dir / "stage3.pt")

    cfg_path = tmp_path / "stage4_smoke.yaml"
    cfg_path.write_text(
        "\n".join([
            "stage: 4",
            "model_preset: nano",
            f"stage3_ckpt: {(ckpt_dir / 'stage3.pt').as_posix()}",
            "self_play:",
            "  backend: rust_self_play",
            "  model_preset: nano",
            "  n_games_per_iter: 1",
            "  parallel_games: 1",
            "  game_length: tonpuu",
            "  device: cpu",
            "league:",
            "  max_size: 2",
            "  latest_weight: 0.5",
            "  snapshot_every: 1",
            "buffer:",
            "  capacity: 10000",
            "  warmup_samples: 1",
            "n_iters: 1",
            "train_steps_per_iter: 2",
            "batch_size: 2",
            "lr: 1e-5",
            "weight_decay: 0.01",
            "warmup_steps: 1",
            "total_steps: 100",
            "target_update_every: 1",
            "reward_clip: 200",
            "value_clip: 200",
            "dtype: float32",
            "amp: false",
            "compile: false",
            f"save_dir: {(tmp_path / 'out').as_posix()}",
            "save_every: 999",
            "log_every: 1",
            "device: cpu",
        ]) + "\n",
        encoding="utf-8",
    )

    # stub simulator：主循环 ingest 不依赖 simulator 迭代状态
    monkeypatch.setattr(ob_module, "MjaiSimulator", _StubSimulator)

    calls = {"gen": 0}

    def _fake_self_play(gen_model, opp_state, device, sp_cfg, preset, iteration):
        calls["gen"] += 1
        # 生成侧只能拿到 torch 模块，不应污染训练模型
        assert isinstance(gen_model, torch.nn.Module)
        assert not gen_model.training
        return [_fake_record(f"fake_{iteration}")]

    monkeypatch.setattr(s4, "_run_rust_self_play", _fake_self_play)

    s4.main([str(cfg_path), "--device", "cpu"])
    assert calls["gen"] == 1
    assert (tmp_path / "out" / "final.pt").exists()
