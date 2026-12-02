"""train_stage4 工具函数单元测试（checkpoint 严格加载 / libriichi 牌名转换）。

不启动真实自对弈，只验证 Stage4 曾经「静默随机初始化」和「日志牌名不兼容」
这两类缺陷的修复。
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rinshan.constants import MODEL_CONFIGS
from rinshan.model.full_model import RinshanModel
from rinshan.model.transformer import TransformerConfig

from scripts.train_stage4 import (
    _extract_state_dict,
    _load_model,
    _normalize_libriichi_events,
    _records_from_rust_results,
    _strip_prefix,
    parse_args,
)

PRESET = "nano"


def _make_model() -> RinshanModel:
    return RinshanModel(
        TransformerConfig(**MODEL_CONFIGS[PRESET]), use_belief=True, use_aux=False,
    )


def test_strip_prefix_handles_compiled_state_dict():
    sd = {"_orig_mod.transformer.token_embed.weight": torch.zeros(1),
          "qv_head.bias": torch.zeros(1)}
    out = _strip_prefix(sd)
    assert "transformer.token_embed.weight" in out
    assert "qv_head.bias" in out
    assert not any(k.startswith("_orig_mod.") for k in out)


def test_extract_state_dict_supports_all_formats():
    t = torch.zeros(1, 2)
    assert _extract_state_dict({"model": {"_orig_mod.a": t}}) == {"a": t}
    assert _extract_state_dict({"model_state_dict": {"a": t}}) == {"a": t}
    assert _extract_state_dict({"a": t}) == {"a": t}
    with pytest.raises(ValueError):
        _extract_state_dict({"step": 1})


def test_load_model_accepts_compiled_prefix(tmp_path: Path):
    model = _make_model()
    ckpt = {"model": {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}}
    path = tmp_path / "best.pt"
    torch.save(ckpt, path)

    loaded = _load_model(PRESET, str(path), torch.device("cpu"))
    for k, v in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[k], v), f"参数 {k} 未正确加载"


def test_load_model_missing_ckpt_raises():
    with pytest.raises(FileNotFoundError, match="stage3_ckpt 不存在"):
        _load_model(PRESET, "/no/such/stage3_best.pt", torch.device("cpu"))


def test_load_model_missing_keys_raises(tmp_path: Path):
    model = _make_model()
    state = dict(model.state_dict())
    state.pop("qv_head.a_game_net.0.weight")
    path = tmp_path / "broken.pt"
    torch.save({"model": state}, path)

    with pytest.raises(RuntimeError, match="缺少 1 个参数"):
        _load_model(PRESET, str(path), torch.device("cpu"))


def test_normalize_libriichi_events_is_idempotent():
    events = [
        {"type": "start_kyoku", "dora_marker": "5sr",
         "tehais": [["E", "S", "W", "N", "P", "F", "C", "5mr", "5pr",
                     "1m", "2m", "3m", "4m"]]},
        {"type": "dahai", "pai": "F", "tsumogiri": True},
        {"type": "hora", "ura_markers": ["5sr"], "deltas": [0, 0, 0, 0]},
        {"type": "chi", "consumed": ["P", "P"]},
    ]
    once = _normalize_libriichi_events(events)
    twice = _normalize_libriichi_events(once)
    assert once == twice
    assert once[0]["dora_marker"] == "0s"
    assert once[0]["tehais"][0] == ["1z", "2z", "3z", "4z", "5z", "6z", "7z",
                                    "0m", "0p", "1m", "2m", "3m", "4m"]
    assert once[1]["pai"] == "6z"
    assert once[2]["ura_markers"] == ["0s"]
    assert once[3]["consumed"] == ["5z", "5z"]


class _FakeRustResult:
    """模拟 libriichi.arena.GameResult 的最小接口。"""

    def __init__(self, events, scores, ranks, names=None):
        self._events = events
        self.scores = scores
        self._ranks = ranks
        self.names = names or ["ch", "bl", "ch", "bl"]
        self.seed = (123, 0)

    def dump_json_log(self) -> str:
        return "\n".join(json.dumps(e, ensure_ascii=False) for e in self._events)

    def rankings(self):
        return list(self._ranks)


def _rust_events_two_kyokus() -> list[dict]:
    return [
        {"type": "start_game", "names": ["ch", "bl", "ch", "bl"]},
        {"type": "start_kyoku", "bakaze": "E", "kyoku": 1, "honba": 0,
         "kyotaku": 0, "oya": 0, "dora_marker": "E", "scores": [25000] * 4,
         "tehais": [["E"] * 13 for _ in range(4)]},
        {"type": "tsumo", "actor": 0, "pai": "F"},
        {"type": "dahai", "actor": 0, "pai": "F", "tsumogiri": True},
        {"type": "hora", "actor": 2, "target": 2, "deltas": [1000, -500, -500, 0],
         "ura_markers": []},
        {"type": "end_kyoku"},
        {"type": "start_kyoku", "bakaze": "E", "kyoku": 2, "honba": 0,
         "kyotaku": 0, "oya": 1, "dora_marker": "5pr", "scores": [26000] * 4,
         "tehais": [["5sr"] * 13 for _ in range(4)]},
        {"type": "dahai", "actor": 1, "pai": "N", "tsumogiri": False},
        {"type": "ryukyoku", "deltas": [0, 0, 0, 0]},
        {"type": "end_kyoku"},
        {"type": "end_game"},
    ]


def test_records_from_rust_results_splits_kyoku_and_normalizes_tiles():
    events = _rust_events_two_kyokus()
    result = _FakeRustResult(events, scores=[27000, 25000, 24000, 24000],
                             ranks=[0, 1, 2, 3])
    records = _records_from_rust_results([result])
    assert len(records) == 1
    rec = records[0]
    assert len(rec.kyoku_logs) == 2
    assert rec.final_scores == [27000, 25000, 24000, 24000]
    assert rec.ranks == [0, 1, 2, 3]
    # start_game / end_game 已剔除；牌名已转成 mjai 风格
    first = rec.kyoku_logs[0]
    assert all(ev["type"] not in ("start_game", "end_game") for ev in first)
    assert first[0]["dora_marker"] == "1z"
    assert first[0]["tehais"][0][0] == "1z"
    assert first[2]["pai"] == "6z"
    second = rec.kyoku_logs[1]
    assert second[0]["dora_marker"] == "0p"
    assert second[1]["pai"] == "4z"


def test_records_from_rust_results_rejects_empty_game():
    result = _FakeRustResult(
        [{"type": "start_game"}, {"type": "end_game"}],
        scores=[25000] * 4, ranks=[0, 1, 2, 3],
    )
    with pytest.raises(RuntimeError, match="没有可解析的 kyoku"):
        _records_from_rust_results([result])


def test_parse_args_overrides_and_help(capsys):
    args = parse_args(["configs/stage4_nano.yaml", "--n_iters", "2",
                       "--reward_clip", "150", "--batch_size", "8"])
    assert args.config == "configs/stage4_nano.yaml"
    assert args.n_iters == 2
    assert args.reward_clip == 150.0
    # 未声明的 --key value 透传给 load_config
    assert args.overrides == ["--batch_size", "8"]

    with pytest.raises(SystemExit) as exc:
        parse_args(["--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "Stage 4" in out or "stage 4" in out.lower()
