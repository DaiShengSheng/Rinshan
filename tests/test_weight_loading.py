"""权重加载单元测试：编译前缀 / 格式兼容 / 严格 missing / 词表与架构校验。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rinshan.model.full_model import RINSHAN_ARCH_VERSION
from rinshan.model.transformer import TransformerConfig
from rinshan.training import Trainer, TrainerConfig
from rinshan.training.trainer import (
    checkpoint_config,
    extract_state_dict,
    load_model_state_dict,
    resolve_path,
    strip_state_dict_prefixes,
    validate_config_keys,
)


# ─────────────────────────────────────────────
# 纯函数：前缀剥离 / 格式兼容
# ─────────────────────────────────────────────

class _Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(3, 2)

    def forward(self, x):
        return self.fc(x)


def test_strip_state_dict_prefixes_handles_compile_and_dataparallel():
    sd = {
        "_orig_mod.transformer.token_embed.weight": torch.zeros(1),
        "module.fc.weight": torch.zeros(1),
        "module._orig_mod.fc.bias": torch.zeros(1),
        "qv_head.bias": torch.zeros(1),
    }
    out = strip_state_dict_prefixes(sd)
    assert set(out) == {"transformer.token_embed.weight", "fc.weight", "fc.bias", "qv_head.bias"}


def test_extract_state_dict_supports_all_formats():
    t = torch.zeros(1, 2)
    assert extract_state_dict({"model": {"_orig_mod.a": t}}) == {"a": t}
    assert extract_state_dict({"model_state_dict": {"a": t}}) == {"a": t}
    assert extract_state_dict({"a": t}) == {"a": t}
    with pytest.raises(ValueError, match="没有找到模型权重"):
        extract_state_dict({"step": 1})


def test_checkpoint_config_reads_top_level_and_nested():
    cfg = checkpoint_config({"config": {"vocab_size": 1612}, "arch_version": 2, "model_preset": "nano"})
    assert cfg["vocab_size"] == 1612
    assert cfg["arch_version"] == 2
    assert cfg["model_preset"] == "nano"


def test_load_model_state_dict_compiled_prefix_into_tiny_module():
    ref = _Tiny()
    state = {f"_orig_mod.{k}": v for k, v in ref.state_dict().items()}
    target = _Tiny()
    stats = load_model_state_dict(target, state, source="tiny", required=True)
    assert stats["coverage"] == 1.0
    for k, v in ref.state_dict().items():
        assert torch.equal(target.state_dict()[k], v)


# ─────────────────────────────────────────────
# 配置校验 / 路径解析（配置项必须有消费点）
# ─────────────────────────────────────────────

def test_resolve_path_supports_env_and_project_relative(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("RINSHAN_TEST_DATA", raising=False)
    with pytest.raises(ValueError, match="环境变量未设置"):
        resolve_path("${RINSHAN_TEST_DATA}/annotated")

    monkeypatch.setenv("RINSHAN_TEST_DATA", str(tmp_path))
    assert resolve_path("${RINSHAN_TEST_DATA}/annotated") == tmp_path / "annotated"
    assert resolve_path("%RINSHAN_TEST_DATA%/x") == tmp_path / "x"
    # 相对路径以传入的 base（项目根）为基准，不受 CWD 影响
    assert resolve_path("data/annotated", tmp_path) == tmp_path / "data" / "annotated"
    assert resolve_path(None) is None


def test_validate_config_keys_warns_and_strict_raises(monkeypatch):
    monkeypatch.delenv("RINSHAN_STRICT_CONFIG", raising=False)
    unknown = validate_config_keys(
        {"lr": 1, "riichi_bc_scale": 0.0, "stage1_ckpt": "x"},
        {"lr", "stage1_ckpt"},
        source="demo",
    )
    assert unknown == ["riichi_bc_scale"]

    monkeypatch.setenv("RINSHAN_STRICT_CONFIG", "1")
    with pytest.raises(ValueError, match="无消费点"):
        validate_config_keys({"bogus_key": 1}, {"lr"}, source="demo")


# ─────────────────────────────────────────────
# Trainer.load_weights：真实 nano 模型
# ─────────────────────────────────────────────

def _make_trainer(tmp_path: Path, *, use_policy_head: bool = False) -> Trainer:
    cfg = TrainerConfig(
        stage=1,
        device="cpu",
        dtype="float32",
        amp=False,
        compile=False,
        model_preset="nano",
        use_policy_head=use_policy_head,
        save_dir=str(tmp_path / "ckpt"),
        lr=1e-3,
        warmup_steps=1,
        total_steps=10,
        save_every=10_000,
        log_every=10_000,
    )
    return Trainer(cfg, transformer_cfg=TransformerConfig.from_preset("nano"))


def test_load_weights_compiled_checkpoint(tmp_path: Path):
    src = _make_trainer(tmp_path / "a", use_policy_head=True)
    state = {f"_orig_mod.{k}": v for k, v in src._raw_model().state_dict().items()}
    ckpt = tmp_path / "compiled.pt"
    torch.save({"model": state, "step": 123}, ckpt)

    dst = _make_trainer(tmp_path / "b", use_policy_head=True)
    stats = dst.load_weights(ckpt, required=True)
    assert stats["coverage"] == 1.0
    for k, v in src._raw_model().state_dict().items():
        assert torch.equal(dst._raw_model().state_dict()[k], v), k


def test_load_weights_accepts_model_state_dict_and_module_prefix(tmp_path: Path):
    src = _make_trainer(tmp_path / "a")
    state = {f"module.{k}": v for k, v in src._raw_model().state_dict().items()}
    ckpt = tmp_path / "dp.pt"
    torch.save({"model_state_dict": state}, ckpt)
    dst = _make_trainer(tmp_path / "b")
    dst.load_weights(ckpt, required=True)
    for k, v in src._raw_model().state_dict().items():
        assert torch.equal(dst._raw_model().state_dict()[k], v), k


def test_load_weights_missing_file_raises(tmp_path: Path):
    trainer = _make_trainer(tmp_path)
    with pytest.raises(FileNotFoundError, match="不存在"):
        trainer.load_weights(tmp_path / "nope.pt")


def test_load_weights_missing_key_raises(tmp_path: Path):
    src = _make_trainer(tmp_path / "a")
    state = dict(src._raw_model().state_dict())
    removed = "qv_head.a_game_net.0.weight"
    state.pop(removed)
    ckpt = tmp_path / "broken.pt"
    torch.save({"model": state}, ckpt)
    dst = _make_trainer(tmp_path / "b")
    with pytest.raises(RuntimeError, match="缺少 1"):
        dst.load_weights(ckpt, required=True)


def test_load_weights_low_coverage_raises_even_when_not_required(tmp_path: Path):
    src = _make_trainer(tmp_path / "a")
    state = dict(src._raw_model().state_dict())
    for k in list(state)[: len(state) // 10]:
        state.pop(k)
    ckpt = tmp_path / "partial.pt"
    torch.save({"model": state}, ckpt)
    dst = _make_trainer(tmp_path / "b")
    with pytest.raises(RuntimeError, match="覆盖率过低"):
        dst.load_weights(ckpt, required=False)


def test_old_vocab_checkpoint_raises_clear_error(tmp_path: Path):
    src = _make_trainer(tmp_path / "a")
    state = dict(src._raw_model().state_dict())
    key = "transformer.token_embed.weight"
    state[key] = torch.zeros(1508, state[key].shape[1])
    ckpt = tmp_path / "old_vocab.pt"
    torch.save({"model": state}, ckpt)
    dst = _make_trainer(tmp_path / "b")
    with pytest.raises(RuntimeError, match="1508"):
        dst.load_weights(ckpt, required=True)


def test_policy_head_checkpoint_into_no_head_model_raises(tmp_path: Path):
    src = _make_trainer(tmp_path / "a", use_policy_head=True)
    ckpt = tmp_path / "with_head.pt"
    torch.save({"model": src._raw_model().state_dict()}, ckpt)
    dst = _make_trainer(tmp_path / "b", use_policy_head=False)
    with pytest.raises(RuntimeError, match="policy head"):
        dst.load_weights(ckpt, required=True)


def test_policy_head_config_metadata_mismatch_raises(tmp_path: Path):
    src = _make_trainer(tmp_path / "a", use_policy_head=True)
    ckpt = tmp_path / "meta.pt"
    src.save(ckpt)
    dst = _make_trainer(tmp_path / "b", use_policy_head=False)
    with pytest.raises(RuntimeError, match="use_policy_head"):
        dst.load_weights(ckpt, required=True)


def test_save_writes_metadata_and_target_can_load(tmp_path: Path):
    cfg = TrainerConfig(
        stage=3, device="cpu", dtype="float32", amp=False, compile=False,
        model_preset="nano", use_policy_head=True,
        save_dir=str(tmp_path / "ckpt3"), lr=1e-3, warmup_steps=1, total_steps=10,
        save_every=10_000, log_every=10_000,
    )
    trainer = Trainer(cfg, transformer_cfg=TransformerConfig.from_preset("nano"))
    path = tmp_path / "stage3.pt"
    trainer.save(path)

    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    assert ckpt["vocab_size"] == trainer.transformer_cfg.vocab_size
    assert ckpt["arch_version"] == RINSHAN_ARCH_VERSION
    cfg_meta = ckpt["config"]
    assert cfg_meta["use_policy_head"] is True
    assert cfg_meta["model_preset"] == "nano"
    assert "git_sha" in cfg_meta and "data_dir" in cfg_meta
    assert ckpt["step"] == trainer.step   # 真实 update step

    # include_target=True：model + target 都加载同一份上游权重
    other = Trainer(cfg, transformer_cfg=TransformerConfig.from_preset("nano"))
    other.load_weights(path, required=True, include_target=True)
    for k, v in other._raw_model().state_dict().items():
        assert torch.equal(other.target_model.state_dict()[k], v), k
