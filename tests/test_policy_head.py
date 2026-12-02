"""Policy Head 单元测试：形状 / mask / 梯度 / react 采样 / 向后兼容。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rinshan.constants import MAX_CANDIDATES_LEN, MODEL_CONFIGS
from rinshan.model.full_model import RINSHAN_ARCH_VERSION, RinshanModel
from rinshan.model.transformer import TransformerConfig

SEQ_LEN = 48
BATCH = 3


def _make_model(use_policy_head: bool) -> RinshanModel:
    return RinshanModel(
        transformer_cfg=TransformerConfig(**MODEL_CONFIGS["nano"]),
        use_belief=False,
        use_aux=False,
        use_policy_head=use_policy_head,
    )


def _batch(n_cands: int = 5, batch: int = BATCH):
    torch.manual_seed(0)
    tokens = torch.randint(0, 100, (batch, SEQ_LEN))
    candidate_mask = torch.zeros(batch, MAX_CANDIDATES_LEN, dtype=torch.bool)
    candidate_mask[:, :n_cands] = True
    pad_mask = torch.zeros(batch, SEQ_LEN, dtype=torch.bool)
    action_idx = torch.zeros(batch, dtype=torch.long)
    return tokens, candidate_mask, pad_mask, action_idx


def test_forward_shape_and_mask():
    model = _make_model(use_policy_head=True).eval()
    tokens, candidate_mask, pad_mask, _ = _batch(n_cands=5)
    with torch.no_grad():
        out = model(tokens, candidate_mask, pad_mask)

    assert out.policy_logits is not None
    assert out.policy_logits.shape == (BATCH, MAX_CANDIDATES_LEN)
    assert torch.isfinite(out.policy_logits[candidate_mask]).all()
    assert torch.isinf(out.policy_logits[~candidate_mask]).all()
    assert (out.policy_logits[~candidate_mask] < 0).all()
    # 未启用 policy head 时输出 None（旧 checkpoint 兼容）
    out_default = _make_model(use_policy_head=False).eval()(tokens, candidate_mask, pad_mask)
    assert out_default.policy_logits is None


def test_state_dict_and_arch_metadata():
    model = _make_model(use_policy_head=True)
    keys = set(model.state_dict().keys())
    assert any(k.startswith("policy_head.") for k in keys)
    arch = model.architecture_config()
    assert arch["use_policy_head"] is True
    assert arch["arch_version"] == RINSHAN_ARCH_VERSION
    assert arch["vocab_size"] == model.cfg.vocab_size

    # 旧 ckpt（无 policy head）+ strict=False → 新 head 表现为 missing（可容忍）
    plain = _make_model(use_policy_head=False)
    missing, unexpected = model.load_state_dict(plain.state_dict(), strict=False)
    assert not unexpected
    assert missing and all(k.startswith("policy_head.") for k in missing)


def test_policy_loss_gradient_multi_candidate():
    model = _make_model(use_policy_head=True).eval()
    tokens, candidate_mask, pad_mask, _ = _batch(n_cands=6)
    out = model(tokens, candidate_mask, pad_mask)
    action_idx = torch.tensor([0, 3, 5])
    loss = F.cross_entropy(out.policy_logits, action_idx)
    assert torch.isfinite(loss)
    assert loss.item() > 0.0
    loss.backward()

    head_grads = [p.grad for p in model.policy_head.parameters() if p.grad is not None]
    assert head_grads and any(g.abs().sum().item() > 0 for g in head_grads)
    # Q 值不参与该 loss，不应有梯度（Q 只做价值跟踪）
    qv_grads = [p.grad for p in model.qv_head.parameters() if p.grad is not None]
    assert all(g.abs().sum().item() == 0.0 for g in qv_grads)


def test_policy_loss_zero_gradient_with_single_candidate():
    model = _make_model(use_policy_head=True).eval()
    tokens, candidate_mask, pad_mask, _ = _batch(n_cands=1)
    out = model(tokens, candidate_mask, pad_mask)
    action_idx = torch.zeros(BATCH, dtype=torch.long)
    loss = F.cross_entropy(out.policy_logits, action_idx)
    # 只有一个合法候选时策略分布退化为 delta，BC loss 必然为 0
    assert loss.item() == pytest.approx(0.0, abs=1e-7)
    loss.backward()
    for name, p in model.policy_head.named_parameters():
        if p.grad is not None:
            assert p.grad.abs().sum().item() == pytest.approx(0.0, abs=1e-8), name


def test_react_uses_policy_head_and_masks_illegal():
    model = _make_model(use_policy_head=True).eval()
    tokens, candidate_mask, pad_mask, _ = _batch(n_cands=4)
    with torch.no_grad():
        out = model(tokens, candidate_mask, pad_mask)
        actions_greedy, q = model.react(tokens, candidate_mask, pad_mask, greedy=True)

    expected = out.policy_logits.argmax(dim=-1)
    assert torch.equal(actions_greedy, expected)
    assert q.shape == (BATCH, MAX_CANDIDATES_LEN)
    # 采样只能落在合法候选上
    actions_sample, _ = model.react(tokens, candidate_mask, pad_mask, temperature=1.0, top_p=0.9)
    assert bool(candidate_mask.gather(1, actions_sample.unsqueeze(1)).all())


def test_react_falls_back_to_q_without_policy_head():
    model = _make_model(use_policy_head=False).eval()
    tokens, candidate_mask, pad_mask, _ = _batch(n_cands=4)
    with torch.no_grad():
        out = model(tokens, candidate_mask, pad_mask)
        actions, _q = model.react(tokens, candidate_mask, pad_mask, greedy=True)
    assert torch.equal(actions, out.q.argmax(dim=-1))
    assert bool(candidate_mask.gather(1, actions.unsqueeze(1)).all())
