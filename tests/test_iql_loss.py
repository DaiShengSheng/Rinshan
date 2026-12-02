"""IQL loss 单元测试：数值有限 / Q 有梯度 / done 语义 / AWR 作用于 policy logits。"""
from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rinshan.training.losses import iql_loss

B, N = 4, 6


def _base_inputs(dtype=torch.float32):
    torch.manual_seed(0)
    q = torch.randn(B, N, dtype=dtype)
    # 前 4 个候选合法，后 2 个非法（-inf），与训练时约定一致
    q[:, 4:] = float("-inf")
    v = torch.randn(B, dtype=dtype)
    v_next = torch.randn(B, dtype=dtype)
    action_idx = torch.tensor([0, 1, 2, 3])
    reward = torch.randn(B, dtype=dtype)
    done = torch.zeros(B, dtype=torch.bool)
    q_target = torch.randn(B, dtype=dtype)
    return q, v, v_next, action_idx, reward, done, q_target


def _call(q, v, v_next, action_idx, reward, done, q_target, **kw):
    defaults = dict(
        policy_logits=None,
        cql_weight=0.0,
        bc_weight=0.0,
        offline=False,
        reward_clip=20.0,
        value_clip=50.0,
        gamma=0.99,
    )
    defaults.update(kw)
    return iql_loss(
        q=q, v=v, v_next=v_next, action_idx=action_idx,
        reward=reward, done=done, q_target=q_target, **defaults,
    )


def test_loss_finite_and_q_has_gradient():
    q, v, v_next, action_idx, reward, done, q_target = _base_inputs()
    q = q.clone().requires_grad_(True)
    policy_logits = torch.randn(B, N, requires_grad=True)

    total, losses = _call(q, v, v_next, action_idx, reward, done, q_target,
                          policy_logits=policy_logits, bc_weight=0.5, cql_weight=0.1)
    assert torch.isfinite(total)
    assert losses["loss_finite"] is True
    assert losses["q_std"] > 0.0
    assert losses["policy_entropy"] > 0.0

    total.backward()
    assert q.grad is not None and q.grad.abs().sum().item() > 0
    assert policy_logits.grad is not None and policy_logits.grad.abs().sum().item() > 0


def test_bellman_target_uses_gamma():
    q, v, v_next, action_idx, reward, done, q_target = _base_inputs()
    q = q.clone().detach().requires_grad_(True)
    reward = torch.zeros(B)
    v_next = torch.full((B,), 2.0)

    _, losses = _call(q, v, v_next, action_idx, reward, done, q_target, gamma=0.5)
    q_taken = q.detach().gather(1, action_idx.unsqueeze(1)).squeeze(1)
    expected = F.mse_loss(q_taken, torch.full((B,), 1.0))
    assert losses["q_loss"] == pytest.approx(expected.item(), rel=1e-5)


def test_done_samples_ignore_next_state():
    q, v, v_next, action_idx, reward, done, q_target = _base_inputs()
    q = q.clone().detach().requires_grad_(True)
    done = torch.ones(B, dtype=torch.bool)
    reward = torch.tensor([1.0, -2.0, 0.5, 3.0])
    v_next_zero = torch.zeros(B)
    v_next_big = torch.full((B,), 1000.0)

    _, losses_zero = _call(q.clone().requires_grad_(True), v, v_next_zero,
                           action_idx, reward, done, q_target)
    _, losses_big = _call(q.clone().requires_grad_(True), v, v_next_big,
                          action_idx, reward, done, q_target)
    assert losses_zero["q_loss"] == pytest.approx(losses_big["q_loss"], rel=1e-6)
    assert losses_zero["done_ratio"] == pytest.approx(1.0)
    # done 样本的 target 只由 reward 构成
    q_taken = q.detach().gather(1, action_idx.unsqueeze(1)).squeeze(1)
    expected = F.mse_loss(q_taken, reward)
    assert losses_zero["q_loss"] == pytest.approx(expected.item(), rel=1e-5)


def test_awr_acts_on_policy_logits_not_q():
    q, v, v_next, action_idx, reward, done, q_target = _base_inputs()
    v_next = torch.zeros(B)
    reward = torch.zeros(B)
    q_target = v.clone()          # adv = 0，weights 全 1
    policy_logits = torch.randn(B, N)

    _, losses = _call(
        q, v, v_next, action_idx, reward, done, q_target,
        policy_logits=policy_logits, bc_weight=1.0,
        awr_temperature=3.0, awr_max_weight=20.0,
    )
    # 手算期望 AWR BC：weights=1，作用在 policy logits 上
    logp = F.log_softmax(policy_logits, dim=-1)
    taken = logp.gather(1, action_idx.unsqueeze(1)).squeeze(1)
    expected_bc = -(taken).mean()
    assert losses["bc_loss"] == pytest.approx(expected_bc.item(), rel=1e-5)
    assert losses["policy_loss"] == pytest.approx(expected_bc.item(), rel=1e-5)

    # 没有 policy head 时退回 Q（向后兼容）
    _, losses_q = _call(
        q, v, v_next, action_idx, reward, done, q_target,
        policy_logits=None, bc_weight=1.0,
    )
    logp_q = F.log_softmax(q, dim=-1)
    taken_q = logp_q.gather(1, action_idx.unsqueeze(1)).squeeze(1)
    assert losses_q["bc_loss"] == pytest.approx((-taken_q.mean()).item(), rel=1e-4)


def test_awr_weight_uses_advantage():
    q, v, v_next, action_idx, reward, done, q_target = _base_inputs()
    v_next = torch.zeros(B)
    reward = torch.zeros(B)
    q_target = v.clone() + 6.0    # adv = 6 → weights = exp(6/3) = e^2
    policy_logits = torch.randn(B, N)
    _, losses = _call(
        q, v, v_next, action_idx, reward, done, q_target,
        policy_logits=policy_logits, bc_weight=1.0,
        awr_temperature=3.0, awr_max_weight=20.0,
    )
    assert losses["awr_weight_mean"] == pytest.approx(torch.exp(torch.tensor(2.0)).item(), rel=1e-5)


def test_single_candidate_policy_gradient_is_zero():
    # 只有一个合法候选时 policy 分布退化为 delta，AWR BC 对 logits 的梯度为 0
    q = torch.randn(B, 1, requires_grad=True)
    v = torch.zeros(B)
    v_next = torch.zeros(B)
    reward = torch.zeros(B)
    done = torch.zeros(B, dtype=torch.bool)
    q_target = torch.zeros(B)
    policy_logits = torch.randn(B, 1, requires_grad=True)
    total, losses = _call(
        q, v, v_next, torch.zeros(B, dtype=torch.long), reward, done, q_target,
        policy_logits=policy_logits, bc_weight=1.0,
    )
    total.backward()
    assert losses["loss_finite"] is True
    assert policy_logits.grad is not None
    assert policy_logits.grad.abs().sum().item() == pytest.approx(0.0, abs=1e-8)


def test_nonfinite_input_counted_not_silent():
    q, v, v_next, action_idx, reward, done, q_target = _base_inputs()
    reward = reward.clone()
    reward[0] = float("nan")
    total, losses = _call(q, v, v_next, action_idx, reward, done, q_target)
    assert torch.isfinite(total)
    assert losses["nonfinite_inputs"] >= 1
    assert losses["loss_finite"] is True


def test_cql_masks_illegal_inf():
    q, v, v_next, action_idx, reward, done, q_target = _base_inputs()
    q = q.clone().requires_grad_(True)
    total, losses = _call(
        q, v, v_next, action_idx, reward, done, q_target,
        offline=True, cql_weight=0.5,
    )
    assert torch.isfinite(total)
    assert "cql_loss" in losses and torch.isfinite(torch.tensor(losses["cql_loss"]))


def test_invalid_action_index_raises():
    q, v, v_next, action_idx, reward, done, q_target = _base_inputs()
    bad_action = action_idx.clone()
    bad_action[0] = N + 3
    with pytest.raises(ValueError, match="越界"):
        _call(q, v, v_next, bad_action, reward, done, q_target)
