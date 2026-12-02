"""
训练损失函数

Stage 1: 行为克隆 — stage1_loss
Stage 2: Oracle 蒸馏 — distill_loss
Stage 3: 离线 IQL — iql_loss

设计要点（Policy Head 重构后）：
  - Stage1 / Stage2 / Stage3 的 BC、KL、AWR 全部作用在**独立 policy logits** 上
    （policy_logits is not None 时）；没有 policy head 的旧模型自动退回 Q 值，
    保持向后兼容。
  - Q 值只做价值跟踪（IQL 的 Q/V/CQL + 双 value 分支），不再被当成动作 logits。
  - 不同阶段之间共享的候选打分约定：非法候选为 -inf，行内至少一个合法候选。

数值稳定性约定：
  - 输入含 NaN/Inf 时**不静默替换成 1e3**：计数写入 nonfinite_inputs 并打 WARNING；
  - 返回的 loss dict 始终包含 "loss_finite"，Trainer 据此跳过该 step，
    避免 NaN 梯度污染参数。
"""
from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn.functional as F

from rinshan.constants import GAMMA, IQL_EXPECTILE, CQL_WEIGHT, DISTILL_TEMP, BELIEF_WAIT_WEIGHT

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────
# 公共辅助
# ─────────────────────────────────────────────

def _select_logits(
    q: Optional[torch.Tensor],
    policy_logits: Optional[torch.Tensor],
) -> torch.Tensor:
    """BC/蒸馏/AWR 的候选打分来源：有政策头用政策头，否则退回 Q（向后兼容）。"""
    if policy_logits is not None:
        if q is not None and tuple(q.shape) != tuple(policy_logits.shape):
            raise ValueError(
                f"policy_logits shape={tuple(policy_logits.shape)} 与 q shape="
                f"{tuple(q.shape)} 不一致"
            )
        return policy_logits
    if q is None:
        raise ValueError("loss 需要 q 或 policy_logits 之一，但两者都是 None")
    return q


def _nonfinite_count(*tensors: Optional[torch.Tensor]) -> int:
    """统计输入中 NaN/Inf 的元素个数（用于诊断，不修改输入）。"""
    count = 0
    for t in tensors:
        if t is None or not torch.is_tensor(t):
            continue
        if not t.is_floating_point():
            continue
        count += int((~torch.isfinite(t.detach())).sum().item())
    return count


def _finalize_total(total: torch.Tensor, losses: dict, name: str) -> tuple[torch.Tensor, dict]:
    """
    校验 total 是否有限；非有限时计入 loss_finite=False 并 WARNING。

    非有限值不会静默变成 1e3：替换为 0 只用于让该 step 的 backward 安全，
    真正的保护是 Trainer 看到 loss_finite=False 后跳过该 step 的参数更新。
    """
    finite = bool(torch.isfinite(total.detach()).all().item())
    losses["loss_finite"] = finite
    if not finite:
        logger.warning(
            "[%s] non-finite loss detected (total=%s); step will be skipped",
            name, total.detach().cpu().tolist(),
        )
        total = torch.nan_to_num(total, nan=0.0, posinf=0.0, neginf=0.0)
    losses["total"] = float(total.detach().cpu())
    return total, losses


def _masked_q_std(q: Optional[torch.Tensor]) -> float:
    """候选 Q 的合法动作内标准差均值（诊断用；-inf 非法候选不参与）。"""
    if q is None:
        return 0.0
    with torch.no_grad():
        valid = torch.isfinite(q)
        count = valid.sum(dim=-1).clamp(min=1)
        q_f = torch.where(valid, q.float(), torch.zeros_like(q.float()))
        mean = q_f.sum(dim=-1, keepdim=True) / count.unsqueeze(-1)
        var = torch.where(valid, (q_f - mean).pow(2), torch.zeros_like(q_f)).sum(dim=-1) / count
        # 单候选行 var=0，不影响均值
        return float(var.clamp(min=0).sqrt().mean().detach().cpu())


def _policy_entropy(logits: Optional[torch.Tensor]) -> float:
    """合法候选上的策略熵均值（诊断用；非法候选 -inf 不参与）。"""
    if logits is None:
        return 0.0
    with torch.no_grad():
        logp = F.log_softmax(logits.float(), dim=-1)
        p = logp.exp()
        # -inf 位置 p=0，0*log(0) 需特殊处理，否则 NaN
        ent = -(torch.where(p > 0, p * logp, torch.zeros_like(p))).sum(dim=-1)
        return float(ent.mean().detach().cpu())


def _sanitize(t: torch.Tensor, clip: float) -> torch.Tensor:
    """NaN/±Inf → 边界值，再 clip，避免 Bellman target 爆炸。"""
    t = torch.nan_to_num(t.float(), nan=0.0, posinf=clip, neginf=-clip)
    return t.clamp(-clip, clip)


# ─────────────────────────────────────────────
# 公共辅助：Belief + Wait loss（Stage1 和 Stage2 共用）
# ─────────────────────────────────────────────

def belief_and_wait_loss(
    belief_logits: Optional[torch.Tensor],   # (B, 34, 3)
    wait_logits:   Optional[torch.Tensor],   # (B, 34, 3)
    actual_hands:  Optional[torch.Tensor],   # (B, 34, 3)
    opp_wait_tiles: Optional[torch.Tensor],  # (B, 34, 3)
    opp_tenpai_mask: Optional[torch.Tensor], # (B, 3)
    belief_weight: float = 0.3,
    wait_weight: float   = BELIEF_WAIT_WEIGHT,
    belief_pos_weight: float = 1.0,          # 正样本权重，>1 时强调有牌的召回
) -> tuple[torch.Tensor, dict]:
    """
    独立的 Belief + Wait 损失，供 Stage1 和 Stage2 复用。
    返回 (total_loss_tensor, loss_dict)。
    total_loss_tensor 为 0 时表示没有可计算的 loss。
    """
    device = (belief_logits if belief_logits is not None else wait_logits).device
    total = torch.zeros(1, device=device, dtype=torch.float32).squeeze()
    losses: dict = {}

    # 手牌 Belief BCE（支持 pos_weight 平衡正负样本）
    if belief_logits is not None and actual_hands is not None:
        target = (actual_hands > 0).float()
        if belief_pos_weight != 1.0:
            pw = torch.tensor(belief_pos_weight,
                              dtype=belief_logits.dtype,
                              device=belief_logits.device)
            b_loss = F.binary_cross_entropy_with_logits(
                belief_logits, target, pos_weight=pw
            )
        else:
            b_loss = F.binary_cross_entropy_with_logits(belief_logits, target)
        losses["belief"] = b_loss.item()
        total = total + belief_weight * b_loss

    # 待张 Wait BCE（只对 tenpai 对手计算）
    if wait_logits is not None and opp_wait_tiles is not None:
        if opp_tenpai_mask is not None:
            mask = opp_tenpai_mask.unsqueeze(1).expand_as(wait_logits)  # (B, 34, 3)
            if mask.any():
                w_loss = F.binary_cross_entropy_with_logits(
                    wait_logits[mask.bool()],
                    opp_wait_tiles[mask.bool()].float(),
                )
                losses["wait"] = w_loss.item()
                total = total + wait_weight * w_loss
        else:
            w_loss = F.binary_cross_entropy_with_logits(
                wait_logits, opp_wait_tiles.float()
            )
            losses["wait"] = w_loss.item()
            total = total + wait_weight * w_loss

    return total, losses


# ─────────────────────────────────────────────
# Stage 1：行为克隆损失
# ─────────────────────────────────────────────

def stage1_loss(
    q: Optional[torch.Tensor] = None,   # (B, N) Q 值（无 policy head 时的后备 logits）
    action_idx: Optional[torch.Tensor] = None,  # (B,) 人类选择的动作 index
    policy_logits: Optional[torch.Tensor] = None,  # (B, N) 独立策略头 logits（优先）
    belief_logits: Optional[torch.Tensor] = None,
    wait_logits: Optional[torch.Tensor] = None,
    actual_hands: Optional[torch.Tensor] = None,
    opp_wait_tiles: Optional[torch.Tensor] = None,
    opp_tenpai_mask: Optional[torch.Tensor] = None,
    aux_preds: Optional[dict]     = None,
    aux_targets: Optional[dict]   = None,
    belief_weight: float = 1.0,       # 提高：BC loss ~0.4，belief loss ~0.55
                                        # weight=1.0 让 belief 梯度与 BC 同量级
    wait_weight: float   = BELIEF_WAIT_WEIGHT,
    aux_weight: float    = 1.0,
    belief_pos_weight: float = 2.4,     # 平衡正负样本：有牌频率29% vs 无牌71%
) -> tuple[torch.Tensor, dict]:
    """
    行为克隆损失：BC 主损失 + Belief/Wait 辅助 + AuxHead 辅助

    BC 的 cross-entropy 作用在 policy_logits（有 policy head 时）或 q（向后兼容）。
    """
    if action_idx is None:
        raise ValueError("stage1_loss 需要 action_idx")
    logits = _select_logits(q, policy_logits)
    losses: dict = {}
    losses["nonfinite_inputs"] = _nonfinite_count(logits, belief_logits, wait_logits,
                                                  actual_hands, opp_wait_tiles)

    # 主损失（BC）
    action_loss = F.cross_entropy(logits, action_idx)
    losses["action"] = action_loss.item()
    losses["policy_loss"] = action_loss.item()
    total = action_loss

    # Belief + Wait（复用公共函数）
    has_belief = belief_logits is not None and actual_hands is not None
    has_wait   = wait_logits is not None and opp_wait_tiles is not None
    if has_belief or has_wait:
        bw_loss, bw_dict = belief_and_wait_loss(
            belief_logits=belief_logits if has_belief else None,
            wait_logits=wait_logits if has_wait else None,
            actual_hands=actual_hands,
            opp_wait_tiles=opp_wait_tiles,
            opp_tenpai_mask=opp_tenpai_mask,
            belief_weight=belief_weight,
            wait_weight=wait_weight,
            belief_pos_weight=belief_pos_weight,
        )
        total = total + bw_loss
        losses.update(bw_dict)

    # 辅助任务损失
    if aux_preds is not None and aux_targets is not None:
        from rinshan.constants import AUX_WEIGHTS
        for k, pred in aux_preds.items():
            if k not in aux_targets:
                continue
            tgt = aux_targets[k]
            if k == "shanten":
                a_loss = F.cross_entropy(pred, tgt.long())
            else:
                a_loss = F.binary_cross_entropy_with_logits(pred, tgt.float())
            w = AUX_WEIGHTS.get(k, 0.1)
            losses[f"aux_{k}"] = a_loss.item()
            total = total + aux_weight * w * a_loss

    losses["q_std"] = _masked_q_std(q)
    losses["policy_entropy"] = _policy_entropy(logits)
    return _finalize_total(total, losses, "stage1")


# ─────────────────────────────────────────────
# Stage 2：Oracle 蒸馏损失
# ─────────────────────────────────────────────

def distill_loss(
    student_q: Optional[torch.Tensor] = None,   # (B, N) 学生 Q 值（无 policy head 时的后备）
    oracle_q: Optional[torch.Tensor] = None,    # (B, N) Oracle Q 值（no_grad）
    action_idx: Optional[torch.Tensor] = None,  # (B,) 人类动作
    temperature: float = DISTILL_TEMP,
    distill_weight: float = 1.0,
    bc_weight: float = 0.5,
    policy_logits: Optional[torch.Tensor] = None,        # 学生独立策略头 logits（优先）
    oracle_policy_logits: Optional[torch.Tensor] = None, # Oracle 策略头 logits（若有）
) -> tuple[torch.Tensor, dict]:
    """
    Oracle 蒸馏损失 = KL(student || oracle) + BC 交叉熵

    学生侧（policy_logits 优先，退回 student_q）与 Oracle 侧
    （oracle_policy_logits 优先，退回 oracle_q）都在候选打分空间做 softmax。
    """
    if action_idx is None:
        raise ValueError("distill_loss 需要 action_idx")
    if oracle_q is None and oracle_policy_logits is None:
        raise ValueError("distill_loss 需要 oracle_q 或 oracle_policy_logits 之一")
    student_logits = _select_logits(student_q, policy_logits)
    teacher_logits = oracle_policy_logits if oracle_policy_logits is not None else oracle_q
    losses: dict = {}
    losses["nonfinite_inputs"] = _nonfinite_count(student_logits, teacher_logits)

    # Oracle 软标签：把 -inf 的非法动作替换成极大负数再 softmax，
    # 避免 softmax 输出精确 0 导致 kl_div 出现 0*log(0)=nan
    oracle_safe = teacher_logits.detach().float().masked_fill(
        teacher_logits.detach() == float("-inf"), -1e9
    )
    oracle_probs = F.softmax(oracle_safe / max(temperature, 1e-6), dim=-1)   # (B, N)

    # 学生同样做安全替换，避免 log(0)
    student_safe = student_logits.float().masked_fill(
        student_logits == float("-inf"), -1e9
    )
    student_log_probs = F.log_softmax(student_safe / max(temperature, 1e-6), dim=-1)

    # KL 散度：学生分布 → Oracle 分布
    kl_loss = F.kl_div(student_log_probs, oracle_probs, reduction='batchmean')
    # 限幅：KL 无上界，少量 bad batch 可以把单步 loss 炸到几十甚至几百，
    # 导致权重被持续污染。10.0 约为正常收敛值的 20x，足以保留真实梯度信号。
    kl_loss = kl_loss.clamp(max=10.0)
    losses["kl"] = kl_loss.item()

    # 行为克隆（硬标签，防止蒸馏偏离真实分布太远）
    bc_loss = F.cross_entropy(student_logits, action_idx)
    losses["bc"] = bc_loss.item()
    losses["policy_loss"] = bc_loss.item()

    total = distill_weight * kl_loss + bc_weight * bc_loss
    losses["q_std"] = _masked_q_std(student_q)
    losses["policy_entropy"] = _policy_entropy(student_logits)
    return _finalize_total(total, losses, "stage2/distill")


# ─────────────────────────────────────────────
# Stage 3：离线 IQL 损失
# ─────────────────────────────────────────────

def iql_loss(
    q: torch.Tensor,              # (B, N) 当前总 Q 值
    v: torch.Tensor,              # (B,) 当前总 V 值
    v_next: torch.Tensor,         # (B,) 下一状态总 V 值（目标网络）
    action_idx: torch.Tensor,     # (B,) 执行的动作
    reward: torch.Tensor,         # (B,) 总 shaped reward
    done: torch.Tensor,           # (B,) bool，是否终止
    q_target: torch.Tensor,       # (B,) 总 Q target（来自当前状态的 target 网络）
    policy_logits: Optional[torch.Tensor] = None,  # (B, N) 独立策略头 logits（优先）
    gamma: float = GAMMA,
    expectile: float = IQL_EXPECTILE,
    cql_weight: float = CQL_WEIGHT,
    v_weight: float = 1.0,
    offline: bool = True,
    reward_clip: float = 20.0,
    value_clip: float = 50.0,
    bc_weight: float = 0.0,
    adv_clip: float = 20.0,
    awr_temperature: float = 3.0,
    awr_max_weight: float = 20.0,
    q_game: Optional[torch.Tensor] = None,
    v_game: Optional[torch.Tensor] = None,
    v_next_game: Optional[torch.Tensor] = None,
    reward_game: Optional[torch.Tensor] = None,
    q_target_game: Optional[torch.Tensor] = None,
    q_hand: Optional[torch.Tensor] = None,
    v_hand: Optional[torch.Tensor] = None,
    v_next_hand: Optional[torch.Tensor] = None,
    reward_hand: Optional[torch.Tensor] = None,
    q_target_hand: Optional[torch.Tensor] = None,
    game_expectile: Optional[float] = None,
    hand_expectile: Optional[float] = None,
    game_reward_weight: float = 1.0,
    hand_reward_weight: float = 1.0,
) -> tuple[torch.Tensor, dict]:
    """
    IQL（Implicit Q-Learning）损失 + GRP 2.0 双 value 分解

    基础部分：
    1. 总 Q/V Bellman 与 expectile
    2. game 分支：负责长期整场名次价值
    3. hand 分支：负责局内得失点价值
    4. CQL：保守约束（只约束 Q 值，不影响策略头）
    5. AWR：advantage-weighted BC，作用在 policy logits（无 policy head 时退回 Q）

    关键结构修正：
      - Bellman target = reward + γ·V(s') 与动作无关 → 只用于 Q/V 的价值跟踪；
      - 动作偏好由独立 policy head 表达：weights=exp(adv/τ).clamp(max=w)，
        adv=(q_target-v).detach()，loss = -(weights * logp(a|s)).mean()；
      - done=True 的样本 Bellman target 只由 reward 构成（下方断言强制）。

    RIICHI 专项逻辑已全部移除：立直数据由模拟器/重标注在数据侧解决，
    训练侧不再有针对 RIICHI token 的偏置/豁免/margin 逻辑。
    """
    B = int(q.shape[0])
    losses: dict = {}

    # ── 形状/接口校验（显式失败，避免静默错位）────────────────────
    if action_idx.shape[0] != B:
        raise ValueError(f"action_idx batch={action_idx.shape[0]} 与 q batch={B} 不一致")
    if done.shape[0] != B:
        raise ValueError(f"done batch={done.shape[0]} 与 q batch={B} 不一致")
    if int(action_idx.min()) < 0 or int(action_idx.max()) >= q.shape[-1]:
        raise ValueError(
            f"action_idx 越界: min={int(action_idx.min())} max={int(action_idx.max())} "
            f"候选数={q.shape[-1]}"
        )
    done = done.bool()

    losses["nonfinite_inputs"] = _nonfinite_count(q, v, v_next, reward, q_target, policy_logits)

    # ── 数值保护：reward / value clip，避免 Bellman target 爆炸 ──
    reward = _sanitize(reward, reward_clip)
    v = _sanitize(v, value_clip)
    v_next = _sanitize(v_next, value_clip)
    q_taken = _sanitize(q.gather(1, action_idx.unsqueeze(1)).squeeze(1), value_clip)
    q_target = _sanitize(q_target, value_clip)

    # ── 1. Q-Loss: Bellman 残差（只对 taken action 回归）──────────
    v_next_masked = torch.where(done, torch.zeros_like(v_next), v_next)
    q_target_bellman = (reward + gamma * v_next_masked).detach().clamp(-value_clip, value_clip)

    # 需求 E：done 样本的 next state 不参与 Bellman（target 只由 reward 构成）
    if done.any():
        lhs = q_target_bellman[done]
        rhs = reward[done]
        if not torch.allclose(lhs, rhs, atol=1e-5, rtol=0.0):
            raise AssertionError(
                "done 样本的 Bellman target 必须等于 reward（next state 不得参与）: "
                f"max|diff|={(lhs - rhs).abs().max().item():.3e}"
            )

    q_loss = F.mse_loss(q_taken, q_target_bellman)
    losses["q_loss"] = float(q_loss.detach().cpu())

    # ── 2. V-Loss: Expectile 回归（当前状态 target Q，而不是 next-state Q）──
    adv = (q_target.detach() - v).clamp(-value_clip, value_clip)
    v_loss_vec = torch.where(
        adv >= 0,
        expectile       * adv.pow(2),
        (1 - expectile) * adv.pow(2),
    )
    v_loss = v_loss_vec.mean()
    losses["v_loss"] = float(v_loss.detach().cpu())

    # ── 3. 双 value 分支损失（GRP 2.0 完全体）─────────────────────
    branch_total = torch.zeros((), device=q.device)
    if all(x is not None for x in (q_game, v_game, v_next_game, reward_game, q_target_game)):
        q_game_taken = _sanitize(q_game.gather(1, action_idx.unsqueeze(1)).squeeze(1), value_clip)
        reward_game_s = _sanitize(reward_game, reward_clip)
        v_game_s = _sanitize(v_game, value_clip)
        v_next_game = _sanitize(v_next_game, value_clip)
        q_target_game = _sanitize(q_target_game, value_clip)
        q_game_bellman = (
            reward_game_s * game_reward_weight
            + gamma * torch.where(done, torch.zeros_like(v_next_game), v_next_game)
        ).detach().clamp(-value_clip, value_clip)
        q_game_loss = F.mse_loss(q_game_taken, q_game_bellman)
        game_tau = expectile if game_expectile is None else game_expectile
        adv_game = (q_target_game.detach() - v_game_s).clamp(-value_clip, value_clip)
        v_game_loss = torch.where(
            adv_game >= 0,
            game_tau * adv_game.pow(2),
            (1 - game_tau) * adv_game.pow(2),
        ).mean()
        branch_total = branch_total + q_game_loss + v_weight * v_game_loss
        losses["q_game_loss"] = float(q_game_loss.detach().cpu())
        losses["v_game_loss"] = float(v_game_loss.detach().cpu())

    if all(x is not None for x in (q_hand, v_hand, v_next_hand, reward_hand, q_target_hand)):
        q_hand_taken = _sanitize(q_hand.gather(1, action_idx.unsqueeze(1)).squeeze(1), value_clip)
        reward_hand_s = _sanitize(reward_hand, reward_clip)
        v_hand_s = _sanitize(v_hand, value_clip)
        v_next_hand = _sanitize(v_next_hand, value_clip)
        q_target_hand = _sanitize(q_target_hand, value_clip)
        q_hand_bellman = (
            reward_hand_s * hand_reward_weight
            + gamma * torch.where(done, torch.zeros_like(v_next_hand), v_next_hand)
        ).detach().clamp(-value_clip, value_clip)
        q_hand_loss = F.mse_loss(q_hand_taken, q_hand_bellman)
        hand_tau = expectile if hand_expectile is None else hand_expectile
        adv_hand = (q_target_hand.detach() - v_hand_s).clamp(-value_clip, value_clip)
        v_hand_loss = torch.where(
            adv_hand >= 0,
            hand_tau * adv_hand.pow(2),
            (1 - hand_tau) * adv_hand.pow(2),
        ).mean()
        branch_total = branch_total + q_hand_loss + v_weight * v_hand_loss
        losses["q_hand_loss"] = float(q_hand_loss.detach().cpu())
        losses["v_hand_loss"] = float(v_hand_loss.detach().cpu())

    # ── 4. CQL：只看 Q 值；对非法动作的 -inf 做屏蔽，否则 logsumexp 变 nan/inf ──
    cql = torch.zeros((), device=q.device)
    if offline and cql_weight > 0:
        q_safe = torch.nan_to_num(q.float(), nan=-1e9, neginf=-1e9, posinf=value_clip)
        cql = (q_safe.logsumexp(dim=-1) - q_taken)
        cql = torch.nan_to_num(cql, nan=0.0, posinf=value_clip, neginf=-value_clip).clamp(
            -value_clip, value_clip
        ).mean()
        losses["cql_loss"] = float(cql.detach().cpu())

    # ── 5. AWR / BC anchor：作用在 policy logits 上的加权 BC ──────
    bc_loss = torch.zeros((), device=q.device)
    policy_logits_for_diag = _select_logits(q, policy_logits)
    if bc_weight > 0:
        logits_safe = torch.nan_to_num(
            policy_logits_for_diag.float(), nan=-1e9, neginf=-1e9, posinf=value_clip
        )
        log_probs = F.log_softmax(logits_safe, dim=-1)
        taken_log_prob = log_probs.gather(1, action_idx.unsqueeze(1)).squeeze(1)
        adv_for_policy = (q_target.detach() - v.detach()).clamp(-adv_clip, adv_clip)
        weights = torch.exp(adv_for_policy / max(awr_temperature, 1e-6)).clamp(max=awr_max_weight)
        bc_loss = -(weights * taken_log_prob).mean()
        losses["bc_loss"] = float(bc_loss.detach().cpu())
        losses["awr_weight_mean"] = float(weights.detach().mean().cpu())
    losses["policy_loss"] = float(bc_loss.detach().cpu())

    # ── 6. 诊断：Q 值与策略分布是否被压平 ─────────────────────────
    losses["q_std"] = _masked_q_std(q)
    losses["q_mean"] = float(q[torch.isfinite(q)].mean().detach().cpu()) \
        if torch.isfinite(q).any() else 0.0
    losses["policy_entropy"] = _policy_entropy(policy_logits_for_diag)
    losses["adv_mean"] = float(adv.mean().detach().cpu())
    losses["done_ratio"] = float(done.float().mean().detach().cpu())

    total = (
        q_loss + v_weight * v_loss + branch_total
        + cql_weight * cql + bc_weight * bc_loss
    )
    return _finalize_total(total, losses, "stage3/iql")


# ─────────────────────────────────────────────
# 工具：期望 Q 目标（用于 V-Loss 中的 q_target）
# ─────────────────────────────────────────────

@torch.no_grad()
def compute_q_target(
    target_model_output,   # RinshanOutput from target model
    action_idx: torch.Tensor,
) -> torch.Tensor:
    """
    从目标网络的输出中提取执行动作的 Q 值
    用于 IQL 的 V-Loss 中的 q_target
    """
    B = action_idx.shape[0]
    q_t = target_model_output.q   # (B, N)
    return q_t[torch.arange(B, device=action_idx.device), action_idx]
