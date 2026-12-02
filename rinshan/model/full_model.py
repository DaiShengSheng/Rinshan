"""
RinshanModel — 完整推理模型

将 BeliefNetwork + PolicyTransformer + QVHead + AuxHeads 组合在一起
训练时各阶段可以单独使用不同的组件组合
推理时只需要 RinshanModel.react()
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn

from .transformer import PolicyTransformer, TransformerConfig
from .belief     import BeliefNetwork
from .qv_head    import QVHead, CandidatePolicyHead, sample_action
from .aux_head   import AuxHeads
from rinshan.constants import (
    DEFAULT_TEMPERATURE, DEFAULT_TOP_P, MAX_CANDIDATES_LEN
)

# checkpoint 架构版本：
#   1 / 缺失 → 旧架构（无独立 policy head，无元数据保证）
#   2        → 可选独立 policy head；Trainer.save 写入完整 config 元数据
# 加载方必须拒绝高于当前实现版本的 checkpoint，避免静默降级。
RINSHAN_ARCH_VERSION = 2


@dataclass
class RinshanOutput:
    q:            torch.Tensor             # (B, MAX_CANDIDATES)  总 Q 值
    v:            torch.Tensor             # (B,)  总状态价值
    q_game:       torch.Tensor             # (B, MAX_CANDIDATES)  整场价值分支 Q
    q_hand:       torch.Tensor             # (B, MAX_CANDIDATES)  局内价值分支 Q
    v_game:       torch.Tensor             # (B,) 整场状态价值
    v_hand:       torch.Tensor             # (B,) 局内状态价值
    policy_logits: Optional[torch.Tensor]  # (B, MAX_CANDIDATES)  独立 policy head 输出（无则为 None）
    belief_probs:  Optional[torch.Tensor]  # (B, 34, 3)  手牌信念概率（已 sigmoid，供推理）
    belief_logits: Optional[torch.Tensor]  # (B, 34, 3)  手牌信念 logits（用于 BCE loss）
    wait_logits:   Optional[torch.Tensor]  # (B, 34, 3)  待张预测 logits
    wait_probs:    Optional[torch.Tensor]  # (B, 34, 3)  待张概率（已 sigmoid，供推理）
    belief_vec:   Optional[torch.Tensor]   # (B, BELIEF_DIM)  信念向量
    aux_preds:    Optional[dict]           # 辅助任务预测
    encode:       torch.Tensor             # (B, S, dim)  Transformer 输出（供 loss 计算）


class RinshanModel(nn.Module):
    """
    完整的 Rinshan 模型

    Args:
        transformer_cfg: Transformer 配置（规模、dim、层数等）
        use_belief:  是否启用 Belief Network（默认 True）
        use_aux:     是否启用辅助任务头（默认 True，仅训练阶段有意义）
        use_policy_head: 是否启用独立候选策略头（默认 False，旧 checkpoint 兼容）。
            新训练应在 config 中显式 use_policy_head: true；
            checkpoint 会把该配置写入 config 元数据，加载时据此构造模型。
    """

    def __init__(
        self,
        transformer_cfg: Optional[TransformerConfig] = None,
        use_belief: bool = True,
        use_aux: bool = True,
        gradient_checkpointing: bool = False,
        use_policy_head: bool = False,
    ):
        super().__init__()
        if transformer_cfg is None:
            transformer_cfg = TransformerConfig()
        self.cfg = transformer_cfg
        self.use_policy_head = bool(use_policy_head)

        self.transformer = PolicyTransformer(transformer_cfg, gradient_checkpointing=gradient_checkpointing)
        self.qv_head     = QVHead(transformer_cfg.dim, transformer_cfg.dropout)
        self.policy_head = CandidatePolicyHead(transformer_cfg.dim, transformer_cfg.dropout) \
                           if use_policy_head else None
        self.belief_net  = BeliefNetwork() if use_belief else None
        self.aux_heads   = AuxHeads(transformer_cfg.dim, transformer_cfg.dropout) \
                           if use_aux else None

    def forward(
        self,
        tokens: torch.Tensor,                           # (B, S) main sequence
        candidate_mask: torch.Tensor,                   # (B, MAX_CANDIDATES) bool
        pad_mask: Optional[torch.Tensor] = None,        # (B, S) bool
        belief_tokens: Optional[torch.Tensor] = None,   # (B, S') public-info sequence for the Belief Net
        belief_pad_mask: Optional[torch.Tensor] = None,
        known_absent: Optional[torch.Tensor] = None,    # (B, 34, 3) hard absence constraints
        compute_aux: bool = False,
    ) -> RinshanOutput:

        # ── Belief Network ──────────────────────────────────────────────
        belief_vec    = None
        belief_logits = None
        wait_logits   = None
        belief_memory = None
        if self.belief_net is not None and belief_tokens is not None:
            belief_vec, belief_logits, wait_logits, belief_memory = self.belief_net(
                belief_tokens, belief_pad_mask, known_absent
            )

        # ── Policy Transformer (belief cross-attention inside each block) ─
        encode = self.transformer(tokens, belief_memory, pad_mask)

        # ── QV Head ────────────────────────────────────────────────────
        q, v, q_game, q_hand, v_game, v_hand = self.qv_head(encode, candidate_mask)

        # ── 独立 Policy Head（可选）────────────────────────────────────
        policy_logits = None
        if self.policy_head is not None:
            policy_logits = self.policy_head(encode, candidate_mask)

        # ── Aux Heads (computed on demand during training) ──────────────
        aux_preds = None
        if self.aux_heads is not None and compute_aux:
            aux_preds = self.aux_heads(encode)

        return RinshanOutput(
            q=q, v=v,
            q_game=q_game, q_hand=q_hand,
            v_game=v_game, v_hand=v_hand,
            policy_logits=policy_logits,
            belief_probs=torch.sigmoid(belief_logits) if belief_logits is not None else None,
            belief_logits=belief_logits,
            wait_logits=wait_logits,
            wait_probs=torch.sigmoid(wait_logits) if wait_logits is not None else None,
            belief_vec=belief_vec,
            aux_preds=aux_preds,
            encode=encode,
        )

    @torch.inference_mode()
    def react(
        self,
        tokens: torch.Tensor,
        candidate_mask: torch.Tensor,
        pad_mask: Optional[torch.Tensor] = None,
        belief_tokens: Optional[torch.Tensor] = None,
        belief_pad_mask: Optional[torch.Tensor] = None,
        known_absent: Optional[torch.Tensor] = None,
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        greedy: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        推理接口：返回 (actions, q_values)

        actions: (B,) 每个样本选择的动作 index（相对于 candidate_mask）
                有 policy head 时按 policy_logits 采样，否则退回 Q 值采样
                （旧 checkpoint + 自对弈 smoke 仍可用）
        q_values: (B, MAX_CANDIDATES) 完整 Q 值，用于记录和分析
        """
        out = self.forward(
            tokens, candidate_mask, pad_mask,
            belief_tokens, belief_pad_mask, known_absent,
            compute_aux=False,
        )
        logits = out.policy_logits if out.policy_logits is not None else out.q
        actions = sample_action(logits, temperature, top_p, greedy)
        return actions, out.q

    def architecture_config(self) -> dict:
        """返回 checkpoint 元数据所需的架构描述（供 Trainer.save/加载校验使用）。"""
        return {
            "arch_version": RINSHAN_ARCH_VERSION,
            "use_policy_head": self.use_policy_head,
            "use_belief": self.belief_net is not None,
            "use_aux": self.aux_heads is not None,
            "vocab_size": int(self.cfg.vocab_size),
            "dim": int(self.cfg.dim),
            "n_layers": int(self.cfg.n_layers),
            "n_heads": int(self.cfg.n_heads),
            "max_seq_len": int(self.cfg.max_seq_len),
        }

    def count_parameters(self) -> dict[str, int]:
        def count(module):
            return sum(p.numel() for p in module.parameters() if p.requires_grad)

        result = {"transformer": count(self.transformer), "qv_head": count(self.qv_head)}
        if self.policy_head:
            result["policy_head"] = count(self.policy_head)
        if self.belief_net:
            result["belief_net"] = count(self.belief_net)
        if self.aux_heads:
            result["aux_heads"] = count(self.aux_heads)
        result["total"] = sum(result.values())
        return result
