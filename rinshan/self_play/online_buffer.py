"""
OnlineBuffer — 自对弈数据 → 训练样本的实时转换缓冲区

把 Arena / Rust SelfPlay 产出的 GameRecord（mjai 事件流 + 终局分数）解析为
(s, a, r, s', done) 五元组，供 Stage 4 在线 IQL 训练直接消费。

奖励设计（与离线 GRP 2.0 / dataset.py 的 Stage3 读取口径一致）：
  - 每条 Transition = (s_t, a_t, r_t, s_{t+1}, done_t)；
    s_{t+1} 是该座位（player_id）的下一个决策点，允许跨局。
  - 局内奖励 r_hand：某座位在第 k 局的 **最后一次决策** → 下一局（或终局）
    的第一次决策，这条 Transition 上记 r_hand = delta_k / score_scale；
    同一局内的其余 Transition 记 0。这样每局的局内得失点不会丢失，
    且每局奖励只记一次（与离线数据的 GRP 2.0 落点完全一致）。
  - 若某座位在若干局内没有决策点（异常牌谱），这些局的 delta 会累加到
    下一次边界 Transition，保证奖励不丢。
  - 终局奖励 r_game：每个座位整场最后一条 Transition（done=True）记
    rank_reward（一位 +rank_scale*3 … 四位 -rank_scale*3）；同时把
    「终局分数 - 初始 25000 - 逐局 deltas 之和」的差额并入 r_hand
    （供托返还 / 返点等终局结算），从而保证每个座位恒有：
        Σ r = (final_score - 25000) / score_scale + rank_reward
  - 训练侧同时使用 reward（总）、reward_game、reward_hand 三个字段，
    与 Stage3 IQL 的双 value 分支对齐。
"""
from __future__ import annotations

import logging
import random
from collections import deque
from dataclasses import dataclass
from typing import Iterator, Optional

import torch

from rinshan.data.annotation import Annotation
from rinshan.data.encoder import GameEncoder
from rinshan.engine.simulator import MjaiSimulator
from rinshan.self_play.arena import GameRecord

logger = logging.getLogger(__name__)


# 顺位奖励表（0=一位，3=四位）
_RANK_REWARD = [3.0, 1.0, -1.0, -3.0]

# 初始点数（天凤 / 雀魂都是 25000 起）
_INIT_SCORE = 25_000

# collate 后 Stage3/4 Trainer 必须存在的字段（用于显式断言，避免旧接口静默漏字段）
_BATCH_REQUIRED_KEYS = (
    "tokens",
    "candidate_mask",
    "pad_mask",
    "belief_tokens",
    "belief_pad_mask",
    "action_idx",
    "next_tokens",
    "next_candidate_mask",
    "next_pad_mask",
    "next_belief_tokens",
    "next_belief_pad_mask",
    "reward",
    "reward_game",
    "reward_hand",
    "done",
)


@dataclass
class Transition:
    """一条 (s, a, r, s', done) 训练样本"""
    encoded:      dict           # 当前状态编码
    next_encoded: Optional[dict] # 下一决策点编码（terminal 时是零化 dummy）
    reward:       float          # reward_game + reward_hand
    done:         bool
    reward_game:  float = 0.0    # 整场价值分支（终局顺位奖励）
    reward_hand:  float = 0.0    # 局内得失点分支
    game_id:      str   = ""
    player_id:    int   = -1


class OnlineBuffer:
    """
    环形缓冲区：存储 Transition，支持随机采样 mini-batch。

    Args:
        capacity:       最多保留的 Transition 数量
        encoder:        GameEncoder 实例（复用）
        rank_scale:     顺位奖励的缩放系数
        score_scale:    局内分差奖励的缩放系数（分 / score_scale）
        reward_clip:    仅用于统计「越过裁剪阈值」的比例（真正裁剪在 loss 里做，
                        阈值应与 TrainerConfig.reward_clip 保持一致）
    """

    def __init__(
        self,
        capacity: int = 50_000,
        encoder: Optional[GameEncoder] = None,
        rank_scale: float = 1.0,
        score_scale: float = 1000.0,
        reward_clip: float = 200.0,
        simulator: Optional[MjaiSimulator] = None,
    ):
        assert capacity > 0, f"capacity must be positive, got {capacity}"
        assert score_scale > 0, f"score_scale must be positive, got {score_scale}"
        self.capacity    = capacity
        self.encoder     = encoder or GameEncoder()
        self.rank_scale  = rank_scale
        self.score_scale = score_scale
        self.reward_clip = float(reward_clip)
        self.simulator   = simulator or MjaiSimulator()
        self._buf: deque[Transition] = deque(maxlen=capacity)

        # ingest 统计（用于训练日志，便于发现数据异常）
        self.n_ingested_records   = 0
        self.n_ingested_kyokus    = 0
        self.n_empty_kyokus       = 0   # 解析不出任何决策点的局（异常日志）
        self.n_terminal_adjusts   = 0   # 终局分数与逐局 deltas 不一致的座位数
        self.n_missing_decision   = 0   # 整场没有任何决策点的座位数

    # ──────────────────────────────────────────────────────────
    # 写入接口
    # ──────────────────────────────────────────────────────────

    def ingest_record(self, record: GameRecord) -> int:
        """
        从一场对局 GameRecord 中解析所有决策点并写入缓冲区。

        每条 Transition 的 reward 记账见模块 docstring；返回写入的 Transition 数。
        """
        self._validate_record(record)
        game_id      = record.game_id
        ranks        = [int(r) for r in record.ranks]
        final_scores = [int(s) for s in record.final_scores]
        rank_rewards = [_RANK_REWARD[r] * self.rank_scale for r in ranks]

        kyokus = self._parse_kyokus(record)

        # ── 逐座位序列：[(kyoku_idx, encoded), ...] 按时间顺序 ──────────
        seat_seqs: dict[int, list[tuple[int, dict]]] = {seat: [] for seat in range(4)}
        for k_idx, ky in enumerate(kyokus):
            for seat in range(4):
                for ann in ky["by_seat"][seat]:
                    seat_seqs[seat].append((k_idx, self.encoder.encode(ann)))

        # 每局每个座位的局内奖励（分 → 缩放后的 reward）
        kyoku_hand = [
            [float(d[seat]) / self.score_scale for seat in range(4)]
            for d in (ky["deltas"] for ky in kyokus)
        ]

        n_written = 0
        new_transitions: list[Transition] = []   # 先攒齐再整体写入，失败时不污染 buffer
        for seat in range(4):
            seq = seat_seqs[seat]
            if not seq:
                # 正常牌谱不会出现；显式记录，方便发现事件流损坏
                self.n_missing_decision += 1
                logger.warning("%s: seat %d 没有任何决策点，跳过该座位", game_id, seat)
                continue

            consumed_until = 0   # 已分配到 Transition 上的 kyoku 左闭边界
            for i in range(1, len(seq)):
                k_prev, enc_prev = seq[i - 1]
                k_next, enc_next = seq[i]

                # 跨局时才给「上一局」的奖励：prev 是 k_prev 局的最后一次决策
                r_hand = 0.0
                if k_next != k_prev:
                    r_hand = sum(kyoku_hand[k][seat] for k in range(consumed_until, k_next))
                    consumed_until = k_next

                new_transitions.append(Transition(
                    encoded      = enc_prev,
                    next_encoded = enc_next,
                    reward       = r_hand,
                    done         = False,
                    reward_game  = 0.0,
                    reward_hand  = r_hand,
                    game_id      = game_id,
                    player_id    = seat,
                ))
                n_written += 1

            # ── 终局：最后一条决策 → dummy next，done=True ─────────────
            _, enc_last = seq[-1]
            r_hand = sum(kyoku_hand[k][seat] for k in range(consumed_until, len(kyokus)))

            # 终局结算差额（供托/返点等）：保证 Σr 与真实终局分数一致
            expected_hand = (final_scores[seat] - _INIT_SCORE) / self.score_scale
            total_hand    = sum(kyoku_hand[k][seat] for k in range(len(kyokus)))
            terminal_adjust = expected_hand - total_hand
            if abs(terminal_adjust) > 1e-9:
                self.n_terminal_adjusts += 1
                logger.debug(
                    "%s: seat %d 终局结算差额 %.6f（deltas 与 final_scores 不一致）",
                    game_id, seat, terminal_adjust,
                )
            r_hand += terminal_adjust

            r_game = rank_rewards[seat]
            new_transitions.append(Transition(
                encoded      = enc_last,
                next_encoded = _dummy_next_encoded(enc_last),
                reward       = r_game + r_hand,
                done         = True,
                reward_game  = r_game,
                reward_hand  = r_hand,
                game_id      = game_id,
                player_id    = seat,
            ))
            n_written += 1

        self._buf.extend(new_transitions)
        self.n_ingested_records += 1
        return n_written

    def ingest_records(self, records: list[GameRecord]) -> int:
        total = 0
        for r in records:
            total += self.ingest_record(r)
        return total

    # ──────────────────────────────────────────────────────────
    # 读取接口
    # ──────────────────────────────────────────────────────────

    def sample_batch(self, batch_size: int) -> Optional[dict]:
        """
        随机采样一个 mini-batch，返回已 stack 的 tensor dict。
        若缓冲区样本数不足 batch_size，返回 None。
        """
        if len(self._buf) < batch_size:
            return None

        samples = random.sample(list(self._buf), batch_size)
        return _collate_transitions(samples)

    def iter_batches(self, batch_size: int, n_batches: int) -> Iterator[dict]:
        """连续采样 n_batches 个 mini-batch（用于训练循环）"""
        for _ in range(n_batches):
            batch = self.sample_batch(batch_size)
            if batch is not None:
                yield batch

    @property
    def size(self) -> int:
        return len(self._buf)

    @property
    def transitions(self) -> list[Transition]:
        """返回当前缓冲区快照（调试 / 单测用）"""
        return list(self._buf)

    def reward_stats(self) -> dict:
        """
        统计缓冲区 reward 分布与裁剪比例（不做任何裁剪，仅报告）。

        Returns: dict(mean_abs, max_abs, p95_abs, n, clip_threshold, clip_ratio)
        """
        rewards = [t.reward for t in self._buf]
        if not rewards:
            return {
                "n": 0, "mean_abs": 0.0, "max_abs": 0.0, "p95_abs": 0.0,
                "clip_threshold": self.reward_clip, "clip_ratio": 0.0,
            }
        abs_r = sorted(abs(r) for r in rewards)
        n = len(abs_r)
        n_over = sum(1 for r in abs_r if r > self.reward_clip)
        return {
            "n": n,
            "mean_abs": sum(abs_r) / n,
            "max_abs": abs_r[-1],
            "p95_abs": abs_r[min(n - 1, int(0.95 * n))],
            "clip_threshold": self.reward_clip,
            "clip_ratio": n_over / n,
        }

    def __repr__(self) -> str:
        return f"OnlineBuffer(size={self.size}/{self.capacity})"

    # ──────────────────────────────────────────────────────────
    # 内部：GameRecord → 逐局解析
    # ──────────────────────────────────────────────────────────

    @staticmethod
    def _validate_record(record: GameRecord) -> None:
        """显式校验 GameRecord，避免字段缺失时静默写出错误样本"""
        gid = getattr(record, "game_id", "?")
        kyoku_logs = getattr(record, "kyoku_logs", None)
        if not isinstance(kyoku_logs, list) or not kyoku_logs:
            raise ValueError(f"{gid}: GameRecord.kyoku_logs 为空，无法构造训练样本")
        final_scores = getattr(record, "final_scores", None)
        ranks        = getattr(record, "ranks", None)
        if not isinstance(final_scores, (list, tuple)) or len(final_scores) != 4:
            raise ValueError(f"{gid}: final_scores 必须是长度 4 的列表，实际 {final_scores!r}")
        if not isinstance(ranks, (list, tuple)) or len(ranks) != 4:
            raise ValueError(f"{gid}: ranks 必须是长度 4 的列表，实际 {ranks!r}")
        if sorted(int(r) for r in ranks) != [0, 1, 2, 3]:
            raise ValueError(f"{gid}: ranks 不是合法的 0..3 排列，实际 {ranks!r}")

    def _parse_kyokus(self, record: GameRecord) -> list[dict]:
        """
        把 GameRecord.kyoku_logs 拆成逐局块并用 MjaiSimulator 解析。

        返回 [{deltas: [d0..d3], start_scores: [s0..s3]|None, by_seat: {seat: [Annotation]}}]
        """
        sim = self.simulator
        kyokus: list[dict] = []

        for k_idx, events in enumerate(record.kyoku_logs):
            for block in _split_kyoku_blocks(events):
                try:
                    anns = sim.parse_game(block, game_id=record.game_id)
                except Exception as exc:  # 解析失败必须显式上抛，不能静默跳过
                    raise RuntimeError(
                        f"{record.game_id}: 第 {k_idx + 1} 个 kyoku 日志解析失败"
                    ) from exc

                if not anns:
                    self.n_empty_kyokus += 1
                    logger.warning(
                        "%s: 第 %d 个 kyoku 解析出 0 条标注（事件数=%d）",
                        record.game_id, k_idx + 1, len(block),
                    )

                by_seat: dict[int, list[Annotation]] = {seat: [] for seat in range(4)}
                for ann in anns:
                    seat = int(ann.player_id)
                    if seat not in by_seat:
                        raise ValueError(
                            f"{record.game_id}: 非法 player_id={seat}（应为 0..3）"
                        )
                    by_seat[seat].append(ann)

                kyokus.append({
                    "deltas":       _extract_kyoku_deltas(block),
                    "start_scores": _extract_kyoku_start_scores(block),
                    "by_seat":      by_seat,
                })

        if not kyokus:
            raise ValueError(f"{record.game_id}: kyoku_logs 中没有可解析的事件块")

        self.n_ingested_kyokus += len(kyokus)
        self._fill_missing_deltas(record, kyokus)
        return kyokus

    @staticmethod
    def _fill_missing_deltas(record: GameRecord, kyokus: list[dict]) -> None:
        """deltas 缺失时回退：下一局起始分 / 终局分 / annotation.round_delta_score"""
        final_scores = [int(s) for s in record.final_scores]
        for k, ky in enumerate(kyokus):
            deltas = ky["deltas"]
            if deltas is not None:
                continue

            start = ky["start_scores"]
            if start is None:
                # 最后手段：用该局标注回填的 round_delta_score
                deltas = [0, 0, 0, 0]
                for seat, seat_anns in ky["by_seat"].items():
                    if seat_anns:
                        deltas[seat] = int(seat_anns[-1].round_delta_score)
                ky["deltas"] = deltas
                ky["deltas_source"] = "annotations"
                logger.warning(
                    "%s: 第 %d 局缺少 deltas/start_scores，回退到 round_delta_score",
                    record.game_id, k + 1,
                )
                continue

            next_start = None
            for kk in kyokus[k + 1:]:
                if kk["start_scores"] is not None:
                    next_start = kk["start_scores"]
                    break
            end = next_start if next_start is not None else final_scores
            deltas = [int(end[i]) - int(start[i]) for i in range(4)]
            ky["deltas"] = deltas
            ky["deltas_source"] = "scores"
            logger.warning(
                "%s: 第 %d 局缺少显式 deltas，用起始分差回退", record.game_id, k + 1,
            )

        for k, ky in enumerate(kyokus):
            deltas = ky["deltas"]
            if not isinstance(deltas, (list, tuple)) or len(deltas) != 4:
                raise ValueError(
                    f"{record.game_id}: 第 {k + 1} 局 deltas 非法: {deltas!r}"
                )
            ky["deltas"] = [int(x) for x in deltas]


# ──────────────────────────────────────────────────────────────
# 事件流辅助
# ──────────────────────────────────────────────────────────────

def _split_kyoku_blocks(events: list[dict]) -> list[list[dict]]:
    """
    把一个 kyoku_logs 元素拆成单局事件块。

    GameRecord.kyoku_logs 通常已经是「每元素一局」；Rust dump / Python Arena
    都可能有整场塞进一个元素的情况，这里统一按 start_kyoku 边界切分，
    避免不同来源格式不一致导致奖励记账错误。首个 start_kyoku 之前的
    非对局事件（start_game 等）会被丢弃。
    """
    blocks: list[list[dict]] = []
    current: list[dict] = []
    for ev in events:
        if ev.get("type") == "start_kyoku":
            if current:
                # 只有已经包含过 start_kyoku 的块才是有效的一局
                if any(e.get("type") == "start_kyoku" for e in current):
                    blocks.append(current)
                current = []
        current.append(ev)
    if current and any(e.get("type") == "start_kyoku" for e in current):
        blocks.append(current)
    elif current:
        # 整段都没有 start_kyoku（数据异常）：仍然交给 simulator 解析，
        # 解析结果/统计会暴露问题，而不是静默丢数据
        blocks.append(current)
    return blocks


def _extract_kyoku_deltas(events: list[dict]) -> Optional[list[int]]:
    """从一局事件流中提取四家得分变化（hora / ryukyoku / end_kyoku）。"""
    for ev in reversed(events):
        etype = ev.get("type")
        if etype not in ("hora", "ryukyoku", "ryuukyoku", "end_kyoku"):
            continue
        deltas = ev.get("deltas")
        if isinstance(deltas, (list, tuple)) and len(deltas) == 4:
            return [int(x) for x in deltas]
    return None


def _extract_kyoku_start_scores(events: list[dict]) -> Optional[list[int]]:
    """从 start_kyoku 事件读取本局起始分数（用于 deltas 回退）。"""
    for ev in events:
        if ev.get("type") != "start_kyoku":
            continue
        scores = ev.get("scores")
        if isinstance(scores, (list, tuple)) and len(scores) == 4:
            return [int(x) for x in scores]
    return None


# ──────────────────────────────────────────────────────────────
# collate / 接口断言
# ──────────────────────────────────────────────────────────────

def _dummy_next_encoded(ref: dict) -> dict:
    """
    构造 terminal 用的 dummy next state：
      - tokens / action_idx / 各种 embedding 输入 → 全 0
      - pad_mask / belief_pad_mask → 全 True（整段都是 PAD）
      - candidate_mask → 全 False（没有合法候选）
      - is_done → True
    结构（含 aux_targets 的子键）与 ref 完全一致，保证 collate_fn 能 stack。
    """
    result: dict = {}
    for k, v in ref.items():
        if isinstance(v, dict):
            result[k] = {
                sk: (torch.zeros_like(sv) if torch.is_tensor(sv) else (
                    True if sk == "is_done" else (sv * 0 if isinstance(sv, (int, float)) else sv)
                ))
                for sk, sv in v.items()
            }
        elif torch.is_tensor(v):
            if k in ("pad_mask", "belief_pad_mask"):
                result[k] = torch.ones_like(v, dtype=torch.bool)
            elif k == "is_done":
                result[k] = torch.ones_like(v, dtype=torch.bool)
            else:
                result[k] = torch.zeros_like(v)
        else:
            result[k] = v
    return result


# 不需要 / 不应进入 next_* 的字段（reward 分支由 Transition 显式提供）
_NEXT_SKIP_KEYS = {
    "game_id", "player_id",
    "reward", "reward_game", "reward_hand", "is_done",
    "aux_targets", "actual_hands",
}


def _collate_transitions(samples: list[Transition]) -> dict:
    """把一组 Transition 合并为 batched tensor dict（Stage3/4 Trainer 输入格式）"""
    from rinshan.data.dataset import collate_fn

    current_batch = [s.encoded for s in samples]
    next_batch    = [
        s.next_encoded if s.next_encoded is not None else _dummy_next_encoded(s.encoded)
        for s in samples
    ]

    current_collated = collate_fn(current_batch)
    next_collated    = collate_fn(next_batch)

    result = dict(current_collated)

    # reward / done 以 Transition 的显式记账为准（覆盖 encoded 里可能残留的旧值）
    result["reward"]      = torch.tensor([s.reward      for s in samples], dtype=torch.float32)
    result["reward_game"] = torch.tensor([s.reward_game for s in samples], dtype=torch.float32)
    result["reward_hand"] = torch.tensor([s.reward_hand for s in samples], dtype=torch.float32)
    result["done"]        = torch.tensor([s.done        for s in samples], dtype=torch.bool)

    for k, v in next_collated.items():
        if k in _NEXT_SKIP_KEYS:
            continue
        result[f"next_{k}"] = v

    assert_batch_interface(result)
    return result


def assert_batch_interface(batch: dict) -> None:
    """断言 collate 结果满足 Stage3/4 Trainer 的接口约定（缺陷不静默）。"""
    missing = [k for k in _BATCH_REQUIRED_KEYS if k not in batch]
    if missing:
        raise AssertionError(
            f"online_buffer batch 缺少 Trainer 必需字段: {missing}"
            f"（现有字段: {sorted(batch.keys())}）"
        )

    done = batch["done"]
    n = int(batch["reward"].shape[0]) if torch.is_tensor(batch["reward"]) else -1
    if n <= 0:
        raise AssertionError(f"batch 为空或 reward 不是 tensor: {type(batch['reward'])}")
    if not torch.is_tensor(done) or done.dtype != torch.bool:
        raise AssertionError(f"batch['done'] 必须是 bool tensor，实际 {done.dtype}")
    if int(done.shape[0]) != n:
        raise AssertionError(f"done shape={tuple(done.shape)} 与 batch size={n} 不一致")

    for key in _BATCH_REQUIRED_KEYS:
        val = batch[key]
        if not torch.is_tensor(val):
            raise AssertionError(f"batch[{key!r}] 不是 tensor: {type(val)}")
        if int(val.shape[0]) != n:
            raise AssertionError(
                f"batch[{key!r}] batch 维={int(val.shape[0])} 与 reward={n} 不一致"
            )

    reward      = batch["reward"]
    reward_game = batch["reward_game"]
    reward_hand = batch["reward_hand"]
    if not torch.isfinite(reward).all():
        raise AssertionError("batch['reward'] 含 NaN/Inf")
    if not torch.allclose(reward, reward_game + reward_hand, atol=1e-5):
        raise AssertionError(
            "batch['reward'] != reward_game + reward_hand（双分支口径不一致）"
        )
