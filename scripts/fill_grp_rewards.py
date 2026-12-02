"""
fill_grp_rewards.py — 用训练好的 GRP 模型为 .jsonl 标注文件填充 grp_reward 字段

必须在 train_grp.py 训练完成后运行。

Usage:
  python scripts/fill_grp_rewards.py configs/grp.yaml
  python scripts/fill_grp_rewards.py --data data/annotated/ --grp checkpoints/grp/grp_best.pt --output data/annotated_grp/

关键设计：
  - 输出格式为 GRP 2.0：每个 round（以 round_wind/round_num/honba 为唯一键）内
    只有最后一个 action 保留 grp_reward 和 hand_reward，其余 action 均置 0.0。
    这与 dataset.py 的 Stage3 逻辑一致（跨局/终局时才结算 game reward）。
  - round key 必须包含 honba：旧实现只按 (round_wind, round_num) 分组，把同一局
    的不同本场混成同一个奖励组（实测 30.7% 的奖励组重复）。
  - 终局名次优先使用标注里的 final_rank（simulator 由 mjai 日志 end_kyoku
    final_scores 回填）；缺失时用各玩家逐局 round_delta_score 累加出终局分数再排名。
  - GRP reward 分布超出裁剪阈值时会被裁剪，但会统计并打印裁剪比例（不静默）。
  - 使用 spawn 上下文的 ProcessPoolExecutor，规避 Linux fork+CUDA 崩溃
  - 每个 worker 独立加载 GRP 到 CUDA，并行消化 CPU 瓶颈（JSON解析/tensor构建）
  - 每个文件内做 mega-batch forward，一次 kernel call 覆盖整文件所有游戏
  - 断点续跑：跳过已存在的输出文件

注意：
  convert_grp_rewards_to_v2.py 是历史迁移工具（用于将旧 1.0 广播格式数据转换为
  2.0 格式），新填充的数据直接是 2.0 格式，无需再运行该迁移脚本。
  analyze_grp_rewards.py 可用于验证填充结果：broadcast_round_ratio 应接近 0。
"""
from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass, fields
from pathlib import Path

import orjson

import torch

from rinshan.model.grp import GRP, RewardCalculator

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

_INIT_SCORE = 25_000


# ─────────────────────────────────────────────────────────────
# 统计
# ─────────────────────────────────────────────────────────────

@dataclass
class _FillStats:
    n_lines:                 int = 0
    n_games:                 int = 0
    n_rewards:               int = 0    # 实际写入的「局奖励」个数
    n_clipped:               int = 0    # 被裁剪的 grp_reward 个数
    sum_abs:                 float = 0.0
    max_abs:                 float = 0.0
    n_rank_mismatch:         int = 0    # 显式 final_rank 与 deltas 推导不一致的局数
    n_games_missing_rank:    int = 0    # 无法确定终局名次的局数（跳过填充）
    n_games_too_short:       int = 0    # 有效轮次 < 2 的局数（跳过）
    n_groups_unmapped:       int = 0    # 该玩家的 round 不在 GRP 帧序列中（跳过）

    def __iadd__(self, other: "_FillStats") -> "_FillStats":
        for f in fields(self):
            setattr(self, f.name, getattr(self, f.name) + getattr(other, f.name))
        return self

    @property
    def clip_ratio(self) -> float:
        return self.n_clipped / self.n_rewards if self.n_rewards else 0.0

    @property
    def mean_abs(self) -> float:
        return self.sum_abs / self.n_rewards if self.n_rewards else 0.0


@dataclass
class _RankInfo:
    ranks:     list[int]
    mismatch:  bool = False
    source:    str = "explicit"


# ─────────────────────────────────────────────────────────────
# 顶层函数（spawn worker 可以 pickle）
# ─────────────────────────────────────────────────────────────

def _process_file(args_tuple) -> _FillStats:
    """
    spawn worker 入口：每个 worker 进程独立加载 GRP 到 CUDA。
    用 args_tuple 传参以兼容 ProcessPoolExecutor.map。
    """
    in_path, out_path, grp_path, platform, reward_clip = args_tuple

    import torch
    from rinshan.model.grp import GRP, RewardCalculator

    device = "cuda" if torch.cuda.is_available() else "cpu"
    grp = GRP()
    ckpt = torch.load(grp_path, map_location=device, weights_only=True)
    grp.load_state_dict(ckpt["model"])
    grp = grp.to(device).eval()
    rc = RewardCalculator(grp, platform=platform)
    rc.pts = rc.pts.to(device)

    return _fill_file_impl(Path(in_path), Path(out_path), rc, reward_clip=reward_clip)


# ─────────────────────────────────────────────────────────────
# 数据口径辅助
# ─────────────────────────────────────────────────────────────

def _round_key(d: dict) -> tuple[int, int, int]:
    """round 唯一键：必须含 honba（旧实现漏掉 honba 导致奖励组重复）。"""
    return (
        int(d.get("round_wind", 0)),
        int(d.get("round_num", 1)),
        int(d.get("honba", 0)),
    )


def _ranks_from_scores(scores: list[int]) -> list[int]:
    """终局分数 → 名次（0=一位）；同分按座位顺序，与 simulator 一致。"""
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    ranks = [0] * 4
    for rank, seat in enumerate(order):
        ranks[seat] = rank
    return ranks


def _unrotate_scores(scores: list[int], pid: int) -> list[int]:
    """把「以 pid 为 0 号位」的旋转分数还原成绝对座位顺序。"""
    return list(scores[4 - pid:]) + list(scores[:4 - pid])


def _collect_game_rounds(lines: list[dict]) -> tuple[dict, dict]:
    """
    以 game 为单位收集「每局一帧」的 GRP 输入，以及各玩家逐局得分变化。

    Returns:
      game_rounds:  {gid: {rkey: [grand_kyoku, honba, kyotaku, s0/1e4..s3/1e4]}}
      game_deltas:  {gid: {"deltas": [d0..d3], "seen": set((rkey,pid)),
                           "seats": set(pid)}}
    """
    game_rounds: dict[str, dict] = {}
    game_deltas: dict[str, dict] = {}

    for d in lines:
        gid = str(d.get("game_id", ""))
        pid = int(d.get("player_id", 0))
        if not (0 <= pid <= 3):
            continue
        rw, rn, hb = _round_key(d)
        rkey = (rw, rn, hb)

        rounds = game_rounds.setdefault(gid, {})
        if rkey not in rounds:
            scores = d.get("scores", [_INIT_SCORE] * 4)
            if not isinstance(scores, (list, tuple)) or len(scores) != 4:
                continue
            abs_s = _unrotate_scores([int(x) for x in scores], pid)
            rounds[rkey] = [
                float(rw * 4 + rn - 1),
                float(hb),
                float(d.get("kyotaku", 0)),
                abs_s[0] / 1e4, abs_s[1] / 1e4, abs_s[2] / 1e4, abs_s[3] / 1e4,
            ]

        ent = game_deltas.setdefault(
            gid, {"deltas": [0, 0, 0, 0], "seen": set(), "seats": set()}
        )
        ent["seats"].add(pid)
        rk = (rkey, pid)
        if rk not in ent["seen"]:
            ent["seen"].add(rk)
            ent["deltas"][pid] += int(d.get("round_delta_score", 0) or 0)

    return game_rounds, game_deltas


def _resolve_final_ranks(lines: list[dict],
                         game_deltas: dict | None = None) -> tuple[dict[str, _RankInfo], int]:
    """
    解析每局真实终局名次：
      - 显式 final_rank 完整（4 家都有）→ 使用显式值（由真实 end_kyoku.final_scores 回填）
      - 否则用逐局 round_delta_score 累加终局分数推导名次
    两种口径都可用时交叉校验，返回不一致局数。
    """
    explicit: dict[str, dict[int, int]] = defaultdict(dict)
    for d in lines:
        gid = str(d.get("game_id", ""))
        fr = d.get("final_rank")
        if fr is None:
            continue
        pid = int(d.get("player_id", 0))
        if 0 <= pid <= 3:
            explicit[gid].setdefault(pid, int(fr))

    if game_deltas is None:
        _, game_deltas = _collect_game_rounds(lines)

    result: dict[str, _RankInfo] = {}
    n_mismatch = 0
    gids = set(explicit) | set(game_deltas)
    for gid in gids:
        exp = explicit.get(gid, {})
        delta_info = game_deltas.get(gid)
        deltas     = delta_info["deltas"] if delta_info else [0, 0, 0, 0]
        seen_seats = delta_info["seats"] if delta_info else set()

        computed = None
        if len(seen_seats) == 4:
            computed = _ranks_from_scores(
                [_INIT_SCORE + int(x) for x in deltas]
            )

        if len(exp) == 4 and sorted(exp.values()) == [0, 1, 2, 3]:
            ranks = [exp[i] for i in range(4)]
            mismatch = computed is not None and ranks != computed
            if mismatch:
                n_mismatch += 1
            result[gid] = _RankInfo(ranks=ranks, mismatch=mismatch, source="explicit")
        elif computed is not None:
            # 显式 final_rank 缺失 / 非法（不是 0..3 排列）→ 用终局分数推导
            if len(exp) == 4:
                n_mismatch += 1
            result[gid] = _RankInfo(ranks=computed, source="computed")
        # 否则无法确定终局名次：调用方跳过并计数

    return result, n_mismatch


# ─────────────────────────────────────────────────────────────
# 单文件填充
# ─────────────────────────────────────────────────────────────

def _fill_file_impl(in_path: Path, out_path: Path, reward_calc,
                    reward_clip: float = 200.0) -> _FillStats:
    """
    为一个 .jsonl 文件填写 grp_reward。

    整个文件所有游戏所有前缀序列打成一个 mega-batch，只做一次 GRP forward；
    reward 按 (round_wind, round_num, honba) 分组落到每局最后一个 action 上。
    """
    stats = _FillStats()
    lines: list[dict] = []
    with open(in_path, "rb") as f:          # rb + orjson: ~3x faster than json
        for raw in f:
            raw = raw.strip()
            if raw:
                try:
                    lines.append(orjson.loads(raw))
                except Exception:
                    pass
    if not lines:
        return stats

    device = next(reward_calc.grp.parameters()).device
    pts    = reward_calc.pts.to(device)

    # ── 以 game 为单位聚合（round key 含 honba）────────────────────
    game_rounds, game_deltas = _collect_game_rounds(lines)
    final_ranks, n_mismatch = _resolve_final_ranks(lines, game_deltas)
    stats.n_rank_mismatch += n_mismatch

    # ── 构建 mega-batch（每局一份前缀序列，4 个玩家共用）────────────
    all_seqs:     list[torch.Tensor] = []
    game_meta:    list[tuple] = []        # (gid, sorted_rkeys, final_rank_info, start, end)
    for gid, rounds in game_rounds.items():
        rank_info = final_ranks.get(gid)
        if rank_info is None:
            stats.n_games_missing_rank += 1
            continue
        rkeys = sorted(rounds.keys())     # 3-tuple 字典序 == 实际局顺序
        if len(rkeys) < 2:
            stats.n_games_too_short += 1
            continue

        frames_t = torch.tensor(
            [rounds[k] for k in rkeys], dtype=torch.float64, device=device
        )
        T = frames_t.shape[0]
        start = len(all_seqs)
        for t in range(1, T + 1):
            all_seqs.append(frames_t[:t])
        game_meta.append((gid, rkeys, rank_info, start, len(all_seqs)))
        stats.n_games += 1

    if not all_seqs:
        return stats

    # ── 一次 mega-batch forward ────────────────────────────────────
    with torch.no_grad():
        all_logits = reward_calc.grp(all_seqs)
        all_matrix = reward_calc.grp.calc_matrix(all_logits)  # (N_prefixes, 4, 4)

    # ── 按 (game, player) 把每个 round 的奖励写回最后一个 action ────
    line_round   = [ _round_key(d) for d in lines ]
    group_idxs: dict[tuple, dict] = defaultdict(lambda: defaultdict(list))
    for i, d in enumerate(lines):
        gid = str(d.get("game_id", ""))
        pid = int(d.get("player_id", 0))
        group_idxs[gid][pid].append(i)

    for gid, rkeys, rank_info, start, end in game_meta:
        rank_probs = all_matrix[start:end]          # (T, 4, 4)
        rewards_by_pid: dict[int, list[float]] = {}
        for pid in range(4):
            # GRP 排名概率矩阵的 player 维是绝对座位顺序（帧分数已还原成绝对顺序）
            exp_pts = (rank_probs[:, pid, :].double() * pts).sum(dim=-1)   # (T,)
            final_pt = pts[rank_info.ranks[pid]].to(exp_pts.device)
            all_pts  = torch.cat([exp_pts, final_pt.unsqueeze(0)])
            raw = (all_pts[1:] - all_pts[:-1]).cpu().tolist()
            clipped = [
                max(-reward_clip, min(reward_clip, float(r))) for r in raw
            ]
            stats.n_clipped += sum(1 for r in raw if abs(r) > reward_clip)
            stats.n_rewards += len(raw)
            stats.sum_abs   += sum(abs(r) for r in raw)
            stats.max_abs    = max(stats.max_abs, max((abs(r) for r in raw), default=0.0))
            rewards_by_pid[pid] = clipped

        for pid, idxs in group_idxs.get(gid, {}).items():
            rewards = rewards_by_pid.get(pid, [])
            round_to_reward = {
                rkey: rewards[j]
                for j, rkey in enumerate(rkeys)
                if j < len(rewards)
            }
            # 按 round key（含 honba）分组：每局只有最后一个 action 保留非零值
            by_round: dict[tuple, list[int]] = defaultdict(list)
            for i in idxs:
                by_round[line_round[i]].append(i)

            for rkey, ridxs in by_round.items():
                ridxs.sort()
                grp_r = round_to_reward.get(rkey)
                if grp_r is None:
                    # 不在 GRP 帧序列里的 round（例如该玩家数据里多出的局）→ 显式计数
                    stats.n_groups_unmapped += 1
                    continue
                for i in ridxs[:-1]:
                    lines[i]["grp_reward"]  = 0.0
                    lines[i]["hand_reward"] = 0.0
                last_i = ridxs[-1]
                lines[last_i]["grp_reward"]  = float(grp_r)
                lines[last_i]["hand_reward"] = float(
                    lines[last_i].get("round_delta_score", 0.0) or 0.0
                ) / 1000.0

    stats.n_lines = len(lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        for d in lines:
            f.write(orjson.dumps(d))
            f.write(b"\n")

    return stats


# ─────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config",      nargs="?", help="grp.yaml 配置文件")
    parser.add_argument("--data",   "-d", default=None)
    parser.add_argument("--grp",    "-g", default=None)
    parser.add_argument("--output", "-o", default=None)
    parser.add_argument("--platform",     default=None, choices=["tenhou", "jantama"])
    parser.add_argument("--workers", "-w", type=int, default=None, help="并行 worker 数（默认 8）")
    parser.add_argument("--limit",   "-n", type=int, default=None,
                        help="只处理前 N 个文件（smoke 用）")
    parser.add_argument("--reward-clip", type=float, default=None,
                        help="GRP reward 裁剪阈值（默认 200；会打印裁剪比例）")
    args = parser.parse_args()

    if args.config:
        import yaml
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if args.data     is None: args.data     = cfg.get("data_dir", None)
        if args.grp      is None:
            # 优先读 grp_ckpt，没有再回退到 save_dir/grp_best.pt
            if "grp_ckpt" in cfg:
                args.grp = cfg["grp_ckpt"]
            else:
                args.grp = str(Path(cfg.get("save_dir", "checkpoints/grp")) / "grp_best.pt")
        if args.platform is None: args.platform = cfg.get("platform", "tenhou")
        if args.workers  is None: args.workers  = int(cfg.get("fill_workers", 8))
        if args.reward_clip is None:
            args.reward_clip = float(cfg.get("reward_clip", 200.0))
    if args.platform is None: args.platform = "tenhou"
    if args.workers  is None: args.workers  = 8
    if args.reward_clip is None: args.reward_clip = 200.0

    for name, val in [("--data", args.data), ("--grp", args.grp), ("--output", args.output)]:
        if not val:
            parser.error(f"{name} 是必填项")

    in_dir  = Path(args.data)
    out_dir = Path(args.output)
    files   = sorted(in_dir.rglob("*.jsonl"))
    if args.limit:
        files = files[:args.limit]
    todo    = [p for p in files if not (out_dir / p.relative_to(in_dir)).exists()]
    logger.info("Total: %d | Done: %d | Todo: %d", len(files), len(files) - len(todo), len(todo))
    logger.info("Workers: %d  (spawn, each loads GRP onto CUDA independently)", args.workers)
    logger.info("GRP reward clip: %.1f（超出阈值的 reward 会被裁剪并统计）", args.reward_clip)

    if not todo:
        logger.info("Nothing to do.")
        return

    task_args = [
        (str(p), str(out_dir / p.relative_to(in_dir)), args.grp,
         args.platform, float(args.reward_clip))
        for p in todo
    ]

    total = _FillStats()
    completed = 0

    # spawn 上下文：每个 worker 是全新 Python 进程，不继承 CUDA 状态，不会崩溃
    spawn_ctx = mp.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=spawn_ctx) as pool:
        futures = {pool.submit(_process_file, a): a[0] for a in task_args}
        for fut in as_completed(futures):
            try:
                total += fut.result()
            except Exception as e:
                logger.warning("Failed %s: %s", futures[fut], e)
            completed += 1
            if completed % 50 == 0 or completed == len(todo):
                logger.info("  %d/%d files — %d rewards filled (%d clipped)",
                            completed, len(todo), total.n_rewards, total.n_clipped)

    logger.info(
        "Done. files=%d games=%d lines=%d rewards=%d | |r| mean=%.3f max=%.3f | "
        "clip(%.1f)=%d (%.2f%%) | rank_mismatch=%d missing_rank_games=%d "
        "too_short_games=%d unmapped_round_groups=%d",
        completed, total.n_games, total.n_lines, total.n_rewards,
        total.mean_abs, total.max_abs, args.reward_clip,
        total.n_clipped, total.clip_ratio * 100.0,
        total.n_rank_mismatch, total.n_games_missing_rank,
        total.n_games_too_short, total.n_groups_unmapped,
    )
    if total.n_clipped > 0:
        logger.warning(
            "%d/%d (%.2f%%) 个 GRP reward 超过裁剪阈值 %.1f，已被裁剪；"
            "如需保留完整分布请调大 --reward-clip",
            total.n_clipped, total.n_rewards, total.clip_ratio * 100.0,
            args.reward_clip,
        )
    if total.n_rank_mismatch > 0:
        logger.warning(
            "%d 局显式 final_rank 与逐局 deltas 推导结果不一致；"
            "已优先使用显式 final_rank（真实终局分数）",
            total.n_rank_mismatch,
        )


if __name__ == "__main__":
    main()
