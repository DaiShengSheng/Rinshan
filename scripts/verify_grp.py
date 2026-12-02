"""
verify_grp.py — 校验 GRP 2.0 奖励填充结果（round key 是否含 honba / 是否广播 / 分布）

用途：重新标注数据并运行 fill_grp_rewards.py 之后，用它确认：
  1. 奖励组 key = (game_id, player_id, round_wind, round_num, honba)，
     一个 round 组内只有最后一个 action 携带奖励（无广播）；
  2. 没有被旧实现的 (round_wind, round_num) 合并掉的 honba 变体；
  3. GRP reward 分布 / 裁剪比例（默认阈值 200）以及 hand_reward 与
     round_delta_score/1000 是否一致；
  4. 每局 final_rank 是否完整且是合法排列。

Usage:
  python scripts/verify_grp.py --data data/annotated_grp/
  python scripts/verify_grp.py --data data/annotated_grp/ --limit 20 --reward-clip 200
  python scripts/verify_grp.py --data data/annotated_grp/ --json   # 机器可读输出

退出码：发现结构性问题（广播/多奖励/终局名次非法）时为 1，否则 0。
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

_EPS = 1e-12


@dataclass
class _Stats:
    files:                int = 0
    lines:                int = 0
    games:                int = 0
    round_groups:         int = 0
    round_groups_legacy:  int = 0          # 按旧口径 (rw, rn) 合并后的组数
    rounds_with_honba:    int = 0
    groups_unfilled:      int = 0          # 组内没有任何 hand_reward 字段（未填充）
    groups_multi_game_rw: int = 0          # 同一组内出现多个 grp_reward 非零（广播/重复）
    groups_multi_hand_rw: int = 0
    groups_hand_mismatch: int = 0          # 最后 action 的 hand_reward != round_delta/1000
    reward_events:        int = 0          # |grp_reward| > eps 的 action 数
    reward_values:        list = field(default_factory=list)
    clip_threshold:       float = 200.0
    clipped:              int = 0
    games_rank_ok:        int = 0
    games_rank_missing:   int = 0
    games_rank_invalid:   int = 0
    bad_lines:            int = 0

    def add_reward(self, value: float) -> None:
        self.reward_events += 1
        self.reward_values.append(value)
        if abs(value) > self.clip_threshold:
            self.clipped += 1


def _percentile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    idx = min(len(sorted_vals) - 1, max(0, int(round(q * (len(sorted_vals) - 1)))))
    return sorted_vals[idx]


def _collect_file(path: Path, stats: _Stats) -> None:
    """解析单个 jsonl，更新统计。"""
    groups: dict[tuple, list[dict]] = defaultdict(list)
    game_ranks: dict[str, dict[int, int]] = defaultdict(dict)
    legacy_keys: set[tuple] = set()      # 旧口径 (game, player, rw, rn)

    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    stats.bad_lines += 1
                    continue
                stats.lines += 1

                gid = str(d.get("game_id", "?"))
                pid = int(d.get("player_id", 0))
                rw  = int(d.get("round_wind", 0))
                rn  = int(d.get("round_num", 1))
                hb  = int(d.get("honba", 0))
                groups[(gid, pid, rw, rn, hb)].append(d)
                legacy_keys.add((gid, pid, rw, rn))
                if "final_rank" in d and d["final_rank"] is not None:
                    game_ranks[gid].setdefault(pid, int(d["final_rank"]))
    except Exception as e:  # 文件级错误必须显式记录
        print(f"[!] 读取失败 {path}: {e}")
        stats.bad_lines += 1
        return

    stats.files += 1
    for gid in {gid for (gid, *_rest) in groups}:
        stats.games += 1
    stats.round_groups += len(groups)
    stats.round_groups_legacy += len(legacy_keys)

    for gkey, ds in groups.items():
        ds = list(ds)
        if gkey[4] > 0:
            stats.rounds_with_honba += 1
        n_grp = sum(1 for d in ds if abs(float(d.get("grp_reward", 0.0) or 0.0)) > _EPS)
        n_hand = sum(1 for d in ds if abs(float(d.get("hand_reward", 0.0) or 0.0)) > _EPS)
        filled = any("hand_reward" in d for d in ds)
        if not filled:
            stats.groups_unfilled += 1
        if n_grp > 1:
            stats.groups_multi_game_rw += 1
        if n_hand > 1:
            stats.groups_multi_hand_rw += 1

        for d in ds:
            value = float(d.get("grp_reward", 0.0) or 0.0)
            if abs(value) > _EPS:
                stats.add_reward(value)

        # hand_reward 应与最后一个 action 的 round_delta_score/1000 一致
        last = ds[-1]
        if filled:
            delta = float(last.get("round_delta_score", 0) or 0) / 1000.0
            if abs(float(last.get("hand_reward", 0.0) or 0.0) - delta) > 1e-6:
                stats.groups_hand_mismatch += 1

    # final_rank 完整性（每局 4 家、合法排列）
    for gid, ranks in game_ranks.items():
        if len(ranks) != 4:
            stats.games_rank_missing += 1
        elif sorted(ranks.values()) != [0, 1, 2, 3]:
            stats.games_rank_invalid += 1
        else:
            stats.games_rank_ok += 1


def main() -> int:
    parser = argparse.ArgumentParser(description="校验 GRP 2.0 奖励填充结果")
    parser.add_argument("--data", "-d", required=True, help="已填充 grp_reward 的 .jsonl 目录")
    parser.add_argument("--limit", "-n", type=int, default=None, help="只检查前 N 个文件")
    parser.add_argument("--reward-clip", type=float, default=200.0,
                        help="裁剪阈值，用于统计超出比例（默认 200）")
    parser.add_argument("--json", action="store_true", help="输出机器可读 JSON")
    args = parser.parse_args()

    root = Path(args.data)
    if not root.is_dir():
        print(f"[!] 目录不存在: {root}")
        return 2
    files = sorted(root.rglob("*.jsonl"))
    if args.limit:
        files = files[:args.limit]
    if not files:
        print(f"[!] {root}（含子目录）下没有 .jsonl 文件")
        return 2

    stats = _Stats(clip_threshold=float(args.reward_clip))
    for path in files:
        _collect_file(path, stats)

    values = sorted(stats.reward_values)
    abs_vals = sorted(abs(v) for v in values)
    n = len(abs_vals)
    report = {
        "files":                stats.files,
        "lines":                stats.lines,
        "games":                stats.games,
        "bad_lines":            stats.bad_lines,
        "round_groups":         stats.round_groups,
        "round_groups_legacy":  stats.round_groups_legacy,
        "legacy_merged_groups": max(0, stats.round_groups - stats.round_groups_legacy),
        "rounds_with_honba":    stats.rounds_with_honba,
        "groups_unfilled":      stats.groups_unfilled,
        "groups_multi_grp_reward":  stats.groups_multi_game_rw,
        "groups_multi_hand_reward": stats.groups_multi_hand_rw,
        "groups_hand_mismatch": stats.groups_hand_mismatch,
        "reward_events":        stats.reward_events,
        "reward_mean_abs":      (sum(abs_vals) / n) if n else 0.0,
        "reward_max_abs":       abs_vals[-1] if n else 0.0,
        "reward_p01":           _percentile(values, 0.01),
        "reward_p50":           _percentile(values, 0.50),
        "reward_p99":           _percentile(values, 0.99),
        "clip_threshold":       stats.clip_threshold,
        "clipped":              stats.clipped,
        "clip_ratio":           (stats.clipped / n) if n else 0.0,
        "games_rank_ok":        stats.games_rank_ok,
        "games_rank_missing":   stats.games_rank_missing,
        "games_rank_invalid":   stats.games_rank_invalid,
    }

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(f"{'='*64}")
        print(f"GRP reward 校验: {root}")
        print(f"{'─'*64}")
        print(f"files={report['files']}  lines={report['lines']:,}  games={report['games']:,}"
              f"  bad_lines={report['bad_lines']}")
        print(f"round groups (含 honba) = {report['round_groups']:,} ; "
              f"旧口径 (rw,rn) 组数 = {report['round_groups_legacy']:,} ; "
              f"honba 变体 = {report['rounds_with_honba']:,}")
        print(f"未填充组 = {report['groups_unfilled']:,} ; "
              f"多 grp_reward 组 = {report['groups_multi_grp_reward']:,} ; "
              f"多 hand_reward 组 = {report['groups_multi_hand_reward']:,} ; "
              f"hand_reward 不一致 = {report['groups_hand_mismatch']:,}")
        print(f"reward events = {report['reward_events']:,} | "
              f"mean|r| = {report['reward_mean_abs']:.3f} | "
              f"max|r| = {report['reward_max_abs']:.3f} | "
              f"p01/p50/p99 = {report['reward_p01']:.2f}/"
              f"{report['reward_p50']:.2f}/{report['reward_p99']:.2f}")
        print(f"clip({report['clip_threshold']:.1f}) = {report['clipped']:,} "
              f"({report['clip_ratio']*100:.2f}%)")
        print(f"final_rank ok/missing/invalid = "
              f"{report['games_rank_ok']}/{report['games_rank_missing']}/"
              f"{report['games_rank_invalid']}")
        print(f"{'='*64}")

    problems = []
    if report["groups_multi_grp_reward"] > 0:
        problems.append(f"{report['groups_multi_grp_reward']} 个 round 组内存在多个 grp_reward（广播/重复）")
    if report["groups_multi_hand_reward"] > 0:
        problems.append(f"{report['groups_multi_hand_reward']} 个 round 组内存在多个 hand_reward")
    if report["groups_hand_mismatch"] > 0:
        problems.append(f"{report['groups_hand_mismatch']} 个组的 hand_reward 与 round_delta_score 不一致")
    if report["games_rank_invalid"] > 0:
        problems.append(f"{report['games_rank_invalid']} 局 final_rank 非法")
    if report["games_rank_missing"] > 0:
        problems.append(f"{report['games_rank_missing']} 局缺少完整 final_rank")
    if report["groups_unfilled"] > 0:
        problems.append(f"{report['groups_unfilled']} 个 round 组未填充奖励（是否还没跑 fill_grp_rewards.py？）")
    if report["clip_ratio"] > 0.0:
        print(f"[warn] {report['clip_ratio']*100:.2f}% 的 GRP reward 超过裁剪阈值 "
              f"{report['clip_threshold']:.1f}，已被 fill 脚本裁剪；可调大 --reward-clip")
    for msg in problems:
        print(f"[!] {msg}")

    fatal = (report["groups_multi_grp_reward"] > 0
             or report["groups_multi_hand_reward"] > 0
             or report["groups_hand_mismatch"] > 0
             or report["games_rank_invalid"] > 0)
    return 1 if fatal else 0


if __name__ == "__main__":
    sys.exit(main())
