"""
train_grp.py — 训练 GRP（局结果预测器）

GRP 是整个奖励体系的基础，必须最先训练。
训练数据：从 .jsonl 标注文件中提取游戏进程特征序列。

Usage:
  python scripts/train_grp.py \\
      --data    data/annotated/   \\
      --save    checkpoints/grp/  \\
      --epochs  30                \\
      --batch   256               \\
      --lr      1e-3

关键修复（相对旧实现）：
  - 轮次 key 必须是 (round_wind, round_num, honba)：旧实现只用 (round_wind,
    round_num)，把同一局的多个本场（honba）合并，导致 30.7% 的奖励组重复。
  - 终局名次改用真实终局数据：优先使用标注里的 final_rank（由 simulator 根据
    mjai 日志 end_kyoku.final_scores 回填），否则用逐局 round_delta_score 累加
    出终局分数再排名；两者都可用时会交叉校验并统计不一致数量。
  - 缓存带版本号：数据格式变化后自动重建，不会误用旧缓存。
"""
from __future__ import annotations

import argparse
import json
import logging
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import Dataset, DataLoader

from rinshan.model.grp import GRP

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# 数据集缓存版本：解析逻辑/字段口径变化时 +1，旧缓存自动失效
_GRP_CACHE_VERSION = 2

# 初始点数
_INIT_SCORE = 25_000


# ─────────────────────────────────────────────
# 从 .jsonl 提取 GRP 训练数据
# ─────────────────────────────────────────────

def _ranks_from_scores(scores: list[int]) -> list[int]:
    """终局分数 → 名次（0=一位）；同分按座位顺序，与 simulator 保持一致。"""
    order = sorted(range(4), key=lambda i: (-scores[i], i))
    ranks = [0] * 4
    for rank, seat in enumerate(order):
        ranks[seat] = rank
    return ranks


def _round_key(d: dict) -> tuple[int, int, int]:
    """轮次唯一键：缺 honba 会把不同本场合并成同一局（旧 bug）。"""
    return (
        int(d.get("round_wind", 0)),
        int(d.get("round_num", 1)),
        int(d.get("honba", 0)),
    )


def _parse_one_file(path: Path) -> dict:
    """
    子进程任务：解析单个 .jsonl 文件，返回该文件内所有游戏的局部数据。

    返回值:
      {game_id: {
          "rounds":      {(rw, rn, honba): {honba, kyotaku, scores, player_id}},
          "final_ranks": [r0, r1, r2, r3] | None,
          "rank_source": "explicit" | "computed",
          "rank_mismatch": bool,      # 显式 final_rank 与逐局 deltas 推导不一致
          "has_done":    bool,
      }}
    """
    local_games: dict[str, dict] = {}
    n_bad_lines = 0

    def _new_game() -> dict:
        return {
            "rounds":       {},
            "seat_deltas":  [0, 0, 0, 0],   # 逐局 round_delta_score 累加（每 round/seat 只加一次）
            "seen_round_seat": set(),
            "seen_seats":   set(),
            "final_ranks":  {},             # seat -> 显式 final_rank
            "has_done":     False,
        }

    try:
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except Exception:
                    n_bad_lines += 1
                    continue

                gid = str(d.get("game_id", "?"))
                g = local_games.get(gid)
                if g is None:
                    g = local_games[gid] = _new_game()

                pid = int(d.get("player_id", 0))
                if pid < 0 or pid > 3:
                    n_bad_lines += 1
                    continue
                g["seen_seats"].add(pid)

                key = _round_key(d)
                if key not in g["rounds"]:
                    g["rounds"][key] = {
                        "honba":     int(d.get("honba", 0)),
                        "kyotaku":   int(d.get("kyotaku", 0)),
                        "scores":    list(d.get("scores", [_INIT_SCORE] * 4)),
                        "player_id": pid,
                    }

                # 同一局同一玩家会有多条 action 行，round_delta_score 只累计一次
                rk = (key, pid)
                if rk not in g["seen_round_seat"]:
                    g["seen_round_seat"].add(rk)
                    g["seat_deltas"][pid] += int(d.get("round_delta_score", 0) or 0)

                fr = d.get("final_rank")
                if fr is not None and pid not in g["final_ranks"]:
                    g["final_ranks"][pid] = int(fr)

                if d.get("is_done", False):
                    g["has_done"] = True
    except Exception as e:  # 文件损坏必须显式记录，不能静默
        logger.warning("Failed to parse %s: %s", path, e)

    if n_bad_lines:
        logger.warning("%s: 跳过 %d 条无法解析/非法行", path, n_bad_lines)

    # ── 每局终局名次：显式 final_rank 优先，缺失时用 deltas 累加推导 ──
    for gid, g in local_games.items():
        # 只有 4 家数据都在时，逐局 deltas 累加出的终局分数才可信
        computed = None
        if len(g["seen_seats"]) == 4:
            computed = _ranks_from_scores(
                [_INIT_SCORE + int(x) for x in g["seat_deltas"]]
            )
        explicit = g["final_ranks"]
        if len(explicit) == 4 and sorted(explicit.values()) == [0, 1, 2, 3]:
            final_ranks = [explicit[i] for i in range(4)]
            g["rank_mismatch"] = (computed is not None and final_ranks != computed)
            g["rank_source"]   = "explicit"
        elif computed is not None:
            # 显式 final_rank 缺失或非法（不是 0..3 排列）→ 用逐局 deltas 推导
            final_ranks = computed
            g["rank_mismatch"] = (len(explicit) == 4)
            g["rank_source"]   = "computed"
        else:
            final_ranks = None
            g["rank_mismatch"] = False
            g["rank_source"]   = "missing"
        g["final_ranks"] = final_ranks
        # 内部临时字段不需要跨进程传输
        del g["seat_deltas"]
        del g["seen_round_seat"]
        del g["seen_seats"]

    return local_games


def build_grp_dataset(jsonl_dir: Path, limit: int = None, n_workers: int = 8):
    """
    从标注文件提取每局游戏的进程特征序列 + 最终排名

    GRP 输入（每局一帧，7维）：
      [grand_kyoku, honba, kyotaku, score_p0/1e4, s_p1/1e4, s_p2/1e4, s_p3/1e4]

    轮次 key = (round_wind, round_num, honba)：本场（honba）不同的同一局
    是两条独立训练帧 / 奖励组，不能被合并。

    返回: list of (frames_tensor, rank_by_player_tensor)
    """
    jsonl_dir = Path(jsonl_dir)
    cache_path = jsonl_dir / "_grp_cache.pt"
    files = sorted(jsonl_dir.rglob("*.jsonl"))
    if limit:
        files = files[:limit]

    # ── cache：避免重复 parse 几千个 jsonl（必须校验版本，避免旧口径污染）──
    if not limit and cache_path.exists():
        try:
            data = torch.load(cache_path, map_location="cpu", weights_only=True)
        except Exception as e:
            logger.warning("GRP cache 读取失败，将重建: %s", e)
            data = None
        if isinstance(data, dict) and data.get("version") == _GRP_CACHE_VERSION:
            cache_mtime  = cache_path.stat().st_mtime
            newest_jsonl = max(f.stat().st_mtime for f in files) if files else 0
            if cache_mtime >= newest_jsonl:
                logger.info("Loading GRP dataset from cache: %s", cache_path)
                logger.info("  %d games loaded from cache", len(data["seqs"]))
                return data["seqs"], data["ranks"]
            logger.info("Cache is stale (new jsonl files detected), rebuilding...")
        elif data is not None:
            logger.info(
                "GRP cache version mismatch (cache=%r, expect=%r), rebuilding...",
                data.get("version"), _GRP_CACHE_VERSION,
            )

    games: dict[str, dict] = {}

    logger.info("Reading %d .jsonl files with %d workers...", len(files), n_workers)

    completed = 0
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        futures = {pool.submit(_parse_one_file, p): p for p in files}
        for fut in as_completed(futures):
            try:
                local_games = fut.result()
            except Exception as e:
                logger.warning("Failed %s: %s", futures[fut], e)
                local_games = {}

            for gid, gdata in local_games.items():
                dst = games.get(gid)
                if dst is None:
                    dst = {"rounds": {}, "final_ranks": None,
                           "rank_source": None, "rank_mismatch": False,
                           "has_done": False}
                    games[gid] = dst
                # 合并 rounds：key 含 honba，同名 key 先到先得
                for key, rinfo in gdata["rounds"].items():
                    dst["rounds"].setdefault(key, rinfo)
                if dst["final_ranks"] is None and gdata.get("final_ranks") is not None:
                    dst["final_ranks"]  = gdata["final_ranks"]
                    dst["rank_source"]  = gdata.get("rank_source")
                    dst["rank_mismatch"] = gdata.get("rank_mismatch", False)
                dst["has_done"] = dst["has_done"] or gdata.get("has_done", False)

            completed += 1
            if completed % 100 == 0 or completed == len(files):
                logger.info("  [%d/%d] %d games merged so far",
                            completed, len(files), len(games))

    # ── 转换为张量列表 ─────────────────────────────────────────
    all_seqs    = []   # list of (T, 7) Tensor
    all_ranks   = []   # list of (4,) Tensor

    stats = {
        "games_seen":           len(games),
        "games_used":           0,
        "games_no_done":        0,
        "games_too_short":      0,
        "games_no_rank":        0,
        "rank_explicit":        0,
        "rank_computed":        0,
        "rank_mismatch":        0,
        "rounds_total":         0,
        "rounds_honba":         0,
        "round_pairs_merged":   0,   # 若按旧口径 (rw,rn) 合并会少掉的帧数
    }

    for gid, gdata in games.items():
        rounds = sorted(gdata["rounds"].items(), key=lambda kv: kv[0])
        if not rounds:
            continue
        if not gdata.get("has_done", False):
            # 没有 is_done 记录的游戏直接跳过，避免用不完整轨迹污染标签
            stats["games_no_done"] += 1
            continue
        if gdata.get("final_ranks") is None:
            stats["games_no_rank"] += 1
            continue
        if len(rounds) < 2:
            stats["games_too_short"] += 1
            continue

        frames = []
        n_rounds = 0
        n_honba  = 0
        legacy_pairs_game: set[tuple[int, int]] = set()
        for (rw, rn, honba), info in rounds:
            player_id = int(info["player_id"])
            scores    = list(info["scores"])
            if len(scores) != 4:
                logger.warning("%s: 轮次 %s 的 scores 长度非法，跳过该局", gid, (rw, rn, honba))
                frames = []
                break

            # 反旋转分数到绝对顺序：abs[k] = rotated[(k - pid) % 4]
            abs_scores = scores[4 - player_id:] + scores[:4 - player_id]

            frames.append([
                float(rw * 4 + rn - 1),      # grand_kyoku
                float(honba),
                float(info["kyotaku"]),
                abs_scores[0] / 1e4,
                abs_scores[1] / 1e4,
                abs_scores[2] / 1e4,
                abs_scores[3] / 1e4,
            ])
            n_rounds += 1
            if honba > 0:
                n_honba += 1
            legacy_pairs_game.add((rw, rn))

        if len(frames) < 2:
            continue

        final_ranks = gdata["final_ranks"]
        if sorted(int(r) for r in final_ranks) != [0, 1, 2, 3]:
            logger.warning("%s: final_ranks 非法 %r，跳过该局", gid, final_ranks)
            continue

        all_seqs.append(torch.tensor(frames, dtype=torch.float64))
        all_ranks.append(torch.tensor([int(r) for r in final_ranks], dtype=torch.long))
        stats["games_used"] += 1
        stats["rounds_total"] += n_rounds
        stats["rounds_honba"] += n_honba
        stats["round_pairs_merged"] += n_rounds - len(legacy_pairs_game)
        stats["rank_explicit" if gdata.get("rank_source") == "explicit" else "rank_computed"] += 1
        if gdata.get("rank_mismatch"):
            stats["rank_mismatch"] += 1

    # 「若按旧口径 (rw,rn) 合并」会丢失多少帧：用于确认 honba 修复生效
    if stats["round_pairs_merged"] < 0:   # 理论上不会发生
        stats["round_pairs_merged"] = 0

    logger.info("Extracted %d games for GRP training", len(all_seqs))
    logger.info(
        "GRP data stats: games_seen=%(games_seen)d used=%(games_used)d | "
        "skipped(no_done=%(games_no_done)d too_short=%(games_too_short)d "
        "no_rank=%(games_no_rank)d) | "
        "rank(explicit=%(rank_explicit)d computed=%(rank_computed)d "
        "mismatch=%(rank_mismatch)d) | "
        "rounds=%(rounds_total)d (honba>0: %(rounds_honba)d, "
        "旧口径会合并掉 %(round_pairs_merged)d 帧)",
        stats,
    )
    if stats["rank_mismatch"] > 0:
        logger.warning(
            "%d 局显式 final_rank 与逐局 deltas 推导的终局排名不一致；"
            "训练标签使用显式 final_rank（真实终局分数）",
            stats["rank_mismatch"],
        )
    if stats["rank_computed"] > 0:
        logger.info(
            "%d 局缺少显式 final_rank，已用逐局 round_delta_score 累加终局分推导名次",
            stats["rank_computed"],
        )

    # 写 cache（--limit 模式下不写，避免缓存不完整数据）
    if not limit and all_seqs:
        logger.info("Saving cache to %s ...", cache_path)
        torch.save({
            "version": _GRP_CACHE_VERSION,
            "seqs": all_seqs,
            "ranks": all_ranks,
        }, cache_path)
        logger.info("Cache saved.")

    return all_seqs, all_ranks


class GRPDataset(Dataset):
    def __init__(self, seqs, ranks):
        self.seqs  = seqs
        self.ranks = ranks

    def __len__(self):  return len(self.seqs)
    def __getitem__(self, i): return self.seqs[i], self.ranks[i]


def grp_collate(batch):
    seqs, ranks = zip(*batch)
    return list(seqs), torch.stack(ranks)


# ─────────────────────────────────────────────
# 训练循环
# ─────────────────────────────────────────────

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info("Device: %s", device)

    # 加载数据
    seqs, ranks = build_grp_dataset(
        Path(args.data), limit=args.limit, n_workers=args.fill_workers,
    )
    if not seqs:
        logger.error("No training data found. Run parse_tenhou.py first.")
        return

    # 分割训练/验证
    n = len(seqs)
    val_n = max(1, int(n * args.val_ratio))
    if n - val_n < 1:          # 极小数据集（smoke）：至少留 1 条给训练
        val_n = max(0, n - 1)
    idx   = list(range(n))
    random.shuffle(idx)
    train_idx = idx[val_n:]
    val_idx   = idx[:val_n]

    train_ds = GRPDataset([seqs[i] for i in train_idx], [ranks[i] for i in train_idx])
    val_ds   = GRPDataset([seqs[i] for i in val_idx],   [ranks[i] for i in val_idx])

    train_workers = args.workers if len(train_ds) > 0 else 0
    val_workers   = args.workers if len(val_ds) > 0 else 0
    train_loader = DataLoader(train_ds, batch_size=min(args.batch, max(1, len(train_ds))),
                              shuffle=True, collate_fn=grp_collate,
                              num_workers=train_workers,
                              pin_memory=True, persistent_workers=(train_workers > 0))
    val_loader   = DataLoader(val_ds, batch_size=min(args.batch, max(1, len(val_ds))),
                              shuffle=False, collate_fn=grp_collate,
                              num_workers=val_workers,
                              pin_memory=True, persistent_workers=(val_workers > 0))

    logger.info("Train: %d | Val: %d", len(train_ds), len(val_ds))

    # 模型
    grp = GRP().to(device)
    grp_double = grp  # GRP 内部使用 float64

    optimizer = AdamW(grp.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=args.lr * 0.1)

    save_dir = Path(args.save)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_val_loss = float("inf")

    for epoch in range(1, args.epochs + 1):
        # ── Train ──
        grp.train()
        train_loss = 0.0
        for seqs_b, ranks_b in train_loader:
            seqs_b  = [s.to(device) for s in seqs_b]
            ranks_b = ranks_b.to(device)

            optimizer.zero_grad()
            logits = grp(seqs_b)
            loss   = grp.compute_loss(logits, ranks_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(grp.parameters(), 1.0)
            optimizer.step()
            train_loss += loss.item()

        train_loss /= max(len(train_loader), 1)

        # ── Validate ──
        grp.eval()
        val_loss = 0.0
        correct  = 0
        total    = 0
        with torch.no_grad():
            for seqs_b, ranks_b in val_loader:
                seqs_b  = [s.to(device) for s in seqs_b]
                ranks_b = ranks_b.to(device)
                logits  = grp(seqs_b)
                loss    = grp.compute_loss(logits, ranks_b)
                val_loss += loss.item()
                pred = logits.argmax(-1)
                labels = grp.get_label(ranks_b)
                correct += (pred == labels).sum().item()
                total   += ranks_b.shape[0]

        val_loss /= max(len(val_loader), 1)
        acc = correct / total if total > 0 else 0.0

        scheduler.step()
        logger.info(
            "Epoch %3d/%d | train=%.4f | val=%.4f | acc=%.3f",
            epoch, args.epochs, train_loss, val_loss, acc,
        )

        # 保存最佳模型
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save({"model": grp.state_dict(), "epoch": epoch}, save_dir / "grp_best.pt")
            logger.info("  ↑ Best model saved (val_loss=%.4f)", best_val_loss)

    # 保存最终
    torch.save({"model": grp.state_dict(), "epoch": args.epochs}, save_dir / "grp_final.pt")
    logger.info("Training complete. Best val loss: %.4f", best_val_loss)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("config", nargs="?", help="可选 yaml 配置文件")
    parser.add_argument("--data",   "-d", default=None, help=".jsonl 标注目录")
    parser.add_argument("--save",   "-s", default=None)
    parser.add_argument("--epochs", "-e", type=int, default=None)
    parser.add_argument("--batch",  "-b", type=int, default=None)
    parser.add_argument("--lr",           type=float, default=None)
    parser.add_argument("--weight-decay",  type=float, default=None)
    parser.add_argument("--val-ratio",     type=float, default=None)
    parser.add_argument("--limit",  "-n", type=int, default=None,
                        help="只读取前 N 个 jsonl（smoke 用，不写缓存）")
    parser.add_argument("--workers",   "-j", type=int, default=None, help="DataLoader num_workers")
    parser.add_argument("--fill-workers", type=int, default=None, help="并行读取 jsonl 的进程数")
    args = parser.parse_args()

    # 读 yaml（命令行参数优先级更高）
    if args.config:
        import yaml
        with open(args.config, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        if args.data   is None: args.data   = cfg.get("data_dir",   "data/annotated")
        if args.save   is None: args.save   = cfg.get("save_dir",   "checkpoints/grp")
        if args.epochs is None: args.epochs = int(cfg.get("epochs",     30))
        if args.batch  is None: args.batch  = int(cfg.get("batch_size", 256))
        if args.lr           is None: args.lr           = float(cfg.get("lr",           1e-3))
        if args.weight_decay is None: args.weight_decay = float(cfg.get("weight_decay",  1e-3))
        if args.val_ratio    is None: args.val_ratio    = float(cfg.get("val_ratio",     0.05))
        if args.workers      is None: args.workers      = int(cfg.get("dataloader_workers", 0))
        if args.fill_workers is None: args.fill_workers = int(cfg.get("fill_workers", 8))
    else:
        if args.data         is None: parser.error("--data/-d is required (or pass a yaml config)")
        if args.save         is None: args.save         = "checkpoints/grp"
        if args.epochs       is None: args.epochs       = 30
        if args.batch        is None: args.batch        = 256
        if args.lr           is None: args.lr           = 1e-3
        if args.weight_decay is None: args.weight_decay = 1e-3
        if args.val_ratio    is None: args.val_ratio    = 0.05
        if args.workers      is None: args.workers      = 0
        if args.fill_workers is None: args.fill_workers = 8

    train(args)


if __name__ == "__main__":
    main()
