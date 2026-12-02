"""
train_stage3.py — Stage 3: 离线 IQL 强化学习（GRP 2.0）

在 Stage 1/2 的基础上，用 GRP 价值差分信号做离线 RL 精调。
GRP 2.0 的关键变化：
  1. 保留 GRP 作为 learned game-value estimator
  2. 不再把同一局的 grp_reward 广播到局内所有 action
  3. 只在 GRP game-state 真正变化（进入下一局 / 终局）时，
     将该局 delta-value 记到最后一个 action 上；其余 action reward=0
  4. AWR 作用在**独立 policy head** 上（不再把 Q 当 logits），Q 只做价值跟踪

需要先跑完：
  1. train_grp.py         → 得到 GRP 模型
  2. fill_grp_rewards.py  → 为标注数据填入 grp_reward 字段（按局 delta）
  3. train_stage1.py / train_stage2.py → 得到 Stage 初始化权重
     （Stage3 的上游权重是 **Stage2**，缺失直接 raise，不会静默从零开始）

best.pt 的门禁（旧实现用 val total loss 选 best，与行为质量脱钩，且 gate 失败时
只在 warning 里出现、best.pt 从未写出）：
  - 行为门禁：val BC top-1（policy argmax 与人类动作一致率）
    不得比 Stage2 基线低超过 `best_bc_tolerance`（默认 3 个百分点）；
  - arena 门禁：vs Stage2 baseline 的平均顺位差 delta_rank <= 阈值；
  - 两个门禁都通过才写 best.pt；任何 gate 失败都**无条件落盘日志**并 logger.error。
  `val_loss` 仍然记录（best_val.pt 仅作诊断），不参与 best 选择。

Usage:
    python scripts/train_stage3.py configs/stage3_base.yaml
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from rinshan.utils.config import load_config
from rinshan.data         import MjaiDataset, collate_fn
from rinshan.training     import Trainer, TrainerConfig
from rinshan.training.trainer import resolve_path, validate_config_keys

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_stage3")

# 本脚本实际消费的配置项（未知 key warning / RINSHAN_STRICT_CONFIG=1 报错）
_KNOWN_CONFIG_KEYS = {
    "stage", "model_preset", "use_policy_head",
    "stage2_ckpt", "resume_ckpt",
    "data_dir", "val_ratio", "shuffle_buffer", "num_workers", "pin_memory",
    "batch_size", "grad_accum_steps", "max_grad_norm",
    "lr", "weight_decay", "warmup_steps", "total_steps", "cosine_t_max",
    "save_dir", "save_every", "log_every", "val_every", "val_batches",
    "device", "dtype", "amp", "compile", "weights_only_save",
    "cql_weight", "bc_weight", "reward_clip", "value_clip", "adv_clip",
    "awr_temperature", "awr_max_weight", "gamma",
    "game_expectile", "hand_expectile", "game_reward_weight", "hand_reward_weight",
    "target_update_every", "target_ema_tau",
    "belief_weight", "belief_pos_weight", "wait_weight",
    "arena_gate_games", "arena_gate_every", "arena_gate_rank_delta_threshold",
    "arena_gate_baseline_ckpt", "arena_gate_baseline_preset",
    "arena_parallel_groups", "arena_device", "arena_seed",
    "best_bc_tolerance",
}

# 评估指标里需要跨 batch 平均的 loss key（val_loss 只记录，不用于 best）
_VAL_LOSS_KEYS = (
    "q_loss", "v_loss", "bc_loss", "policy_loss", "cql_loss",
    "belief", "wait", "q_std", "policy_entropy", "total",
)


def _resolve(value, name: str):
    path = resolve_path(value, _PROJECT_ROOT)
    if path is None:
        raise ValueError(f"配置项 {name} 为空，无法解析路径")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# arena gate（vs Stage2 baseline）
# ─────────────────────────────────────────────────────────────────────────────

def _arena_gate(cfg: dict, ckpt_path: Path, step: int, save_dir: Path) -> tuple[bool, dict]:
    """
    运行 arena gate。

    无论成功/失败/异常，门禁的 stdout/stderr 都会写入
    `save_dir/arena_gate_step{step}.log`；失败时调用方必须 logger.error。
    """
    gate_log_path = save_dir / f"arena_gate_step{step}.log"
    metrics: dict = {"step": int(step), "ckpt": str(ckpt_path)}

    def _write_log(text: str) -> None:
        try:
            gate_log_path.write_text(text, encoding="utf-8")
        except Exception as e:  # pragma: no cover - 磁盘异常
            logger.error("arena gate 日志写入失败 %s: %s", gate_log_path, e)

    gate_games = int(cfg.get("arena_gate_games", 0))
    baseline_ckpt = cfg.get("arena_gate_baseline_ckpt") or cfg.get("stage2_ckpt", "")
    if gate_games <= 0:
        msg = "arena gate 未启用（arena_gate_games<=0）"
        logger.error("%s：best.pt 将只能由 val BC 行为门禁决定（无 arena 门禁）", msg)
        _write_log(msg + "\n")
        return False, {**metrics, "error": "disabled"}

    if not baseline_ckpt:
        msg = "arena_gate_baseline_ckpt 为空，无法运行 arena gate"
        logger.error(msg)
        _write_log(msg + "\n")
        return False, {**metrics, "error": "no_baseline_ckpt"}
    baseline_path = _resolve(baseline_ckpt, "arena_gate_baseline_ckpt")
    if not baseline_path.is_file():
        msg = f"arena gate baseline checkpoint 不存在: {baseline_path}"
        logger.error(msg)
        _write_log(msg + "\n")
        return False, {**metrics, "error": f"missing_baseline:{baseline_path}"}
    metrics["baseline_ckpt"] = str(baseline_path)

    # 预检 libriichi：TwoVsTwo 是 Rust 后端，缺失时给出明确错误（不要只留 warning）
    try:
        import libriichi.arena  # noqa: F401
    except Exception as e:
        msg = f"arena gate 需要 libriichi.arena（Rust 后端），import 失败: {e}"
        logger.error(msg)
        _write_log(msg + "\n")
        return False, {**metrics, "error": f"libriichi_unavailable:{e}"}

    cmd = [
        sys.executable,
        str(Path(__file__).with_name("run_self_play.py")),
        "--mode", "versus",
        "--ckpt", str(ckpt_path),
        "--ckpt2", str(baseline_path),
        "--model_preset", str(cfg.get("model_preset", "base")),
        "--n_games", str(gate_games),
        "--parallel_groups", str(cfg.get("arena_parallel_groups", 1)),
        "--device", str(cfg.get("arena_device", cfg.get("device", "cuda"))),
        "--seed", str(int(cfg.get("arena_seed", 1234)) + int(step)),
        "--greedy",
        "--quiet",
    ]
    ckpt2_preset = cfg.get("arena_gate_baseline_preset")
    if ckpt2_preset:
        cmd.extend(["--ckpt2_preset", str(ckpt2_preset)])

    logger.info("Running arena gate (step=%s, games=%s): %s", step, gate_games, " ".join(cmd))
    log_text = f"cmd: {' '.join(cmd)}\n\n"
    try:
        proc = subprocess.run(
            cmd, cwd=str(_PROJECT_ROOT), capture_output=True, text=True,
        )
    except Exception as e:
        logger.error("arena gate 子进程启动失败: %s", e)
        _write_log(log_text + f"\nEXCEPTION: {e}\n")
        return False, {**metrics, "error": f"spawn_failed:{e}"}

    log_text += "STDOUT:\n" + proc.stdout + "\n\nSTDERR:\n" + proc.stderr
    # 无条件落盘（成功/失败/解析失败都保留，便于复盘 gate 为何未通过）
    _write_log(log_text)
    metrics["returncode"] = proc.returncode

    if proc.returncode != 0:
        logger.error(
            "arena gate 子进程失败 (returncode=%s, log=%s): %s",
            proc.returncode, gate_log_path, proc.stderr.strip()[-500:],
        )
        return False, {**metrics, "error": "returncode_nonzero"}

    # 解析 run_self_play.py 的汇总输出：
    #   "顺位差 Δ=+0.123  ..."
    #   "  Challenger  平均顺位 1.234  ..."
    for line in proc.stdout.splitlines():
        line = line.strip()
        if "顺位差 Δ=" in line:
            try:
                metrics["delta_rank"] = float(line.split("Δ=")[-1].split()[0])
            except Exception:
                pass
        elif "Challenger  平均顺位" in line:
            parts = line.replace("Challenger  平均顺位", "").split()
            if parts:
                try:
                    metrics["challenger_avg_rank"] = float(parts[0])
                except Exception:
                    pass

    if "delta_rank" not in metrics:
        logger.error(
            "arena gate 输出解析失败：找不到 '顺位差 Δ='（log=%s）。stdout tail:\n%s",
            gate_log_path, "\n".join(proc.stdout.splitlines()[-20:]),
        )
        return False, {**metrics, "error": "parse_failed"}

    threshold = float(cfg.get("arena_gate_rank_delta_threshold", 0.0))
    passed = metrics["delta_rank"] <= threshold
    metrics["passed"] = passed
    metrics["threshold"] = threshold
    if passed:
        logger.info(
            "arena gate PASSED step=%s delta_rank=%.4f threshold=%.4f (log=%s)",
            step, metrics["delta_rank"], threshold, gate_log_path,
        )
    else:
        logger.error(
            "arena gate FAILED step=%s delta_rank=%.4f > threshold=%.4f "
            "→ 本轮不更新 best.pt (log=%s)",
            step, metrics["delta_rank"], threshold, gate_log_path,
        )
    return passed, metrics


# ─────────────────────────────────────────────────────────────────────────────
# 验证集评估（IQL loss + 行为指标）
# ─────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def _evaluate_val(trainer: Trainer, val_loader: DataLoader, max_batches: int) -> dict:
    """
    在 val 集上同时计算：
      - IQL 各分量（仅记录，不用于 best）
      - 行为指标：BC top-1 / top-3（policy head 存在时用 policy argmax，否则用 Q）
      - belief 召回率
    """
    trainer.model.eval()
    sums = {k: 0.0 for k in _VAL_LOSS_KEYS}
    n_val = 0
    correct = top3_correct = total = 0
    bel_tp = bel_total = 0

    for vb in val_loader:
        _, ld = trainer._forward_and_loss(vb)
        for k in _VAL_LOSS_KEYS:
            sums[k] += float(ld.get(k, 0.0))

        tokens          = trainer._to_device(vb["tokens"])
        candidate_mask  = trainer._to_device(vb["candidate_mask"])
        pad_mask        = trainer._to_device(vb.get("pad_mask"))
        belief_tokens   = trainer._to_device(vb.get("belief_tokens"))
        belief_pad_mask = trainer._to_device(vb.get("belief_pad_mask"))
        s_out = trainer.model(
            tokens=tokens, candidate_mask=candidate_mask, pad_mask=pad_mask,
            belief_tokens=belief_tokens, belief_pad_mask=belief_pad_mask,
        )
        logits = s_out.policy_logits if s_out.policy_logits is not None else s_out.q
        human  = vb["action_idx"].to(trainer.device)
        pred   = logits.argmax(dim=-1)
        correct += (pred == human).sum().item()
        _, topk_idx = logits.topk(min(3, logits.size(-1)), dim=-1)
        top3_correct += sum(
            1 for b in range(human.shape[0]) if human[b] in topk_idx[b]
        )
        total += human.shape[0]

        if s_out.belief_logits is not None and vb.get("actual_hands") is not None:
            ah   = trainer._to_device(vb["actual_hands"]).float()
            p    = (s_out.belief_probs > 0.5).float()
            tgt  = (ah > 0).float()
            bel_tp    += (p * tgt).sum().item()
            bel_total += tgt.sum().item()

        n_val += 1
        if n_val >= max_batches:
            break

    trainer.model.train()
    n = max(n_val, 1)
    result = {k: sums[k] / n for k in _VAL_LOSS_KEYS}
    result["val_bc_top1"] = correct / max(total, 1)
    result["val_bc_top3"] = top3_correct / max(total, 1)
    result["bel_recall"]  = bel_tp / max(bel_total, 1)
    result["n_batches"]   = n_val
    result["val_loss"]    = result["total"]      # 兼容旧日志名（仅诊断）
    return result


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    if len(sys.argv) < 2:
        print("Usage: python train_stage3.py <config.yaml>")
        sys.exit(1)

    cfg = load_config(sys.argv[1], sys.argv[2:])
    validate_config_keys(cfg, _KNOWN_CONFIG_KEYS, source=sys.argv[1])
    logger.info(f"Config: {cfg}")
    if int(cfg.get("stage", 3)) != 3:
        raise ValueError(f"stage3 配置的 stage 必须是 3，实际 {cfg.get('stage')!r}")

    # ── 上游 Stage2 权重（必须存在）────────────────────────────────
    stage2_ckpt = cfg.get("stage2_ckpt", "")
    if not stage2_ckpt:
        raise ValueError(
            "必须指定 stage2_ckpt；Stage3 不允许从随机初始化或 Stage1 权重开始"
        )
    stage2_path = _resolve(stage2_ckpt, "stage2_ckpt")
    if not stage2_path.is_file():
        raise FileNotFoundError(
            f"stage2_ckpt 不存在: {stage2_path}（配置值 {stage2_ckpt!r}）。"
            "Stage3 必须从 Stage2 权重初始化；请先完成 Stage2 训练或修正路径。"
        )

    # ── 数据（Stage 3 需要 s,a,r,s' 对）────────────────────────────
    data_dir = _resolve(cfg["data_dir"], "data_dir")
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"data_dir 不存在: {data_dir}（配置值 {cfg['data_dir']!r}）"
        )
    all_files = sorted(data_dir.rglob("*.jsonl"))
    if not all_files:
        raise FileNotFoundError(f"No .jsonl files found in {data_dir}")

    import random
    random.seed(42)
    random.shuffle(all_files)
    val_n = max(1, int(len(all_files) * cfg.get("val_ratio", 0.02)))
    train_files = all_files[val_n:]
    val_files   = all_files[:val_n]

    batch_size  = int(cfg.get("batch_size", 64))
    num_workers = int(cfg.get("num_workers", 2))
    pin_memory  = bool(cfg.get("pin_memory", True))
    train_ds = MjaiDataset(train_files, shuffle_files=True,
                           shuffle_buffer=cfg.get("shuffle_buffer", 2000),
                           stage=3)  # stage=3 会自动配对 (s, s')
    val_ds   = MjaiDataset(val_files, shuffle_files=False,
                           shuffle_buffer=500,
                           stage=3)

    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              collate_fn=collate_fn,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader   = DataLoader(val_ds, batch_size=batch_size,   # Stage3 val 同样有3次forward
                              collate_fn=collate_fn,
                              num_workers=num_workers, pin_memory=pin_memory)

    # ── Trainer（Stage 3）─────────────────────────────────────────
    save_dir = _resolve(cfg.get("save_dir", "checkpoints/stage3"), "save_dir")
    trainer_cfg = TrainerConfig(
        stage            = 3,
        device           = cfg.get("device", "cuda"),
        dtype            = cfg.get("dtype", "float32"),
        amp              = cfg.get("amp", False),
        compile          = cfg.get("compile", False),
        model_preset     = cfg.get("model_preset", "base"),
        use_policy_head  = bool(cfg.get("use_policy_head", False)),
        data_dir         = str(data_dir),
        lr               = float(cfg.get("lr", 1e-4)),
        weight_decay     = float(cfg.get("weight_decay", 0.01)),
        max_grad_norm    = float(cfg.get("max_grad_norm", 1.0)),
        grad_accum_steps = int(cfg.get("grad_accum_steps", 1)),
        warmup_steps     = int(cfg.get("warmup_steps", 500)),
        total_steps      = int(cfg.get("total_steps", 100_000)),
        cosine_t_max     = int(cfg.get("cosine_t_max", 0)),
        save_dir         = str(save_dir),
        save_every       = int(cfg.get("save_every", 5000)),
        log_every        = int(cfg.get("log_every", 100)),
        weights_only_save   = bool(cfg.get("weights_only_save", False)),
        # ── IQL 结构参数 ──
        gamma               = float(cfg.get("gamma", 0.99)),
        target_update_every = int(cfg.get("target_update_every", 1)),
        target_ema_tau      = float(cfg.get("target_ema_tau", 0.01)),
        cql_weight          = float(cfg.get("cql_weight", -1.0)),
        bc_weight           = float(cfg.get("bc_weight", 0.2)),
        reward_clip         = float(cfg.get("reward_clip", 20.0)),
        value_clip          = float(cfg.get("value_clip", 50.0)),
        adv_clip            = float(cfg.get("adv_clip", 20.0)),
        awr_temperature     = float(cfg.get("awr_temperature", 3.0)),
        awr_max_weight      = float(cfg.get("awr_max_weight", 20.0)),
        game_expectile      = float(cfg.get("game_expectile", 0.95)),
        hand_expectile      = float(cfg.get("hand_expectile", 0.70)),
        game_reward_weight  = float(cfg.get("game_reward_weight", 1.0)),
        hand_reward_weight  = float(cfg.get("hand_reward_weight", 1.0)),
        # ── Belief/Wait 辅助权重（旧实现没传 → yaml 死配置）──
        belief_weight       = float(cfg.get("belief_weight", 0.5)),
        belief_pos_weight   = float(cfg.get("belief_pos_weight", 2.4)),
        wait_weight         = float(cfg.get("wait_weight", 0.1)),
    )
    trainer = Trainer(trainer_cfg)
    ckpt_dir = save_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── 恢复 / 从 Stage2 初始化 ───────────────────────────────────
    existing_ckpts = sorted(
        ckpt_dir.glob("checkpoint_*.pt"),
        key=lambda p: int(p.stem.split("_")[-1]),
    )
    resume_ckpt = cfg.get("resume_ckpt") or (str(existing_ckpts[-1]) if existing_ckpts else "")
    if resume_ckpt:
        trainer.load(_resolve(resume_ckpt, "resume_ckpt"))
        logger.info(f"Resumed from {resume_ckpt} (step {trainer.step})")
    else:
        logger.info(f"Initializing model + target network from Stage2: {stage2_path}")
        trainer.load_weights(
            stage2_path, required=True, include_target=True,
            source=f"stage3 stage2_ckpt({stage2_path})",
        )

    # ── Stage2 行为基线（BC top-1）与历史 best 恢复 ────────────────
    val_batches = int(cfg.get("val_batches", 50))
    tolerance   = float(cfg.get("best_bc_tolerance", 0.03))  # 绝对百分点
    baseline_file = ckpt_dir / "baseline_metrics.json"
    baseline_bc_top1 = None
    if baseline_file.is_file():
        try:
            baseline_info = json.loads(baseline_file.read_text(encoding="utf-8"))
            baseline_bc_top1 = float(baseline_info["bc_top1"])
            logger.info(
                "Restored Stage2 baseline BC top-1=%.4f from %s",
                baseline_bc_top1, baseline_file,
            )
        except Exception as e:
            logger.warning("baseline_metrics.json 解析失败（%s），将重新计算基线", e)
            baseline_bc_top1 = None

    if baseline_bc_top1 is None:
        if resume_ckpt:
            logger.warning(
                "缺少 baseline_metrics.json 但当前是 resume 运行：当前权重不是 Stage2 "
                "原始基线，BC 门禁 bar 可能偏高。建议保留首次运行生成的 baseline 文件。"
            )
        # 首轮启动时当前权重 == Stage2 权重，直接当作基线评估一次
        base_metrics = _evaluate_val(trainer, val_loader, val_batches)
        baseline_bc_top1 = base_metrics["val_bc_top1"]
        baseline_info = {
            "bc_top1": baseline_bc_top1,
            "bc_top3": base_metrics["val_bc_top3"],
            "n_batches": base_metrics["n_batches"],
            "stage2_ckpt": str(stage2_path),
        }
        baseline_file.write_text(
            json.dumps(baseline_info, ensure_ascii=False, indent=2), encoding="utf-8",
        )
        logger.info(
            f"Stage2 baseline: BC top-1={baseline_bc_top1:.4f} "
            f"(bar for best.pt: >= {baseline_bc_top1 - tolerance:.4f})"
        )

    best_gate_delta = float("inf")
    best_bc_top1    = baseline_bc_top1
    best_val_loss   = float("inf")
    best_pt = ckpt_dir / "best.pt"
    if best_pt.is_file():
        try:
            best_ckpt = torch.load(best_pt, map_location="cpu", weights_only=True)
            best_gate_delta = float(best_ckpt.get("best_gate_delta", float("inf")))
            best_bc_top1    = float(best_ckpt.get("best_bc_top1", best_bc_top1))
            best_val_loss   = float(best_ckpt.get("best_val_loss", float("inf")))
            logger.info(
                f"Restored best.pt metrics: gate_delta={best_gate_delta:.4f} "
                f"bc_top1={best_bc_top1:.4f}"
            )
        except Exception as e:
            logger.warning(f"best.pt 元数据恢复失败（{e}），按无历史 best 处理")

    total_steps = int(cfg.get("total_steps", 100_000))
    val_every   = int(cfg.get("val_every", 2000))
    arena_enabled = int(cfg.get("arena_gate_games", 0)) > 0
    gate_every  = int(cfg.get("arena_gate_every", 0)) or 1   # 0 = 每次 val 都跑 gate
    if not arena_enabled:
        logger.error(
            "arena_gate_games<=0：best.pt 将只由 val BC 行为门禁决定（无 arena 门禁）。"
            "生产训练建议配置 arena gate。"
        )

    # 检查 grp_reward 是否存在
    _checked = False

    logger.info(
        f"Starting Stage 3 (IQL) for {total_steps} steps  "
        f"(use_policy_head={trainer_cfg.use_policy_head}, "
        f"val BC bar={baseline_bc_top1 - tolerance:.4f})"
    )

    step = trainer.step
    _ema: dict[str, float] = {}
    _ema_prev: dict[str, float] = {}
    _ema_alpha = 0.05

    def _update_ema(d: dict) -> None:
        for k, v in d.items():
            if isinstance(v, float):
                _ema[k] = v if k not in _ema else (1 - _ema_alpha) * _ema[k] + _ema_alpha * v

    def _trend(key: str) -> str:
        if key not in _ema or key not in _ema_prev:
            return ""
        delta = _ema[key] - _ema_prev[key]
        if delta < -0.001: return "↓"
        if delta >  0.001: return "↑"
        return "→"

    log_every = int(cfg.get("log_every", 100))
    for batch in train_loader:
        if step >= total_steps:
            break

        # 首次检查 reward 是否已填入
        if not _checked:
            rewards = batch.get("reward")
            if rewards is not None:
                avg_r = rewards.float().mean().item()
                zero_ratio = float((rewards.float() == 0).float().mean().item())
                logger.info(
                    "[data] reward mean=%.4f  zero_ratio=%.3f  q_std(batch 首步待日志)",
                    avg_r, zero_ratio,
                )
                if abs(avg_r) < 1e-6:
                    logger.error(
                        "All grp_reward values are ~0. GRP 2.0 requires grp_reward "
                        "deltas from fill_grp_rewards.py; IQL 将退化为纯 BC。"
                    )
            _checked = True

        loss_dict = trainer.train_step(batch)
        step = trainer.step
        did_update = bool(loss_dict.get("did_update", False))
        if not did_update:
            continue
        _update_ema(loss_dict)

        # EMA 摘要行（按 optimizer update step）
        if step % log_every == 0:
            ema_keys = [("q_loss", "q"), ("v_loss", "v"), ("policy_loss", "bc"),
                        ("cql_loss", "cql"), ("q_std", "q_std"), ("policy_entropy", "ent"),
                        ("belief", "bel"), ("wait", "wait"), ("total", "total")]
            ema_parts = "  ".join(
                f"{s}={_ema[k]:.4f}{_trend(k)}"
                for k, s in ema_keys if k in _ema
            )
            logger.info(f"[ema  {step}] {ema_parts}" + ("" if _ema_prev else "  (warming up)"))
            _ema_prev.update(_ema)

        if step % val_every == 0:
            metrics = _evaluate_val(trainer, val_loader, val_batches)
            val_bc_top1 = metrics["val_bc_top1"]
            val_loss = metrics["val_loss"]
            bc_bar = baseline_bc_top1 - tolerance
            bc_gate_ok = val_bc_top1 >= bc_bar
            logger.info(
                f"[val step={step}] "
                + "  ".join(
                    f"{k}={metrics[k]:.4f}"
                    for k in ("q_loss", "v_loss", "policy_loss", "cql_loss", "q_std", "total")
                )
                + f"  bel_recall={metrics['bel_recall']:.3f}"
                + f"  bc_top1={val_bc_top1:.4f}  bc_top3={metrics['val_bc_top3']:.4f}"
                + f"  (stage2_bar={bc_bar:.4f})"
            )
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                # 诊断文件：仅表示 val loss 最低，**不代表行为最优**，不参与 best 选择
                trainer.save(
                    ckpt_dir / "best_val.pt",
                    extra={"best_val_loss": best_val_loss, "best_kind": "val_loss_diagnostic"},
                )

            if not bc_gate_ok:
                logger.error(
                    "[best gate] BC 行为门禁未通过：val_bc_top1=%.4f < stage2_bar=%.4f "
                    "→ 本轮不更新 best.pt",
                    val_bc_top1, bc_bar,
                )
                continue

            # ── arena gate ────────────────────────────────────────
            if arena_enabled:
                val_index = step // max(val_every, 1)
                if val_index % gate_every != 0:
                    logger.info(
                        "[best gate] arena gate 本轮跳过（arena_gate_every=%d）；"
                        "best.pt 只在 arena gate 通过的 val 点更新", gate_every,
                    )
                    continue
                gate_ckpt = ckpt_dir / f"gate_eval_step{step}.pt"
                trainer.save(gate_ckpt, extra={"gate_eval": True})
                gate_metrics: dict = {}
                try:
                    passed, gate_metrics = _arena_gate(cfg, gate_ckpt, step, ckpt_dir)
                    gate_delta = float(gate_metrics.get("delta_rank", float("inf")))
                except Exception as e:
                    logger.error(
                        "[best gate] arena gate 运行异常 (step=%s): %s → 不更新 best.pt",
                        step, e,
                    )
                    passed, gate_delta = False, float("inf")
                finally:
                    try:
                        gate_ckpt.unlink()
                    except FileNotFoundError:
                        pass

                if not passed:
                    # _arena_gate 内部已 logger.error + 落盘日志，这里再显式标记
                    logger.error(
                        "[best gate] arena gate 未通过 (step=%s, delta_rank=%s) "
                        "→ 不更新 best.pt",
                        step, gate_metrics.get("delta_rank"),
                    )
                    continue
                if gate_delta < best_gate_delta:
                    best_gate_delta = gate_delta
                    best_bc_top1 = val_bc_top1
                    trainer.save(
                        best_pt,
                        extra={
                            "best_gate_delta": best_gate_delta,
                            "best_bc_top1": best_bc_top1,
                            "baseline_bc_top1": baseline_bc_top1,
                            "best_val_loss": best_val_loss,
                            "best_kind": "bc_gate+arena_gate",
                        },
                    )
                    logger.info(
                        "[best step=%s] 双门禁通过：arena delta_rank=%.4f  "
                        "val_bc_top1=%.4f (bar=%.4f)",
                        step, best_gate_delta, val_bc_top1, bc_bar,
                    )
                else:
                    logger.info(
                        "[best gate] arena 通过但 delta_rank=%.4f 未优于历史 best=%.4f，"
                        "不更新 best.pt", gate_delta, best_gate_delta,
                    )
            else:
                # arena 未启用：退化为「BC 行为门禁 + 相对历史 best BC 提升」
                if val_bc_top1 > best_bc_top1 + 1e-9:
                    best_bc_top1 = val_bc_top1
                    trainer.save(
                        best_pt,
                        extra={
                            "best_gate_delta": None,
                            "best_bc_top1": best_bc_top1,
                            "baseline_bc_top1": baseline_bc_top1,
                            "best_val_loss": best_val_loss,
                            "best_kind": "bc_gate_only(arena_disabled)",
                        },
                    )
                    logger.info(
                        "[best step=%s] BC 行为门禁通过（无 arena）：val_bc_top1=%.4f",
                        step, best_bc_top1,
                    )

    logger.info("Stage 3 complete")
    trainer.save(ckpt_dir / "final.pt", extra={"best_gate_delta": best_gate_delta})


if __name__ == "__main__":
    main()
