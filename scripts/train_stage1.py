"""
train_stage1.py — Stage 1: 行为克隆训练

基于凤凰桌高段位玩家牌谱做监督学习，让模型学会"人类的打法"。

训练侧关键约定（Policy Head 重构后）：
  - config 里 `use_policy_head: true` 时，BC cross-entropy 作用在独立 policy head 上，
    不再把 Q 当 logits 用（Q 交给 Stage3 IQL 做价值跟踪）；
  - 上游/热启动权重统一走 `Trainer.load_weights()`：剥离 torch.compile 前缀、
    校验词表/架构、missing keys 直接 raise（不会静默随机初始化）；
  - 路径支持环境变量与相对项目根目录的写法。

Usage:
    # 用默认配置快速验证（nano 模型）
    python scripts/train_stage1.py configs/stage1_nano.yaml

    # 正式训练（base 模型）
    python scripts/train_stage1.py configs/stage1_base.yaml

    # 覆盖配置项
    python scripts/train_stage1.py configs/stage1_base.yaml --lr 1e-4 --batch_size 64
"""
from __future__ import annotations

import logging
import os
import sys
import random
from pathlib import Path

# 必须在 import torch 之前设置，不然不生效
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
from torch.utils.data import DataLoader

# 把项目根目录加入路径
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from rinshan.utils.config   import load_config
from rinshan.data           import MjaiDataset, collate_fn
from rinshan.training       import Trainer, TrainerConfig
from rinshan.training.trainer import resolve_path, validate_config_keys

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train_stage1")

# 本脚本实际消费的配置项（未知 key 会 warning，RINSHAN_STRICT_CONFIG=1 时直接报错）
_KNOWN_CONFIG_KEYS = {
    "stage", "model_preset", "use_policy_head",
    "data_dir", "init_ckpt", "resume_ckpt", "val_ratio", "shuffle_buffer",
    "lr", "weight_decay", "warmup_steps", "total_steps", "cosine_t_max",
    "batch_size", "grad_accum_steps", "max_grad_norm",
    "belief_weight", "belief_pos_weight", "wait_weight",
    "dtype", "amp", "compile",
    "save_dir", "save_every", "log_every", "val_every",
    "device", "num_workers", "pin_memory",
}

# 上游/热启动权重加载：统一走 Trainer.load_weights(required=True)，
# 词表/架构不匹配或 missing keys 非空都会直接 raise（不再静默随机初始化）。


def _resolve(value, name: str):
    path = resolve_path(value, _PROJECT_ROOT)
    if path is None:
        raise ValueError(f"配置项 {name} 为空，无法解析路径")
    return path


# ─────────────────────────────────────────────
# 验证集评估
# ─────────────────────────────────────────────

@torch.no_grad()
def evaluate(trainer: Trainer, val_loader: DataLoader) -> dict:
    """跑一遍验证集，返回平均 loss 和 top-1 accuracy（行为指标用 policy logits）。"""
    trainer.model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in val_loader:
        out = trainer.model(
            tokens          = batch["tokens"].to(trainer.device),
            candidate_mask  = batch["candidate_mask"].to(trainer.device),
            pad_mask        = batch["pad_mask"].to(trainer.device) if batch.get("pad_mask") is not None else None,
            belief_tokens   = batch["belief_tokens"].to(trainer.device) if batch.get("belief_tokens") is not None else None,
            belief_pad_mask = batch["belief_pad_mask"].to(trainer.device) if batch.get("belief_pad_mask") is not None else None,
            compute_aux=False,
        )
        from rinshan.training.losses import stage1_loss
        loss, _ = stage1_loss(
            q             = out.q,
            policy_logits = out.policy_logits,
            action_idx    = batch["action_idx"].to(trainer.device),
        )
        total_loss += loss.item() * len(batch["action_idx"])

        # Top-1 accuracy：有 policy head 时看 policy argmax，否则退回 Q argmax
        logits = out.policy_logits if out.policy_logits is not None else out.q
        pred    = logits.argmax(dim=-1)
        target  = batch["action_idx"].to(trainer.device)
        total_correct += (pred == target).sum().item()
        total_samples += len(target)

    trainer.model.train()
    return {
        "val_loss": total_loss / max(total_samples, 1),
        "val_acc":  total_correct / max(total_samples, 1),
    }


# ─────────────────────────────────────────────
# 主训练循环
# ─────────────────────────────────────────────

def main():
    # ── 加载配置 ─────────────────────────────
    if len(sys.argv) < 2:
        print("Usage: python train_stage1.py <config.yaml> [--key value ...]")
        sys.exit(1)

    cfg = load_config(sys.argv[1], sys.argv[2:])
    validate_config_keys(cfg, _KNOWN_CONFIG_KEYS, source=sys.argv[1])
    logger.info(f"Config: {cfg}")
    if int(cfg.get("stage", 1)) != 1:
        raise ValueError(f"stage1 配置的 stage 必须是 1，实际 {cfg.get('stage')!r}")

    # ── 构建数据集 ────────────────────────────
    data_dir = _resolve(cfg["data_dir"], "data_dir")
    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"data_dir 不存在: {data_dir}（配置值 {cfg['data_dir']!r}）。"
            "请先运行 scripts/parse_tenhou.py 生成标注数据，或用环境变量/--data_dir 指定路径。"
        )
    all_files = sorted(data_dir.rglob("*.jsonl"))
    if not all_files:
        raise FileNotFoundError(
            f"No .jsonl files found in {data_dir}（Stage1 不允许空数据集静默开跑）"
        )

    logger.info(f"Found {len(all_files)} annotation files")

    # 分割训练/验证
    random.seed(42)
    random.shuffle(all_files)
    val_n    = max(1, int(len(all_files) * cfg.get("val_ratio", 0.02)))
    val_files  = all_files[:val_n]
    train_files= all_files[val_n:]
    logger.info(f"Train files: {len(train_files)} | Val files: {len(val_files)}")

    train_ds = MjaiDataset(
        train_files,
        shuffle_files  = True,
        shuffle_buffer = cfg.get("shuffle_buffer", 2000),
        stage=1,
    )
    val_ds = MjaiDataset(
        val_files,
        shuffle_files  = False,
        shuffle_buffer = 500,
        stage=1,
    )

    batch_size  = cfg.get("batch_size", 64)
    num_workers = cfg.get("num_workers", 2)
    pin_memory  = bool(cfg.get("pin_memory", True))

    train_loader = DataLoader(
        train_ds,
        batch_size  = batch_size,
        collate_fn  = collate_fn,
        num_workers = num_workers,
        pin_memory  = pin_memory,
        persistent_workers = (num_workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = min(batch_size, 128),   # 验证不需要大 batch，固定上限防 OOM
        collate_fn  = collate_fn,
        num_workers = min(num_workers, 4),
        pin_memory  = pin_memory,
        persistent_workers = (num_workers > 0),
    )

    # ── 构建 Trainer ──────────────────────────
    save_dir = _resolve(cfg.get("save_dir", "checkpoints/stage1"), "save_dir")
    trainer_cfg = TrainerConfig(
        stage            = 1,
        device           = cfg.get("device", "cuda"),
        dtype            = cfg.get("dtype", "float32"),
        amp              = cfg.get("amp", False),
        compile          = cfg.get("compile", False),
        model_preset     = cfg.get("model_preset", "base"),
        use_policy_head  = bool(cfg.get("use_policy_head", False)),
        data_dir         = str(data_dir),
        lr               = float(cfg.get("lr", 3e-4)),
        weight_decay     = float(cfg.get("weight_decay", 0.1)),
        max_grad_norm    = float(cfg.get("max_grad_norm", 1.0)),
        grad_accum_steps = int(cfg.get("grad_accum_steps", 1)),
        warmup_steps     = int(cfg.get("warmup_steps", 1000)),
        total_steps      = int(cfg.get("total_steps", 100_000)),
        cosine_t_max     = int(cfg.get("cosine_t_max", 0)),
        save_dir         = str(save_dir),
        save_every       = int(cfg.get("save_every", 5000)),
        log_every        = int(cfg.get("log_every", 100)),
        # ── Belief/Wait 辅助损失权重（旧实现 TrainerConfig 没传，yaml 是死配置）──
        belief_weight     = float(cfg.get("belief_weight", 1.0)),
        belief_pos_weight = float(cfg.get("belief_pos_weight", 2.4)),
        wait_weight       = float(cfg.get("wait_weight", 0.5)),
    )
    trainer = Trainer(trainer_cfg)
    ckpt_dir = save_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # ── 恢复 / 热启动 ─────────────────────────
    # 断点续跑优先；否则从指定 init_ckpt 热启动（只加载权重，optimizer 重建）。
    ckpts = sorted(ckpt_dir.glob("checkpoint_*.pt"), key=lambda p: int(p.stem.split("_")[-1]))
    resume_ckpt = cfg.get("resume_ckpt") or (str(ckpts[-1]) if ckpts else "")
    if resume_ckpt:
        resume_path = _resolve(resume_ckpt, "resume_ckpt")
        trainer.load(resume_path)
        logger.info(f"Resumed from {resume_path} (step {trainer.step})")
    elif cfg.get("init_ckpt"):
        init_path = _resolve(cfg["init_ckpt"], "init_ckpt")
        # required=True：词表/架构不匹配或 missing keys 非空时直接 raise，
        # 绝不再出现 strict=False 静默随机初始化。
        trainer.load_weights(init_path, required=True, source=f"stage1 init_ckpt({init_path})")
        logger.info(f"Warm-started from {init_path} (optimizer reset, step=0)")

    val_every   = int(cfg.get("val_every", 2000))
    total_steps = int(cfg.get("total_steps", 100_000))

    # best 以行为指标（val top-1 acc）为准，loss 只做记录
    best_val_acc  = float("-inf")
    best_val_loss = float("inf")
    logger.info(f"Starting Stage 1 training for {total_steps} steps")
    logger.info(f"  Model: {trainer_cfg.model_preset} "
                f"({trainer.model.count_parameters()['total']:,} params)  "
                f"use_policy_head={trainer_cfg.use_policy_head}")

    # ── 训练主循环 ────────────────────────────
    step = trainer.step
    for batch in train_loader:
        if step >= total_steps:
            break

        loss_dict = trainer.train_step(batch)
        step = trainer.step
        did_update = bool(loss_dict.get("did_update", False))
        if not did_update:
            continue

        # 梯度累积完成后主动释放显存碎片（按真正 update 后触发）
        if trainer.device.type == "cuda":
            torch.cuda.empty_cache()

        # 验证
        if step % val_every == 0:
            val_metrics = evaluate(trainer, val_loader)
            logger.info(
                f"[val step={step}] "
                f"loss={val_metrics['val_loss']:.4f}  "
                f"acc={val_metrics['val_acc']:.3f}"
            )
            if val_metrics["val_acc"] > best_val_acc + 1e-9:
                best_val_acc  = val_metrics["val_acc"]
                best_val_loss = val_metrics["val_loss"]
                trainer.save(
                    ckpt_dir / "best.pt",
                    extra={"best_val_acc": best_val_acc, "best_val_loss": best_val_loss},
                )
                logger.info(f"  ↑ Best model saved (val_acc={best_val_acc:.3f})")
            elif val_metrics["val_loss"] < best_val_loss:
                # 行为指标没提升时 best.pt 不覆盖，但记录当前最低 loss 供诊断
                best_val_loss = val_metrics["val_loss"]

    logger.info(f"Training complete. Best val acc: {best_val_acc:.3f}")
    trainer.save(ckpt_dir / "final.pt", extra={"best_val_acc": best_val_acc})


if __name__ == "__main__":
    main()
