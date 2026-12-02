"""
train_stage2.py — Stage 2: Oracle 蒸馏

用"看全牌的 Oracle 模型"指导学生模型（只看公开信息）。
天凤牌谱包含完整的全流程信息（含对手手牌），因此可直接使用真 Oracle 蒸馏。

Oracle 模型以全信息序列（己方手牌 + 三家对手手牌）作为输入，
输出软标签分布指导学生模型，使学生在只能观测公开信息的条件下
尽量逼近全知视角下的决策分布。

Policy Head 重构后的约定：
  - 学生 config 显式 `use_policy_head: true`：蒸馏 KL 与 BC 都作用在独立
    policy logits 上；Oracle 仍然是纯 Q 模型（train_oracle.py 未启用 policy head），
    因此 KL 是「学生策略分布 → Oracle Q 分布」的行为蒸馏。
  - Stage1 权重必须存在且能严格加载（Trainer.load_weights required=True），
    不再允许 strict=False 静默随机初始化。
  - is_done 语义已由 dataset.py 修正：每个 (game, player) 的最后一条样本都 done，
    Stage2 数据（stage=2）不受影响。

Usage:
    python scripts/train_stage2.py configs/stage2_base.yaml --stage1_ckpt checkpoints/stage1_base/best.pt
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))

from rinshan.utils.config import load_config
from rinshan.model.full_model import RinshanModel
from rinshan.model.transformer import TransformerConfig
from rinshan.data import MjaiDataset, collate_fn
from rinshan.training import Trainer, TrainerConfig
from rinshan.training.trainer import (
    checkpoint_config,
    extract_state_dict,
    load_model_state_dict,
    resolve_path,
    validate_config_keys,
)

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("train_stage2")

# 本脚本实际消费的配置项（未知 key warning / RINSHAN_STRICT_CONFIG=1 报错）
_KNOWN_CONFIG_KEYS = {
    "stage", "model_preset", "use_policy_head",
    "stage1_ckpt", "oracle_ckpt", "resume_ckpt",
    "data_dir", "val_ratio", "shuffle_buffer",
    "belief_weight", "belief_pos_weight", "wait_weight",
    "lr", "weight_decay", "warmup_steps", "total_steps", "cosine_t_max",
    "batch_size", "grad_accum_steps", "max_grad_norm",
    "compile", "dtype", "amp",
    "save_dir", "save_every", "log_every", "val_every", "patience",
    "device", "num_workers", "pin_memory",
}


def _resolve(value, name: str):
    path = resolve_path(value, _PROJECT_ROOT)
    if path is None:
        raise ValueError(f"配置项 {name} 为空，无法解析路径")
    return path


# ─────────────────────────────────────────────────────────────────────────────
# 模型加载（严格校验）
# ─────────────────────────────────────────────────────────────────────────────

def _load_oracle_model(ckpt_path: Path, preset: str, device) -> RinshanModel:
    """加载 Oracle 模型：结构不匹配 / 词表不兼容时直接 raise（不允许静默随机初始化）。"""
    from rinshan.constants import MAX_ORACLE_SEQ_LEN

    oracle_transformer_cfg = TransformerConfig.from_preset(preset)
    oracle_transformer_cfg.max_seq_len = MAX_ORACLE_SEQ_LEN
    oracle_model = RinshanModel(
        transformer_cfg=oracle_transformer_cfg,
        use_belief=False,
        use_aux=False,
        use_policy_head=False,   # Oracle 始终是纯 Q 模型
    ).to(device)

    raw = torch.load(ckpt_path, map_location=device, weights_only=True)
    metadata = checkpoint_config(raw)
    if metadata.get("use_policy_head"):
        raise RuntimeError(
            f"oracle_ckpt={ckpt_path} 的 config.use_policy_head=True，但 Stage2 Oracle "
            "按纯 Q 模型加载。请用 train_oracle.py 重新训练不带 policy head 的 Oracle。"
        )
    load_model_state_dict(
        oracle_model, extract_state_dict(raw),
        source=f"oracle_ckpt({ckpt_path})", required=True, metadata=metadata,
    )
    return oracle_model


def _measure_oracle_kl(
    trainer,
    val_ds,
    batch_size: int,
    n_batches: int = 50,
) -> tuple[float, float]:
    """测量当前 Oracle-Student KL 散度和 Q 值绝对差，用于判断蒸馏信号强度。

    学生侧优先用 policy logits（policy head 训练时），否则退回 Q。
    """
    import torch.nn.functional as F
    trainer.model.eval()
    trainer.oracle_model.eval()
    diag_loader = DataLoader(val_ds, batch_size=batch_size, collate_fn=collate_fn,
                             num_workers=0, pin_memory=False)
    kl_sum = q_gap_sum = 0.0
    n = 0
    with torch.no_grad():
        for db in diag_loader:
            s_out = trainer.model(
                tokens          = trainer._to_device(db["tokens"]),
                candidate_mask  = trainer._to_device(db["candidate_mask"]),
                pad_mask        = trainer._to_device(db.get("pad_mask")),
                belief_tokens   = trainer._to_device(db.get("belief_tokens")),
                belief_pad_mask = trainer._to_device(db.get("belief_pad_mask")),
            )
            o_out = trainer.oracle_model(
                tokens         = trainer._to_device(db["oracle_tokens"]),
                candidate_mask = trainer._to_device(db["candidate_mask"]),
                pad_mask       = trainer._to_device(db.get("oracle_pad_mask")),
            )
            s_logits = s_out.policy_logits if s_out.policy_logits is not None else s_out.q
            sq = s_logits.float().masked_fill(s_logits == float('-inf'), -1e9)
            oq = o_out.q.float().masked_fill(o_out.q == float('-inf'), -1e9)
            kl_sum    += F.kl_div(F.log_softmax(sq / 2.0, dim=-1),
                                   F.softmax(oq / 2.0, dim=-1),
                                   reduction='batchmean').item()
            q_gap_sum += (oq - sq).abs().mean().item()
            n += 1
            if n >= n_batches:
                break
    trainer.model.train()
    return kl_sum / max(n, 1), q_gap_sum / max(n, 1)


# finetune_oracle 已移除。
# Oracle 必须通过 train_oracle.py 独立训练后，在 yaml 中以 oracle_ckpt 指定路径。
# 这样保证蒸馏信号来源可复现，不依赖启动时的自动修补。


def main():
    if len(sys.argv) < 2:
        print("Usage: python train_stage2.py <config.yaml> --stage1_ckpt <path>")
        sys.exit(1)

    cfg = load_config(sys.argv[1], sys.argv[2:])
    validate_config_keys(cfg, _KNOWN_CONFIG_KEYS, source=sys.argv[1])
    logger.info(f"Config: {cfg}")
    if int(cfg.get("stage", 2)) != 2:
        raise ValueError(f"stage2 配置的 stage 必须是 2，实际 {cfg.get('stage')!r}")

    stage1_ckpt = cfg.get("stage1_ckpt", "")
    if not stage1_ckpt:
        raise ValueError(
            "必须指定 stage1_ckpt（config 或 --stage1_ckpt）；"
            "Stage2 不允许从随机初始化开始"
        )
    stage1_path = _resolve(stage1_ckpt, "stage1_ckpt")

    # ── 数据 ─────────────────────────────────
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

    train_ds = MjaiDataset(train_files, shuffle_files=True,
                           shuffle_buffer=cfg.get("shuffle_buffer", 2000), stage=2)
    val_ds   = MjaiDataset(val_files, shuffle_files=False,
                           shuffle_buffer=500, stage=2)

    batch_size  = cfg.get("batch_size", 64)
    num_workers = int(cfg.get("num_workers", 2))
    pin_memory  = bool(cfg.get("pin_memory", True))
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                              collate_fn=collate_fn,
                              num_workers=num_workers, pin_memory=pin_memory)
    val_loader   = DataLoader(val_ds, batch_size=batch_size*2,
                              collate_fn=collate_fn,
                              num_workers=num_workers, pin_memory=pin_memory)

    # ── Trainer（Stage 2）─────────────────────
    save_dir = _resolve(cfg.get("save_dir", "checkpoints/stage2"), "save_dir")
    trainer_cfg = TrainerConfig(
        stage            = 2,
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
        total_steps      = int(cfg.get("total_steps", 50_000)),
        cosine_t_max     = int(cfg.get("cosine_t_max", 0)),
        save_dir         = str(save_dir),
        save_every       = int(cfg.get("save_every", 5000)),
        log_every        = int(cfg.get("log_every", 100)),
        belief_weight     = float(cfg.get("belief_weight", 1.0)),
        belief_pos_weight = float(cfg.get("belief_pos_weight", 2.4)),
        wait_weight       = float(cfg.get("wait_weight", 0.1)),
    )
    trainer = Trainer(trainer_cfg)
    device  = trainer.device

    # 从 Stage 1 加载权重（学生网络初始化）—— required，不让 silent random init
    logger.info(f"Loading Stage 1 weights from {stage1_path}")
    trainer.load_weights(stage1_path, required=True,
                         source=f"stage2 stage1_ckpt({stage1_path})")

    # Oracle：必须从 train_oracle.py 训练好的 checkpoint 加载
    # 不允许用 Stage1 权重直接初始化（那样 Oracle 不会利用对手手牌）
    oracle_ckpt_raw = cfg.get("oracle_ckpt", "")
    if not oracle_ckpt_raw:
        raise FileNotFoundError(
            "oracle_ckpt 为空：Stage2 必须先运行 train_oracle.py 训练 Oracle，"
            "  python scripts/train_oracle.py configs/oracle_base.yaml"
        )
    oracle_ckpt_path = _resolve(oracle_ckpt_raw, "oracle_ckpt")
    if not oracle_ckpt_path.is_file():
        raise FileNotFoundError(
            f"oracle_ckpt not found: {oracle_ckpt_path}（配置值 {cfg.get('oracle_ckpt')!r}）\n"
            "请先运行 train_oracle.py 训练 Oracle，再运行 Stage2。\n"
            "  python scripts/train_oracle.py configs/oracle_base.yaml"
        )
    logger.info(f"Oracle = {oracle_ckpt_path}")
    oracle_model = _load_oracle_model(
        oracle_ckpt_path, cfg.get("model_preset", "base"), device,
    )
    trainer.set_oracle_model(oracle_model)

    ckpt_dir  = save_dir
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    total_steps = int(cfg.get("total_steps", 50_000))
    val_every   = int(cfg.get("val_every", 1000))
    best_val_loss = float("inf")
    patience = int(cfg.get("patience", 8))   # 连续 N 次 val 不改善则停止
    patience_counter = 0

    # ── Resume from checkpoint ────────────────
    resume_ckpt = cfg.get("resume_ckpt", "")
    if not resume_ckpt:
        # 优先用编号最大的 checkpoint 续跑（保证进度不丢失）
        # best.pt 只追踪最优模型，不用于 resume（否则重启会倒退回最优 step）
        existing = sorted(
            ckpt_dir.glob("checkpoint_*.pt"),
            key=lambda p: int(p.stem.split("_")[-1])
        )
        if existing:
            resume_ckpt = str(existing[-1])
    if resume_ckpt:
        resume_path = _resolve(resume_ckpt, "resume_ckpt")
        peek = torch.load(resume_path, map_location="cpu", weights_only=True)
        best_val_loss    = float(peek.get("best_val_loss", float("inf")))
        patience_counter = int(peek.get("patience_counter", 0))
        del peek
        trainer.load(resume_path)
        logger.info(
            f"Resumed from {resume_path} at step {trainer.step}, "
            f"best_val_loss={best_val_loss:.4f}, patience={patience_counter}/{patience}"
        )

    # ── Oracle KL 诊断（仅做信息展示，不自动 fine-tune）────────────────
    diag_kl, diag_gap = _measure_oracle_kl(trainer, val_ds, batch_size)
    logger.info(
        f"[diag] Oracle-Student KL={diag_kl:.4f}  Q_abs_gap={diag_gap:.4f}"
    )
    # _measure_oracle_kl 内部用 temperature=2.0 软化分布，正常收敛值约 0.005-0.02
    # 阈值 0.002：低于此值说明 Oracle 与 Student 几乎无差别，蒸馏信号不足
    if diag_kl < 0.002:
        logger.warning(
            f"[diag] ⚠ KL={diag_kl:.4f} 极低（temp=2.0 尺度下）。"
            " Oracle 与 Student 分布几乎相同，蒸馏信号不足。"
            " 请用 diagnose_oracle.py 确认 oracle_kl（原始尺度）> 0.25。"
        )
    else:
        logger.info(
            f"[diag] ✓ KL={diag_kl:.4f}（temp=2.0）信号充足，蒸馏可正常进行。"
            " （原始尺度 KL 可用 diagnose_oracle.py 查看）"
        )
    # ── end diag ─────────────────────────────────────────────────────────

    logger.info(f"Starting Stage 2 (self-distillation) for {total_steps} steps")

    # 移动平均窗口（用于训练 log 的趋势判断）
    _ema_alpha = 0.05           # 越小越平滑，约等于最近 20 步平均
    _ema:      dict[str, float] = {}
    _ema_prev: dict[str, float] = {}   # 上一个 log_every 周期的 EMA，用于算方向
    log_every  = int(cfg.get("log_every",  100))
    save_every = int(cfg.get("save_every", 5000))

    def _update_ema(d: dict) -> None:
        for k, v in d.items():
            if isinstance(v, float):
                _ema[k] = v if k not in _ema else (1 - _ema_alpha) * _ema[k] + _ema_alpha * v

    def _trend(key: str) -> str:
        """返回 ↓ / ↑ / → 趋势符号（和上一周期 EMA 对比）"""
        if key not in _ema or key not in _ema_prev:
            return ""
        delta = _ema[key] - _ema_prev[key]
        if delta < -0.001:
            return "↓"
        if delta > 0.001:
            return "↑"
        return "→"

    step = trainer.step
    for batch in train_loader:
        if step >= total_steps:
            break

        loss_dict = trainer.train_step(batch)
        step = trainer.step
        did_update = bool(loss_dict.get("did_update", False))
        if not did_update:
            continue
        _update_ema(loss_dict)

        # 定期保存后，把 best_val_loss / patience_counter 追加进 checkpoint
        # （trainer.save() 内部不知道这两个变量，在此 patch）
        if step % save_every == 0:
            ckpt_path = ckpt_dir / f"checkpoint_{step}.pt"
            if ckpt_path.exists():
                patch = torch.load(ckpt_path, map_location="cpu", weights_only=True)
                patch["best_val_loss"]   = best_val_loss
                patch["patience_counter"] = patience_counter
                torch.save(patch, ckpt_path)

        # EMA 摘要行：每 log_every 步追加一行趋势，紧跟 trainer 内部的瞬时 log
        if step % log_every == 0:
            ema_kl    = _ema.get("kl",    float("nan"))
            ema_bc    = _ema.get("bc",    float("nan"))
            ema_bel   = _ema.get("belief", float("nan"))
            ema_wait  = _ema.get("wait",   float("nan"))
            ema_score = ema_kl + 0.3 * ema_bc
            logger.info(
                f"[ema  {step}] "
                f"kl={ema_kl:.4f}{_trend('kl')}  "
                f"bc={ema_bc:.4f}{_trend('bc')}  "
                f"bel={ema_bel:.4f}{_trend('belief')}  "
                f"wait={ema_wait:.4f}{_trend('wait')}  "
                f"score(kl+0.3bc)={ema_score:.4f}"
                + ("" if "kl" in _ema_prev else "  (warming up)")
            )
            # 快照当前 EMA，供下一周期计算趋势
            _ema_prev.update(_ema)

        if step % val_every == 0:
            trainer.model.eval()
            val_kl = 0.0
            val_bc = 0.0
            val_total = 0.0
            n_val = 0
            val_bel = val_wait = 0.0
            # belief 准确率（每步算一次，用于判断 BeliefNet 是否收敛）
            bel_tp = bel_total = 0
            with torch.no_grad():
                for vb in val_loader:
                    _, ld = trainer._forward_and_loss(vb)
                    val_kl    += ld.get("kl", 0.0)
                    val_bc    += ld.get("bc", 0.0)
                    val_bel   += ld.get("belief", 0.0)
                    val_wait  += ld.get("wait", 0.0)
                    val_total += ld.get("total", 0.0)
                    # 顺带算 belief 二分类准确率
                    s_out = trainer.model(
                        tokens=trainer._to_device(vb["tokens"]),
                        candidate_mask=trainer._to_device(vb["candidate_mask"]),
                        pad_mask=trainer._to_device(vb.get("pad_mask")),
                        belief_tokens=trainer._to_device(vb.get("belief_tokens")),
                        belief_pad_mask=trainer._to_device(vb.get("belief_pad_mask")),
                    )
                    if s_out.belief_logits is not None and vb.get("actual_hands") is not None:
                        ah = trainer._to_device(vb["actual_hands"]).float()
                        pred = (s_out.belief_probs > 0.5).float()
                        tgt  = (ah > 0).float()
                        bel_tp    += (pred * tgt).sum().item()
                        bel_total += tgt.sum().item()
                    n_val += 1
                    if n_val >= 200:
                        break
            trainer.model.train()
            n = max(n_val, 1)
            val_kl /= n; val_bc /= n; val_bel /= n; val_wait /= n; val_total /= n
            bel_recall = bel_tp / max(bel_total, 1)   # 有牌的位置预测对了多少
            val_score = val_kl + 0.3 * val_bc   # KL 主导，BC 作约束
            is_best = val_score < best_val_loss
            best_tag = " ← best" if is_best else ""
            logger.info(
                f"[val step={step}] kl={val_kl:.4f}  bc={val_bc:.4f}  "
                f"bel={val_bel:.4f}  wait={val_wait:.4f}  "
                f"bel_recall={bel_recall:.3f}  "
                f"score(kl+0.3bc)={val_score:.4f}  total={val_total:.4f}"
                f"  best={best_val_loss:.4f}  patience={patience_counter}/{patience}{best_tag}"
            )
            if is_best:
                best_val_loss = val_score
                patience_counter = 0
                trainer.save(
                    ckpt_dir / "best.pt",
                    extra={"best_val_loss": best_val_loss, "patience_counter": patience_counter},
                )
                logger.info(f"New best saved (score={best_val_loss:.4f})")
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    logger.info(f"Early stopping at step {step} (no improvement for {patience} evals)")
                    break

    logger.info("Stage 2 complete")
    trainer.save(ckpt_dir / "final.pt", extra={"best_val_loss": best_val_loss})


if __name__ == "__main__":
    main()
