"""
Trainer — 统一训练器

支持四个训练阶段，通过 stage 参数切换：
  stage=1: 行为克隆
  stage=2: Oracle 蒸馏
  stage=3: 离线 IQL
  stage=4: 在线 MAPPO（TODO，后续实现；当前 Stage4 复用 stage=3 的 IQL 损失）

关键修复（相对旧实现）：
  - 新增 `Trainer.load_weights()`：统一剥离 `_orig_mod.` / `module.` 前缀，
    兼容 `model` / `model_state_dict` / 裸 state_dict 三种 checkpoint 格式；
    校验 token 词表与架构版本（旧 1508/1548 词表 ckpt 报清晰错误）；
    required=True 时 missing keys 直接 raise，绝不静默随机初始化。
  - 保存 `config` / `vocab_size` / `arch_version` / `git_sha` / `data_dir` 元数据。
  - 目标网络 EMA 默认每个 optimizer step 更新一次（tau=0.01/步），
    不再每 100 步 × 0.005（等效 5e-5/步，时间常数 2 万步）。
  - 独立 policy head 的 forward/loss 透传；日志增加 policy_loss / q_std 等诊断。
  - loss 非有限时跳过该 step（不把 NaN 写进参数）。
"""
from __future__ import annotations

import copy
import logging
import os
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from rinshan.model import RinshanModel
from rinshan.model.full_model import RINSHAN_ARCH_VERSION
from rinshan.model.transformer import TransformerConfig
from rinshan.constants import GAMMA, BELIEF_WAIT_WEIGHT
from .losses import stage1_loss, distill_loss, iql_loss, compute_q_target

logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 通用工具：配置校验 / 路径解析 / checkpoint 元数据
# ─────────────────────────────────────────────────────────────────────────────

# 训练脚本已知的配置项在各自脚本里维护；这里提供统一的「未知 key」校验。
# 默认 WARNING，设置环境变量 RINSHAN_STRICT_CONFIG=1 后直接 raise。
def validate_config_keys(
    config: dict,
    known_keys,
    *,
    source: str = "config",
    strict: Optional[bool] = None,
) -> list[str]:
    """校验配置项都有消费点：未知 key 默认 warning，strict 模式 raise。"""
    if strict is None:
        strict = os.environ.get("RINSHAN_STRICT_CONFIG", "").strip().lower() in (
            "1", "true", "yes", "on",
        )
    unknown = sorted(k for k in config.keys() if k not in set(known_keys))
    if unknown:
        msg = (
            f"{source}: 发现 {len(unknown)} 个无消费点的配置项: {unknown}"
            "（拼写错误或已废弃的旧参数；请删除或改用 RINSHAN_STRICT_CONFIG=1 强制失败）"
        )
        if strict:
            raise ValueError(msg)
        logger.warning(msg)
    return unknown


_ENV_VAR_PATTERN = re.compile(
    r"\$\{[^}]+\}|\$[A-Za-z_][A-Za-z0-9_]*|%[A-Za-z_][A-Za-z0-9_]*%"
)


def resolve_path(value, base_dir=None) -> Optional[Path]:
    """
    解析配置里的路径：支持 `~`、环境变量（`$VAR` / `${VAR}` / `%VAR%`）与相对路径。

    相对路径以 base_dir（通常传项目根目录，而不是当前工作目录）为基准，
    保证从任意目录启动脚本都能找到同一份数据。
    环境变量未设置时直接 raise，而不是静默得到一个不存在的路径。
    """
    if value is None:
        return None
    s = str(value).strip()
    if not s:
        return None
    expanded = os.path.expandvars(os.path.expanduser(s))
    if _ENV_VAR_PATTERN.search(expanded):
        raise ValueError(
            f"路径中的环境变量未设置: {value!r}（展开后仍为 {expanded!r}）。"
            "请 export 对应变量，或改用相对项目根目录的路径。"
        )
    path = Path(expanded)
    if not path.is_absolute() and base_dir is not None:
        path = Path(base_dir) / path
    return path


_COMPILED_PREFIXES = ("_orig_mod.", "module.")


def strip_state_dict_prefixes(state: dict) -> dict:
    """剥离 torch.compile / DataParallel 包装前缀（可叠加，如 `module._orig_mod.x`）。"""
    out: dict = {}
    for k, v in state.items():
        key = str(k)
        changed = True
        while changed:
            changed = False
            for prefix in _COMPILED_PREFIXES:
                if key.startswith(prefix):
                    key = key[len(prefix):]
                    changed = True
                    break
        out[key] = v
    return out


def extract_state_dict(ckpt) -> dict:
    """
    从 checkpoint 中取出纯 state_dict。

    兼容：
      - Trainer.save 格式：{"model": {...}, ...}
      - 旧格式：{"model_state_dict": {...}}
      - 裸 state_dict：{param_name: tensor, ...}
      - torch.compile 保存的 `_orig_mod.` / DataParallel 的 `module.` 前缀
    """
    if not isinstance(ckpt, dict):
        raise ValueError(
            f"checkpoint 类型不支持: {type(ckpt).__name__}（期望 dict / state_dict）"
        )
    for key in ("model", "model_state_dict"):
        val = ckpt.get(key)
        if isinstance(val, dict):
            return strip_state_dict_prefixes(val)
    if ckpt and all(torch.is_tensor(v) for v in ckpt.values()):
        return strip_state_dict_prefixes(dict(ckpt))
    raise ValueError(
        "checkpoint 中没有找到模型权重"
        "（期望 'model' / 'model_state_dict' / 裸 state_dict 之一）"
    )


def checkpoint_config(ckpt) -> dict:
    """读取 checkpoint 里保存的元数据（旧 ckpt 返回空 dict）。"""
    if not isinstance(ckpt, dict):
        return {}
    meta = ckpt.get("config")
    cfg = dict(meta) if isinstance(meta, dict) else {}
    for key in ("vocab_size", "arch_version", "use_policy_head", "model_preset", "stage"):
        if key in ckpt and key not in cfg:
            cfg[key] = ckpt[key]
    return cfg


def _unwrap(model: nn.Module) -> nn.Module:
    """展开 torch.compile 的 OptimizedModule。"""
    return getattr(model, "_orig_mod", model)


def load_model_state_dict(
    model: nn.Module,
    state: dict,
    *,
    source: str = "checkpoint",
    required: bool = True,
    metadata: Optional[dict] = None,
) -> dict:
    """
    统一、可校验的权重加载（训练脚本加载上游权重一律走这里）。

    行为：
      - 剥离 `_orig_mod.` / `module.` 前缀；
      - token 词表形状不匹配 → 报清晰错误（旧 1508/1548 词表 ckpt 在此失败）；
      - checkpoint 带 policy head 但当前模型没有（或反之）→ 报清晰错误；
      - required=True 时 missing 非空 → raise；任何情况下 key 覆盖率 <99% → raise；
      - unexpected keys → WARNING（跨阶段加载允许 aux_heads 等结构性差异）。

    Returns:
        {"loaded": int, "total": int, "coverage": float,
         "missing": list[str], "unexpected": list[str]}
    """
    model = _unwrap(model)
    state = strip_state_dict_prefixes(dict(state))
    model_state = model.state_dict()
    model_keys = set(model_state.keys())
    ckpt_keys = set(state.keys())

    # ── 1. 词表 / 关键张量形状校验（先于 load_state_dict，错误信息更清晰）──
    for key in ("transformer.token_embed.weight", "belief_net.token_embed.weight"):
        if key in state and key in model_state:
            ckpt_shape = tuple(state[key].shape)
            model_shape = tuple(model_state[key].shape)
            if ckpt_shape != model_shape:
                raise RuntimeError(
                    f"{source}: token 词表不兼容 — checkpoint '{key}' shape={ckpt_shape}，"
                    f"当前模型 shape={model_shape}（vocab {ckpt_shape[0]} vs {model_shape[0]}）。"
                    "旧词表（1508/1548）checkpoint 已作废，请用新数据重新训练，"
                    "不要用旧权重热启动。"
                )

    # ── 2. 架构元数据校验（config.use_policy_head / arch_version）──────
    meta = metadata or {}
    ckpt_policy = meta.get("use_policy_head")
    current_policy = bool(getattr(model, "use_policy_head", False))
    if ckpt_policy is not None and bool(ckpt_policy) != current_policy:
        raise RuntimeError(
            f"{source}: policy head 配置不一致 — checkpoint use_policy_head="
            f"{bool(ckpt_policy)}，当前模型 use_policy_head={current_policy}。"
            "请让训练配置与 checkpoint 的 config.use_policy_head 保持一致。"
        )
    if not current_policy and any(k.startswith("policy_head.") for k in ckpt_keys):
        raise RuntimeError(
            f"{source}: checkpoint 含独立 policy head 权重，但当前模型未启用 "
            "use_policy_head（config 需设置 use_policy_head: true）。"
        )

    # ── 3. missing / unexpected / 覆盖率 ────────────────────────────────
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    total = max(len(model_keys), 1)
    loaded = len(model_keys & ckpt_keys)
    coverage = loaded / total

    if missing and required:
        raise RuntimeError(
            f"{source}: 加载权重缺少 {len(missing)}/{len(model_keys)} 个参数"
            f"（coverage={coverage:.1%}），拒绝静默随机初始化。"
            f" sample={missing[:10]}"
        )
    if coverage < 0.99:
        raise RuntimeError(
            f"{source}: 权重覆盖率过低（{coverage:.1%} < 99%），"
            f"missing={len(missing)} sample={missing[:10]}"
        )
    if unexpected:
        logger.warning(
            "%s: checkpoint 有 %d 个多余参数（已忽略，跨阶段结构性差异属正常）: %s",
            source, len(unexpected), unexpected[:10],
        )

    model.load_state_dict(state, strict=False)
    logger.info(
        "%s: 权重加载完成 loaded=%d/%d coverage=%.1f%% missing=%d unexpected=%d",
        source, loaded, len(model_keys), coverage * 100, len(missing), len(unexpected),
    )
    return {
        "loaded": loaded,
        "total": len(model_keys),
        "coverage": coverage,
        "missing": missing,
        "unexpected": unexpected,
    }


def _git_sha(root: Path) -> str:
    """读取当前 git commit（失败返回 'unknown'，不影响训练）。"""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(root), capture_output=True, text=True, timeout=5,
        )
        if out.returncode == 0 and out.stdout.strip():
            return out.stdout.strip()
    except Exception:  # pragma: no cover - 环境没有 git 时
        pass
    return "unknown"


# ─────────────────────────────────────────────────────────────────────────────
# Trainer 配置
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainerConfig:
    # ── 通用 ──────────────────────────
    stage: int = 1                  # 训练阶段 1/2/3
    device: str = "cuda"
    dtype: str  = "float32"         # "float32" / "bfloat16"
    amp: bool   = True              # 自动混合精度
    compile: bool = False           # torch.compile 加速（需要 PyTorch >= 2.2）

    # ── 模型 ──────────────────────────
    model_preset: str = "base"      # "nano" / "base" / "large"
    use_policy_head: bool = False   # 独立候选策略头（新训练在 yaml 显式开启）
    data_dir: str = ""              # 仅写入 checkpoint 元数据，便于追溯数据来源

    # ── 优化器 ────────────────────────
    lr: float           = 3e-4
    weight_decay: float = 0.1
    max_grad_norm: float= 1.0
    grad_accum_steps: int = 1

    # ── LR Schedule ───────────────────
    warmup_steps: int   = 1000
    total_steps: int    = 100_000
    # cosine_t_max: cosine 退火的完整周期长度（步数）。
    # 不填（或填 0）时自动退化为旧行为：total_steps - warmup_steps。
    # 设置后 total_steps 只控制「训练跑多少步」，两者完全独立。
    # 典型用法：先跑 50k 探索，cosine_t_max=150000 保持完整 LR 曲线不变形。
    cosine_t_max: int = 0

    # ── 保存 ──────────────────────────
    save_dir: str = "checkpoints"
    save_every: int = 5000
    log_every:  int = 100

    # ── IQL 专用 ──────────────────────
    # 目标网络 EMA：
    #   target_update_every=1 + target_ema_tau=0.01 → 每步 EMA（默认，时间常数~100 步）
    #   target_update_every=N>1 → 每 N 步用同一个 tau 更新一次（旧语义）。
    #   旧实现是每 100 步 × tau=0.005（等效 5e-5/步，时间常数 2 万步），
    #   target 跟不上训练模型，已被本次重构废弃。
    target_update_every: int = 1
    target_ema_tau: float = 0.01
    gamma: float = GAMMA            # Bellman 折扣因子
    cql_weight: float = -1.0        # <0 表示使用 constants 默认值，>=0 则覆盖
    weights_only_save: bool = False  # True = 只存 model/target 权重，跳过 optimizer/scheduler
    # ── Belief Net 权重（Stage 1/2/3 可调）─────
    belief_weight: float = 1.0      # Belief BCE 损失相对主损失的权重
    belief_pos_weight: float = 2.4  # 正样本权重，补偿有牌(29%)/无牌(71%)不均衡
    wait_weight: float = BELIEF_WAIT_WEIGHT  # wait BCE 相对 belief 的权重

    bc_weight: float = 0.0          # Stage3 anchor：AWR/BC 正则权重
    reward_clip: float = 20.0       # Stage3 GRP 2.0 reward clip
    value_clip: float = 50.0        # Stage3 value/q clip
    adv_clip: float = 20.0          # Stage3 advantage clip for AWR
    awr_temperature: float = 3.0    # Stage3 AWR temperature
    awr_max_weight: float = 20.0    # Stage3 AWR max sample weight
    game_expectile: float = 0.95    # GRP 2.0: game branch expectile
    hand_expectile: float = 0.70    # GRP 2.0: hand branch expectile
    game_reward_weight: float = 1.0 # game branch reward scale
    hand_reward_weight: float = 1.0 # hand branch reward scale


class Trainer:
    def __init__(
        self,
        cfg: TrainerConfig,
        transformer_cfg: Optional[TransformerConfig] = None,
    ):
        self.cfg = cfg
        self.step = 0
        self.micro_step = 0
        self.save_dir = Path(cfg.save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)

        # ── 设备和精度 ────────────────
        self.device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
        self.dtype  = torch.bfloat16 if cfg.dtype == "bfloat16" else torch.float32
        self.amp    = cfg.amp and self.device.type == "cuda"

        # ── 模型 ──────────────────────
        if transformer_cfg is None:
            transformer_cfg = TransformerConfig.from_preset(cfg.model_preset)
        self.transformer_cfg = transformer_cfg
        # large 模型自动开启 gradient checkpointing，以层重计算换显存
        use_grad_ckpt = (cfg.model_preset == "large")
        if use_grad_ckpt:
            logger.info("Gradient checkpointing enabled (large model)")
        self.model = RinshanModel(
            transformer_cfg=transformer_cfg,
            use_belief=True,
            use_aux=(cfg.stage == 1),
            gradient_checkpointing=use_grad_ckpt,
            use_policy_head=cfg.use_policy_head,
        ).to(self.device)

        # ── Stage 1/2：冻结全部 V head（v_game_net / v_hand_net）──────────────
        # 原因：Dueling 架构中 q = v + a - mean(a)，CE loss 对 v 的梯度恒为零。
        # v 完全游离于监督之外，只受 weight_decay / bias 漂移驱动，会跑偏到 -数万。
        # Stage1 只需要学弃牌偏好（a_net），V 值交给 Stage2 用 GRP reward 从零学。
        # 冻结后 migrate_stage1_weights 的"v 归零"策略也能永久保持，无需每次手动处理。
        #
        # 启用独立 policy head 后，Stage1/2 的 BC/蒸馏都作用在 policy head 上，
        # qv_head 的 a_* 分支同样不参与监督；一并冻结，避免无梯度参数被
        # weight decay 拖着漂移（Q 值统一交给 Stage3 IQL 的 Bellman 学习）。
        if cfg.stage in (1, 2):
            frozen_prefixes = ["qv_head.v_game_net", "qv_head.v_hand_net"]
            if cfg.use_policy_head:
                frozen_prefixes += ["qv_head.a_game_net", "qv_head.a_hand_net"]
            for name, param in self.model.named_parameters():
                if any(prefix in name for prefix in frozen_prefixes):
                    param.requires_grad_(False)
            if cfg.stage == 1:
                logger.info(
                    "Stage 1: v_*_net%s frozen "
                    "(V-value learning deferred to Stage 2/3)",
                    " + qv a_* heads (policy head enabled)" if cfg.use_policy_head else "",
                )
            else:
                logger.info(
                    "Stage 2: v_*_net%s frozen "
                    "(distill gradient on v is always zero; V-value learning deferred to Stage 3 IQL)",
                    " + qv a_* heads (policy head enabled)" if cfg.use_policy_head else "",
                )

        # 目标网络（Stage 3 用）
        self.target_model: Optional[RinshanModel] = None
        if cfg.stage == 3:
            # 注意：必须在 torch.compile 之前 deepcopy，避免 OptimizedModule 深拷贝失败
            self.target_model = copy.deepcopy(self.model)
            self.target_model.requires_grad_(False)
            # 目标网络永远 eval（QVHead 内有 Dropout，训练模式下 target 会带噪声）
            self.target_model.eval()

        # torch.compile
        # grad checkpointing 开启时不能 compile：
        #   - compile 整个模型：AOT autograd 穿透 checkpoint 边界，把 24 层内入一个大 kernel -> OOM
        #   - per-block compile：masked_fill data-dependent op 导致 fullgraph=True 持续重编译
        # 结论：有 grad_ckpt 时不用 compile；grad_ckpt 本身已等效于 -30% 成本
        if cfg.compile and self.device.type == "cuda" and not use_grad_ckpt:
            logger.info("Compiling model with torch.compile (mode=default)...")
            self.model = torch.compile(self.model, mode="default", fullgraph=False)
        elif cfg.compile and use_grad_ckpt:
            logger.info("torch.compile skipped (incompatible with gradient checkpointing, see comment)")

        # Oracle 模型（Stage 2 用，外部传入）
        self.oracle_model: Optional[RinshanModel] = None

        # ── 优化器 ────────────────────
        # 权重衰减只对 weight，不对 bias 和 norm
        decay_params    = []
        no_decay_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.endswith(".weight") and "norm" not in name and "embed" not in name:
                decay_params.append(param)
            else:
                no_decay_params.append(param)

        self.optimizer = AdamW(
            [
                {"params": decay_params,    "weight_decay": cfg.weight_decay},
                {"params": no_decay_params, "weight_decay": 0.0},
            ],
            lr=cfg.lr,
            betas=(0.9, 0.95),
            eps=1e-8,
        )

        # LR Schedule: Linear warmup → Cosine decay
        warmup_scheduler   = LinearLR(
            self.optimizer, start_factor=0.01, total_iters=cfg.warmup_steps
        )
        _cosine_t_max = cfg.cosine_t_max if cfg.cosine_t_max > 0 else (cfg.total_steps - cfg.warmup_steps)
        cosine_scheduler   = CosineAnnealingLR(
            self.optimizer, T_max=_cosine_t_max, eta_min=cfg.lr * 0.1
        )
        self.scheduler = SequentialLR(
            self.optimizer,
            schedulers=[warmup_scheduler, cosine_scheduler],
            milestones=[cfg.warmup_steps],
        )

        # GradScaler: only needed for fp16; bf16 has sufficient dynamic range
        scaler_enabled = self.amp and (self.dtype == torch.float16)
        self.scaler = torch.amp.GradScaler('cuda', enabled=scaler_enabled)

        # 参数统计
        param_counts = self.model.count_parameters()
        logger.info(f"Model parameters: {param_counts}")
        logger.info(
            "Target network EMA: every %d step(s), tau=%.4g  (per-step-equivalent tau=%.3g)",
            max(1, int(cfg.target_update_every)),
            float(cfg.target_ema_tau),
            1 - (1 - float(cfg.target_ema_tau)) ** (1.0 / max(1, int(cfg.target_update_every))),
        )

        # 仓库 commit（写入 checkpoint 元数据，便于追溯）
        self.git_sha = _git_sha(Path(__file__).resolve().parents[2])
        # data_dir 先解析成绝对路径再写元数据（解析失败不阻塞训练）
        try:
            self.data_dir = str(resolve_path(cfg.data_dir, Path(__file__).resolve().parents[2]) or "")
        except ValueError:
            self.data_dir = str(cfg.data_dir or "")

    # ── 内部工具 ────────────────────────────────────────────────

    def _raw_model(self) -> nn.Module:
        """返回未编译的 nn.Module（torch.compile 的 OptimizedModule 在 _orig_mod 下）。"""
        return _unwrap(self.model)

    def _to_device(self, value):
        """安全地把可选 Tensor/字典移动到 device。"""
        if value is None:
            return None
        if isinstance(value, torch.Tensor):
            return value.to(self.device)
        if isinstance(value, dict):
            return {k: self._to_device(v) for k, v in value.items()}
        return value

    def set_oracle_model(self, oracle: RinshanModel):
        """Stage 2 时传入预训练好的 Oracle 模型"""
        self.oracle_model = oracle.to(self.device).eval()
        self.oracle_model.requires_grad_(False)

    # ── 权重加载（统一入口）─────────────────────────────────────

    def _validate_checkpoint_metadata(self, metadata: dict, source: str) -> None:
        """校验 checkpoint 元数据与当前模型/配置是否一致。"""
        cur_vocab = int(self.transformer_cfg.vocab_size)
        ckpt_vocab = metadata.get("vocab_size")
        if ckpt_vocab is not None and int(ckpt_vocab) != cur_vocab:
            raise RuntimeError(
                f"{source}: checkpoint vocab_size={int(ckpt_vocab)} 与当前模型 "
                f"vocab_size={cur_vocab} 不一致。旧词表（1508/1548）checkpoint 已作废，"
                "请用新数据重新训练。"
            )
        ckpt_arch = metadata.get("arch_version")
        if ckpt_arch is None:
            logger.warning(
                "%s: checkpoint 缺少 arch_version 元数据（旧格式），依赖 state_dict 形状校验",
                source,
            )
        elif int(ckpt_arch) > RINSHAN_ARCH_VERSION:
            raise RuntimeError(
                f"{source}: checkpoint arch_version={int(ckpt_arch)} 高于当前实现 "
                f"v{RINSHAN_ARCH_VERSION}，拒绝加载（请升级代码）"
            )
        ckpt_policy = metadata.get("use_policy_head")
        if ckpt_policy is not None and bool(ckpt_policy) != bool(self.cfg.use_policy_head):
            raise RuntimeError(
                f"{source}: checkpoint use_policy_head={bool(ckpt_policy)} 与配置 "
                f"use_policy_head={bool(self.cfg.use_policy_head)} 不一致。"
                "新训练应在 yaml 设置 use_policy_head: true；旧政策头 ckpt 不可混用。"
            )
        ckpt_preset = metadata.get("model_preset")
        if ckpt_preset is not None and str(ckpt_preset) != str(self.cfg.model_preset):
            raise RuntimeError(
                f"{source}: checkpoint model_preset={ckpt_preset} 与配置 "
                f"model_preset={self.cfg.model_preset} 不一致（模型规模不同）"
            )
        ckpt_stage = metadata.get("stage")
        if ckpt_stage is not None and int(ckpt_stage) != int(self.cfg.stage):
            logger.info(
                "%s: 跨阶段加载 checkpoint（stage=%s → 当前 stage=%s）",
                source, ckpt_stage, self.cfg.stage,
            )

    def load_weights(
        self,
        path,
        *,
        required: bool = True,
        include_target: bool = False,
        source: Optional[str] = None,
    ) -> dict:
        """
        加载上游/初始化权重（训练脚本统一使用）。

        Args:
            path: checkpoint 路径（不存在直接 FileNotFoundError，绝不静默从零开始）
            required: True 时 missing keys 非空直接 raise
            include_target: Stage3 初始化时同时加载 target network
        """
        p = Path(path)
        source = source or f"load_weights({p})"
        if not p.is_file():
            raise FileNotFoundError(
                f"{source}: checkpoint 不存在: {p}。"
                "如果这是上游阶段权重（stage1_ckpt/stage2_ckpt），必须先完成上游训练；"
                "不允许静默随机初始化。"
            )
        ckpt = torch.load(p, map_location=self.device, weights_only=True)
        metadata = checkpoint_config(ckpt)
        self._validate_checkpoint_metadata(metadata, source)
        state = extract_state_dict(ckpt)
        stats = load_model_state_dict(
            self._raw_model(), state,
            source=source, required=required, metadata=metadata,
        )
        if include_target:
            if self.target_model is None:
                raise RuntimeError(f"{source}: include_target=True 但当前 Trainer 没有 target_model")
            load_model_state_dict(
                self.target_model, state,
                source=f"{source} → target_model", required=required, metadata=metadata,
            )
        return stats

    # ── 前向 + 损失 ─────────────────────────────────────────────

    def _belief_loss_kwargs(self) -> dict:
        """Belief/Wait 辅助损失的统一权重（yaml 配置项必须有消费点）。"""
        return {
            "belief_weight": float(self.cfg.belief_weight),
            "wait_weight": float(self.cfg.wait_weight),
            "belief_pos_weight": float(self.cfg.belief_pos_weight),
        }

    def _forward_and_loss(self, batch: dict) -> tuple[torch.Tensor, dict]:
        """根据当前 stage 计算前向传播和损失"""
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.dtype,
            enabled=self.amp,
            cache_enabled=False,   # 禁止 AMP kernel cache 占用额外显存
        ):
            # 通用前向传播
            out = self.model(
                tokens=self._to_device(batch["tokens"]),
                candidate_mask=self._to_device(batch["candidate_mask"]),
                pad_mask=self._to_device(batch.get("pad_mask")),
                belief_tokens=self._to_device(batch.get("belief_tokens")),
                belief_pad_mask=self._to_device(batch.get("belief_pad_mask")),
                compute_aux=(self.cfg.stage == 1),
            )

            action_idx = batch["action_idx"].to(self.device)
            reward = batch.get("reward")
            if reward is not None:
                reward = reward.to(self.device).float()
            reward_game = batch.get("reward_game")
            if reward_game is not None:
                reward_game = reward_game.to(self.device).float()
            reward_hand = batch.get("reward_hand")
            if reward_hand is not None:
                reward_hand = reward_hand.to(self.device).float()

            # ── Stage 1: 行为克隆 ────
            if self.cfg.stage == 1:
                aux_t = batch.get("aux_targets", {}) or {}
                actual_hands = batch.get("actual_hands")
                return stage1_loss(
                    q=out.q,
                    policy_logits=out.policy_logits,
                    action_idx=action_idx,
                    belief_logits=out.belief_logits,
                    wait_logits=out.wait_logits,
                    actual_hands=(self._to_device(actual_hands).float()
                                  if actual_hands is not None else None),
                    opp_wait_tiles=(self._to_device(aux_t["opp_wait_tiles"]).float()
                                    if "opp_wait_tiles" in aux_t else None),
                    opp_tenpai_mask=(self._to_device(aux_t["opp_tenpai_mask"]).float()
                                     if "opp_tenpai_mask" in aux_t else None),
                    aux_preds=out.aux_preds,
                    aux_targets={k: self._to_device(v)
                                 for k, v in aux_t.items()
                                 if k not in ("opp_wait_tiles", "opp_tenpai_mask")},
                    **self._belief_loss_kwargs(),
                )

            # ── Stage 2: Oracle 蒸馏 ──
            elif self.cfg.stage == 2:
                assert self.oracle_model is not None, "Oracle model not set for Stage 2"
                with torch.no_grad():
                    oracle_out = self.oracle_model(
                        tokens=self._to_device(batch["oracle_tokens"]),
                        candidate_mask=self._to_device(batch["candidate_mask"]),
                        pad_mask=self._to_device(batch.get("oracle_pad_mask")),
                    )
                total, losses = distill_loss(
                    student_q=out.q,
                    oracle_q=oracle_out.q,
                    policy_logits=out.policy_logits,
                    oracle_policy_logits=getattr(oracle_out, "policy_logits", None),
                    action_idx=action_idx,
                )

                # ── Belief + Wait 辅助损失（Stage2 顺带训练，让 wait_head 收敛）──
                aux_t = batch.get("aux_targets", {}) or {}
                actual_hands  = batch.get("actual_hands")
                opp_wait      = aux_t.get("opp_wait_tiles")
                opp_mask      = aux_t.get("opp_tenpai_mask")
                has_belief    = out.belief_logits is not None and actual_hands is not None
                has_wait      = out.wait_logits is not None and opp_wait is not None

                if has_belief or has_wait:
                    from .losses import belief_and_wait_loss

                    bw_loss, bw_dict = belief_and_wait_loss(
                        belief_logits  = out.belief_logits if has_belief else None,
                        wait_logits    = out.wait_logits   if has_wait   else None,
                        actual_hands   = self._to_device(actual_hands).float() if has_belief else None,
                        opp_wait_tiles = self._to_device(opp_wait).float()     if has_wait   else None,
                        opp_tenpai_mask= self._to_device(opp_mask).float() if opp_mask is not None else None,
                        **self._belief_loss_kwargs(),
                    )
                    total = total + bw_loss
                    losses.update(bw_dict)
                    losses["loss_finite"] = bool(
                        losses.get("loss_finite", True)
                        and torch.isfinite(total.detach()).all().item()
                    )
                    losses["total"] = float(total.detach().cpu())

                return total, losses

            # ── Stage 3: 离线 IQL ─────
            elif self.cfg.stage == 3:
                assert self.target_model is not None
                missing = [k for k in ("next_tokens", "next_candidate_mask") if k not in batch]
                if missing:
                    raise KeyError(
                        f"Stage3 IQL batch 缺少字段 {missing}；"
                        "请用 MjaiDataset(stage=3) 或 online_buffer 构造 (s, s') 对"
                    )
                done = batch.get("done", batch.get("is_done"))
                if done is None:
                    raise KeyError(
                        "Stage3 IQL batch 缺少 'done'/'is_done' 字段（用于屏蔽终止样本的 next state）"
                    )
                with torch.no_grad():
                    # next state target，用于 Bellman 目标 r + γV(s')
                    next_out = self.target_model(
                        tokens=self._to_device(batch["next_tokens"]),
                        candidate_mask=self._to_device(batch["next_candidate_mask"]),
                        pad_mask=self._to_device(batch.get("next_pad_mask")),
                        belief_tokens=self._to_device(batch.get("next_belief_tokens")),
                        belief_pad_mask=self._to_device(batch.get("next_belief_pad_mask")),
                    )
                    # current state target Q，用于 expectile V-loss
                    target_out = self.target_model(
                        tokens=self._to_device(batch["tokens"]),
                        candidate_mask=self._to_device(batch["candidate_mask"]),
                        pad_mask=self._to_device(batch.get("pad_mask")),
                        belief_tokens=self._to_device(batch.get("belief_tokens")),
                        belief_pad_mask=self._to_device(batch.get("belief_pad_mask")),
                    )
                    q_target_val = compute_q_target(target_out, action_idx)
                    arange = torch.arange(action_idx.shape[0], device=action_idx.device)
                    q_target_game = target_out.q_game[arange, action_idx]
                    q_target_hand = target_out.q_hand[arange, action_idx]

                # 在线场景允许通过 batch["_online_cql_weight"] 覆盖 CQL 权重
                cql_w = batch.get("_online_cql_weight", None)
                extra_kwargs = {}
                if cql_w is not None:
                    extra_kwargs["cql_weight"] = float(cql_w)
                    extra_kwargs["offline"] = False
                elif self.cfg.cql_weight >= 0:
                    extra_kwargs["cql_weight"] = self.cfg.cql_weight  # yaml 覆盖

                total, losses = iql_loss(
                    q=out.q,
                    v=out.v,
                    v_next=next_out.v,
                    action_idx=action_idx,
                    reward=reward,
                    done=self._to_device(done).bool(),
                    q_target=q_target_val,
                    policy_logits=out.policy_logits,
                    gamma=float(self.cfg.gamma),
                    bc_weight=self.cfg.bc_weight,
                    reward_clip=self.cfg.reward_clip,
                    value_clip=self.cfg.value_clip,
                    adv_clip=self.cfg.adv_clip,
                    awr_temperature=self.cfg.awr_temperature,
                    awr_max_weight=self.cfg.awr_max_weight,
                    q_game=out.q_game,
                    v_game=out.v_game,
                    v_next_game=next_out.v_game,
                    reward_game=reward_game,
                    q_target_game=q_target_game,
                    q_hand=out.q_hand,
                    v_hand=out.v_hand,
                    v_next_hand=next_out.v_hand,
                    reward_hand=reward_hand,
                    q_target_hand=q_target_hand,
                    game_expectile=self.cfg.game_expectile,
                    hand_expectile=self.cfg.hand_expectile,
                    game_reward_weight=self.cfg.game_reward_weight,
                    hand_reward_weight=self.cfg.hand_reward_weight,
                    **extra_kwargs,
                )

                # ── Stage3 Belief + Wait 辅助损失 ────────────────────────────
                from .losses import belief_and_wait_loss

                aux_t        = batch.get("aux_targets", {}) or {}
                actual_hands = batch.get("actual_hands")
                opp_wait     = aux_t.get("opp_wait_tiles")
                opp_mask     = aux_t.get("opp_tenpai_mask")
                has_belief   = out.belief_logits is not None and actual_hands is not None
                has_wait     = out.wait_logits   is not None and opp_wait     is not None
                if has_belief or has_wait:
                    bw_loss, bw_dict = belief_and_wait_loss(
                        belief_logits   = out.belief_logits if has_belief else None,
                        wait_logits     = out.wait_logits   if has_wait   else None,
                        actual_hands    = self._to_device(actual_hands).float() if has_belief else None,
                        opp_wait_tiles  = self._to_device(opp_wait).float()     if has_wait   else None,
                        opp_tenpai_mask = self._to_device(opp_mask).float() if opp_mask is not None else None,
                        **self._belief_loss_kwargs(),
                    )
                    total = total + bw_loss
                    losses.update(bw_dict)
                    losses["loss_finite"] = bool(
                        losses.get("loss_finite", True)
                        and torch.isfinite(total.detach()).all().item()
                    )
                    losses["total"] = float(total.detach().cpu())

                return total, losses

            else:
                raise ValueError(f"Stage {self.cfg.stage} not implemented in Trainer")

    # ── 训练步 ──────────────────────────────────────────────────

    def train_step(self, batch: dict) -> dict:
        """执行一步训练，返回 loss 字典。

        step 口径统一为 optimizer update step：
        - micro_step: 每个 mini-batch +1（仅内部统计梯度累积进度）
        - step:       每次真正 optimizer.step() 后 +1（用于 warmup/val/save/resume）
        """
        self.model.train()
        loss, loss_dict = self._forward_and_loss(batch)

        loss_finite = bool(loss_dict.get("loss_finite", True)) and bool(
            torch.isfinite(loss.detach()).all().item()
        )
        if not loss_finite:
            # 非有限 loss 不入反向图，避免 NaN 梯度污染参数（不是静默替换成 1e3）
            logger.error(
                "[micro %d] non-finite loss (total=%s); skip this step. components=%s",
                self.micro_step,
                loss_dict.get("total"),
                {k: v for k, v in loss_dict.items()
                 if isinstance(v, float) and v != v},
            )
            self.optimizer.zero_grad(set_to_none=True)
            loss_dict["did_update"] = False
            loss_dict["micro_step"] = self.micro_step
            loss_dict["update_step"] = self.step
            loss_dict["skipped_nonfinite"] = True
            return loss_dict

        # 梯度累积
        loss_scaled = loss / self.cfg.grad_accum_steps
        self.scaler.scale(loss_scaled).backward()
        self.micro_step += 1

        did_update = False
        if self.micro_step % self.cfg.grad_accum_steps == 0:
            self.scaler.unscale_(self.optimizer)
            grad_norm = nn.utils.clip_grad_norm_(
                self.model.parameters(), self.cfg.max_grad_norm
            )
            if not torch.isfinite(grad_norm):
                logger.warning("Non-finite grad norm detected; skipping optimizer step")
                self.optimizer.zero_grad(set_to_none=True)
            else:
                self.scaler.step(self.optimizer)
                self.scaler.update()
                self.optimizer.zero_grad(set_to_none=True)
                self.scheduler.step()
                self.step += 1
                did_update = True

                # 目标网络 EMA 软更新（Stage 3）：默认每步更新
                update_every = max(1, int(self.cfg.target_update_every))
                if self.cfg.stage == 3 and self.step % update_every == 0:
                    self._update_target_network()

                # 定期日志（按 update step）
                if self.step % self.cfg.log_every == 0:
                    self._log_metrics(loss_dict)

                # 定期保存（按 update step）
                if self.step % self.cfg.save_every == 0:
                    self.save(self.save_dir / f"checkpoint_{self.step}.pt")

        loss_dict["did_update"] = did_update
        loss_dict["micro_step"] = self.micro_step
        loss_dict["update_step"] = self.step
        return loss_dict

    def _log_metrics(self, loss_dict: dict) -> None:
        """按阶段打印关键分量（含 policy_loss / q_std 诊断）。"""
        lr = self.scheduler.get_last_lr()[0]
        if self.cfg.stage == 2:
            keys = [("kl", "kl"), ("bc", "bc"),
                    ("belief", "bel"), ("wait", "wait"), ("q_std", "q_std"),
                    ("total", "total")]
        elif self.cfg.stage == 3:
            keys = [("q_loss", "q"), ("v_loss", "v"), ("policy_loss", "bc"),
                    ("bc_loss", "bc_raw"), ("cql_loss", "cql"),
                    ("q_std", "q_std"), ("policy_entropy", "ent"),
                    ("belief", "bel"), ("wait", "wait"),
                    ("done_ratio", "done"), ("total", "total")]
        else:
            keys = [("action", "bc"), ("policy_loss", "policy"), ("q_std", "q_std"),
                    ("policy_entropy", "ent"), ("belief", "bel"),
                    ("total", "total")]
        parts = "  ".join(
            f"{short}={loss_dict[key]:.4f}" for key, short in keys if key in loss_dict
        )
        logger.info(f"[step {self.step}] {parts}  lr={lr:.2e}")

    def _update_target_network(self):
        """EMA 软更新目标网络。

        tau 由 `target_ema_tau` 控制（默认 0.01/步，时间常数 ~100 步）；
        `target_update_every=N` 时每 N 步更新一次、每次仍用同一个 tau（旧语义，
        用于兼容 Stage4 等外部调用方）。旧实现的「每 100 步 ×0.005」在
        default 配置下已不再出现。
        """
        tau = float(self.cfg.target_ema_tau)
        if not (0.0 < tau <= 1.0):
            raise ValueError(f"target_ema_tau 必须在 (0, 1] 内，当前 {tau}")
        with torch.no_grad():
            for p_src, p_tgt in zip(
                self.model.parameters(), self.target_model.parameters()
            ):
                p_tgt.data.mul_(1 - tau).add_(tau * p_src.data)

    # ── 保存 / 恢复 ─────────────────────────────────────────────

    def _checkpoint_metadata(self) -> dict:
        """checkpoint 元数据：架构 + 数据来源 + commit，加载时用于校验。"""
        arch = {}
        try:
            arch = self._raw_model().architecture_config()
        except Exception:  # pragma: no cover - 自定义 model 无该方法时
            arch = {
                "arch_version": RINSHAN_ARCH_VERSION,
                "use_policy_head": bool(self.cfg.use_policy_head),
                "vocab_size": int(self.transformer_cfg.vocab_size),
            }
        meta = {
            "stage":        int(self.cfg.stage),
            "model_preset": str(self.cfg.model_preset),
            "data_dir":     self.data_dir,
            "git_sha":      self.git_sha,
            "target_ema_tau": float(self.cfg.target_ema_tau),
            "target_update_every": int(self.cfg.target_update_every),
            "use_policy_head": bool(self.cfg.use_policy_head),
            "vocab_size":   int(self.transformer_cfg.vocab_size),
            "arch_version": int(RINSHAN_ARCH_VERSION),
        }
        meta.update(arch)
        return meta

    def save(self, path: Path, extra: dict | None = None):
        if self.cfg.weights_only_save:
            payload = {
                "step":         self.step,
                "micro_step":   self.micro_step,
                "stage":        self.cfg.stage,
                "model":        self._raw_model().state_dict(),
                "target_model": self.target_model.state_dict()
                                if self.target_model else None,
            }
        else:
            payload = {
                "step":         self.step,
                "micro_step":   self.micro_step,
                "stage":        self.cfg.stage,
                "model":        self._raw_model().state_dict(),
                "target_model": self.target_model.state_dict()
                                if self.target_model else None,
                "optimizer":    self.optimizer.state_dict(),
                "scheduler":    self.scheduler.state_dict(),
                "scaler":       self.scaler.state_dict(),
            }
        # 把训练 lr 存进去，重启时自动检测是否需要 reset
        payload["lr"] = self.cfg.lr
        # 架构 / 数据 / commit 元数据（加载时校验 vocab/arch/policy head）
        metadata = self._checkpoint_metadata()
        payload["config"] = metadata
        payload["vocab_size"] = metadata["vocab_size"]
        payload["arch_version"] = metadata["arch_version"]
        payload["model_config"] = metadata
        if extra:
            payload.update(extra)
        torch.save(payload, path)
        logger.info(f"Saved checkpoint → {path} (step {self.step})")

    def _fix_scheduler_T_max(self):
        """resume 后，用当前 config 校正 CosineAnnealingLR 的 T_max。

        load_state_dict 会把 checkpoint 里固化的旧 T_max 写回来。
        若 yaml 里的 total_steps 与训练初始值不同（如从 100k 改成 120k），
        cosine 会在旧 T_max 处反弹。此方法强制对齐到当前 config。
        """
        import math
        T_max_correct = (
            self.cfg.cosine_t_max if self.cfg.cosine_t_max > 0
            else (self.cfg.total_steps - self.cfg.warmup_steps)
        )
        eta_min       = self.cfg.lr * 0.1
        base_lr       = self.cfg.lr

        # SequentialLR._schedulers[1] 是 CosineAnnealingLR
        sched_state = self.scheduler.state_dict()
        cosine_state = sched_state["_schedulers"][1]
        T_max_old = cosine_state["T_max"]

        if T_max_old == T_max_correct:
            return  # 已经正确，无需修正

        # 重算当前 step 对应的正确 LR
        t = cosine_state["last_epoch"]  # cosine 内部计时（= global_step - warmup_steps）
        new_lr = eta_min + 0.5 * (base_lr - eta_min) * (1 + math.cos(math.pi * t / T_max_correct))

        # 直接修改 scheduler 内部状态
        cosine_state["T_max"] = T_max_correct
        cosine_state["_last_lr"] = [new_lr, new_lr]
        sched_state["_last_lr"]  = [new_lr, new_lr]
        self.scheduler.load_state_dict(sched_state)

        logger.info(
            f"[scheduler] T_max corrected: {T_max_old} → {T_max_correct}  "
            f"lr: {cosine_state['_last_lr'][0]:.4e} → {new_lr:.4e}"
        )

    def load(self, path: Path):
        """断点续训：恢复权重 + optimizer/scheduler/scaler + step（严格校验元数据）。"""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"resume checkpoint 不存在: {path}")
        ckpt = torch.load(path, map_location=self.device, weights_only=True)
        metadata = checkpoint_config(ckpt)
        self._validate_checkpoint_metadata(metadata, source=f"resume({path})")

        self.step = int(ckpt["step"])
        # 旧 checkpoint 不含 micro_step；默认对齐到完整 update 边界。
        self.micro_step = int(ckpt.get("micro_step", self.step * self.cfg.grad_accum_steps))

        load_model_state_dict(
            self._raw_model(), extract_state_dict(ckpt),
            source=f"resume({path})", required=True, metadata=metadata,
        )
        if self.target_model is not None and ckpt.get("target_model"):
            load_model_state_dict(
                self.target_model, strip_state_dict_prefixes(dict(ckpt["target_model"])),
                source=f"resume({path}) → target_model", required=True, metadata=metadata,
            )

        ckpt_lr = ckpt.get("lr", None)
        if ckpt_lr is not None and abs(ckpt_lr - self.cfg.lr) > 1e-12:
            # lr 发生变化：只恢复权重，optimizer/scheduler 用新 lr 重建
            logger.info(
                f"lr changed ({ckpt_lr:.2e} → {self.cfg.lr:.2e}): "
                f"weights loaded, optimizer/scheduler reset"
            )
        else:
            # lr 一致：完整恢复；若是 weights_only checkpoint，则仅恢复权重
            if all(k in ckpt for k in ("optimizer", "scheduler", "scaler")):
                self.optimizer.load_state_dict(ckpt["optimizer"])
                self.scheduler.load_state_dict(ckpt["scheduler"])
                self.scaler.load_state_dict(ckpt["scaler"])
                # ── 校正 T_max ──────────────────────────────────────────────
                # load_state_dict 会把旧 checkpoint 里固化的 T_max 写回来，
                # 如果 total_steps 在 yaml 里改过（如从 100k 改成 120k），
                # 必须用当前 config 重新算 T_max 并修正，否则 cosine 会
                # 在旧 T_max 处反弹回升，相当于进入第二个周期。
                self._fix_scheduler_T_max()
            else:
                logger.info("weights-only checkpoint detected: optimizer/scheduler/scaler kept freshly initialized")
        logger.info(f"Loaded checkpoint ← {path} (step {self.step}, lr={self.cfg.lr:.2e})")
