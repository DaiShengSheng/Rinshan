"""
train_stage4.py — Stage 4: 在线强化学习 + League 自对弈闭环

流程（每轮 iteration）：
  1. [Generate]  模型快照 + League 历史对手 → Rust 自对弈 → GameRecord
  2. [Parse]     GameRecord → OnlineBuffer（Transition 队列）
  3. [Train]     从 OnlineBuffer 采样 mini-batch → 在线 IQL 梯度更新
  4. [Snapshot]  每隔 snapshot_every 轮把当前模型存入 League

Usage:
    python scripts/train_stage4.py configs/stage4_nano.yaml \\
        --stage3_ckpt checkpoints/stage3_nano_stable/best.pt

    # 只校验配置 / checkpoint / 模型结构（不跑自对弈与训练）
    python scripts/train_stage4.py configs/stage4_nano.yaml --dry-run

Config 关键字段（见 configs/stage4_*.yaml）：
    stage3_ckpt  Stage3 权重路径（必须存在；Stage4 不允许从随机初始化开始）
    n_iters              总迭代轮数
    train_steps_per_iter 每轮训练步数
    reward_clip          IQL reward 裁剪阈值（默认 200，见 loss 端同名参数）
    self_play.n_games_per_iter  每轮自对弈局数
    self_play.game_length       hanchan / tonpuu
    self_play.backend           rust_self_play（默认）/ python_arena
    league.max_size             League 历史池大小（默认 8）
    league.latest_weight        当前模型被采样概率（默认 0.5）
    league.snapshot_every       每多少轮存一次 snapshot（默认 10）
    buffer.capacity             Replay buffer 容量（默认 50000）

关键修复（相对旧实现）：
  - 加载 checkpoint 时剥离 torch.compile 的 `_orig_mod.` 前缀，并校验 missing keys，
    避免 strict=False 造成的「静默随机初始化」。
  - stage3_ckpt 不存在时直接 raise，不再 warning 后从零开始。
  - 自对弈生成在独立线程 + 独立 eval 模型快照上执行（定期从训练模型同步
    state_dict，eval() + inference_mode），训练模型只在前台更新。
  - 生成线程异常带完整 traceback 上抛；退出时等待/告警，不静默吞掉。
  - Rust 自对弈日志的 libriichi 牌名（E/S/W/N/P/F/C、5mr/5pr/5sr）会转换为
    MjaiSimulator 支持的 mjai 牌名后再进入 OnlineBuffer。
"""
from __future__ import annotations

import argparse
import json as _json
import logging
import queue
import sys
import threading
import time
import traceback
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parents[1]))

from rinshan.utils.config    import load_config
from rinshan.training        import Trainer, TrainerConfig
from rinshan.model.full_model import RinshanModel
from rinshan.model.transformer import TransformerConfig
from rinshan.constants       import MODEL_CONFIGS
from rinshan.self_play.agent          import RinshanAgent, RandomAgent
from rinshan.self_play.arena          import Arena, GameRecord
from rinshan.self_play.league         import League
from rinshan.self_play.online_buffer  import OnlineBuffer
from rinshan.self_play.libriichi_agent import LibriichiBoostedAgent, libriichi_available

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("train_stage4")

# 注意：libriichi 可用性只在 main() 里报告，避免 --help / --dry-run 时产生噪声


# ─────────────────────────────────────────────
# 模型 / checkpoint 工具
# ─────────────────────────────────────────────

def _strip_prefix(sd: dict) -> dict:
    """剥掉 torch.compile 保存的 `_orig_mod.` 前缀。"""
    if any(k.startswith("_orig_mod.") for k in sd):
        sd = {k.replace("_orig_mod.", "", 1): v for k, v in sd.items()}
    return sd


def _extract_state_dict(ckpt) -> dict:
    """兼容 trainer.save / 裸 state_dict / model_state_dict 三种格式。"""
    if isinstance(ckpt, dict):
        for key in ("model", "model_state_dict"):
            val = ckpt.get(key)
            if isinstance(val, dict):
                return _strip_prefix(dict(val))
        # 裸 state_dict：所有 key 都对应 tensor
        if ckpt and all(torch.is_tensor(v) for v in ckpt.values()):
            return _strip_prefix(dict(ckpt))
    raise ValueError(
        "checkpoint 中没有找到模型权重（期望 'model' / 'model_state_dict' / 裸 state_dict）"
    )


def _checked_load_state_dict(model: torch.nn.Module, state: dict, *, source: str) -> None:
    """
    加载 state_dict 并显式校验：
      - 剥掉 `_orig_mod.` 前缀
      - missing 非空 → 直接 raise（绝不静默随机初始化）
      - unexpected 非空 → warning（保留旧 checkpoint 兼容性）
    """
    state = _strip_prefix(dict(state))
    model_keys = set(model.state_dict().keys())
    missing    = sorted(model_keys - set(state.keys()))
    unexpected = sorted(set(state.keys()) - model_keys)
    if missing:
        raise RuntimeError(
            f"{source}: 缺少 {len(missing)} 个参数（不会静默随机初始化）。"
            f" sample={missing[:10]}"
        )
    if unexpected:
        logger.warning(
            "%s: checkpoint 有 %d 个多余参数（已忽略）: %s",
            source, len(unexpected), unexpected[:10],
        )
    model.load_state_dict(state, strict=False)


# 由 _load_model 依据 Stage3 checkpoint 的 config 设置；后续新建的 trainer/league/
# 生成快照模型必须使用同一架构（否则 policy head 会被静默丢弃）。
_USE_POLICY_HEAD: bool = False


def _ckpt_use_policy_head(ckpt: dict) -> bool:
    if not isinstance(ckpt, dict):
        return False
    cfg = ckpt.get("config") or {}
    return bool(cfg.get("use_policy_head", False))


def _new_model(preset: str, device: torch.device) -> RinshanModel:
    cfg_dict = MODEL_CONFIGS[preset]
    model = RinshanModel(
        TransformerConfig(**cfg_dict),
        use_belief=True,
        use_aux=False,
        use_policy_head=_USE_POLICY_HEAD,
    )
    return model.to(device)


def _plain_state_dict(model: torch.nn.Module) -> dict:
    """取未编译模块的 state_dict（自动展开 OptimizedModule）。"""
    base = getattr(model, "_orig_mod", model)
    return _strip_prefix(base.state_dict())


def _unwrap_model(model: torch.nn.Module) -> torch.nn.Module:
    return getattr(model, "_orig_mod", model)


def _load_model(preset: str, ckpt_path: str, device: torch.device) -> RinshanModel:
    """从 Stage3 checkpoint 加载模型；路径不存在 / 权重不匹配时直接 raise。"""
    if not ckpt_path:
        raise ValueError("stage3_ckpt 为空：Stage4 必须从 Stage3 权重初始化")
    path = Path(ckpt_path)
    if not path.is_file():
        raise FileNotFoundError(
            f"stage3_ckpt 不存在: {path}（Stage4 必须从 Stage3 权重初始化，"
            f"禁止静默随机初始化）"
        )

    ckpt = torch.load(path, map_location=device, weights_only=True)
    global _USE_POLICY_HEAD
    _USE_POLICY_HEAD = _ckpt_use_policy_head(ckpt)
    model = _new_model(preset, device)
    state = _extract_state_dict(ckpt)
    _checked_load_state_dict(model, state, source=f"stage3_ckpt({path})")
    logger.info(
        "Loaded Stage3 weights from %s (preset=%s, %d tensors, use_policy_head=%s)",
        path, preset, len(state), _USE_POLICY_HEAD,
    )
    return model


# ─────────────────────────────────────────────
# Rust 日志 → mjai 事件
# ─────────────────────────────────────────────

# libriichi（Rust）日志使用 Mortal 风格牌名；MjaiSimulator 使用 tenhou/mjai 风格。
_LR_HONOR_TO_MJAI = {
    "E": "1z", "S": "2z", "W": "3z", "N": "4z",
    "P": "5z", "F": "6z", "C": "7z",
}
_LR_AKA_TO_MJAI = {"5mr": "0m", "5pr": "0p", "5sr": "0s"}


def _lr_pai_to_mjai(pai):
    if not isinstance(pai, str):
        return pai
    return _LR_HONOR_TO_MJAI.get(pai) or _LR_AKA_TO_MJAI.get(pai) or pai


def _normalize_libriichi_events(events: list[dict]) -> list[dict]:
    """把 Rust libriichi 牌名转换为 mjai 牌名（幂等）。"""
    normalized: list[dict] = []
    for ev in events:
        e = dict(ev)
        if "pai" in e:
            e["pai"] = _lr_pai_to_mjai(e["pai"])
        if "dora_marker" in e:
            e["dora_marker"] = _lr_pai_to_mjai(e["dora_marker"])
        if "ura_markers" in e and isinstance(e["ura_markers"], list):
            e["ura_markers"] = [_lr_pai_to_mjai(p) for p in e["ura_markers"]]
        if "consumed" in e and isinstance(e["consumed"], list):
            e["consumed"] = [_lr_pai_to_mjai(p) for p in e["consumed"]]
        if "tehais" in e and isinstance(e["tehais"], list):
            e["tehais"] = [
                [_lr_pai_to_mjai(p) for p in hand] if isinstance(hand, list) else hand
                for hand in e["tehais"]
            ]
        normalized.append(e)
    return normalized


def _records_from_rust_results(results) -> list[GameRecord]:
    """把 libriichi.arena.GameResult 转成 OnlineBuffer 可消费的 GameRecord。"""
    records: list[GameRecord] = []
    for i, r in enumerate(results):
        kyoku_logs: list[list[dict]] = []
        current: list[dict] = []
        for line in r.dump_json_log().splitlines():
            if not line.strip():
                continue
            ev = _json.loads(line)
            etype = ev.get("type")
            if etype in ("start_game", "end_game"):
                continue
            current.append(ev)
            if etype == "end_kyoku":
                kyoku_logs.append(_normalize_libriichi_events(current))
                current = []

        if current:
            # 日志尾部缺少 end_kyoku：最后一段不完整，丢弃并显式记录
            logger.warning(
                "Rust 日志 #%d 尾部缺少 end_kyoku，丢弃 %d 个事件", i, len(current)
            )
        if not kyoku_logs:
            raise RuntimeError(f"Rust 日志 #{i} 没有可解析的 kyoku（seed={r.seed}）")

        scores = [int(s) for s in r.scores]
        ranks  = [int(x) for x in r.rankings()]
        names  = list(r.names)
        if len(scores) != 4 or sorted(ranks) != [0, 1, 2, 3]:
            raise ValueError(
                f"Rust 日志 #{i} 终局数据非法: scores={scores} ranks={ranks}"
            )

        records.append(GameRecord(
            game_id      = f"rust_sp_{r.seed[0]}_{i:06d}",
            seed         = tuple(r.seed),
            agent_names  = names,
            final_scores = scores,
            ranks        = ranks,
            kyoku_logs   = kyoku_logs,
        ))
    return records


# ─────────────────────────────────────────────
# Agent / 自对弈
# ─────────────────────────────────────────────

def _token_protocol_available() -> bool:
    """Rust token 协议可用性（Rust 编码状态/候选，Python 只做前向）。"""
    try:
        import libriichi
        return bool(hasattr(libriichi, "rinshan_encode_debug"))
    except Exception:
        return False


def _make_agent(model: RinshanModel, name: str, device: torch.device, sp_cfg: dict):
    """构造 Rust arena 用的 agent。

    优先使用 Rust token 协议（`RinshanTorchAgent`）：状态/候选/token 编码全部在
    Rust，Python 只做模型前向。旧版 `LibriichiBoostedAgent` 会重放 Python 状态并
    编码，仅作为没有新 libriichi 时的兼容路径。
    """
    kwargs = dict(
        model=model,
        name=name,
        device=str(device),
        temperature=float(sp_cfg.get("temperature", 0.8)),
        top_p=float(sp_cfg.get("top_p", 0.9)),
        greedy=bool(sp_cfg.get("greedy", False)),
    )
    if _token_protocol_available():
        from rinshan.self_play.token_agent import RinshanTorchAgent
        return RinshanTorchAgent(**kwargs)
    if libriichi_available():
        return LibriichiBoostedAgent(**kwargs, enable_rule_based_agari_guard=True)
    return RinshanAgent(**kwargs)


def _build_agents(
    gen_model: RinshanModel,
    league: League,
    device: torch.device,
    sp_cfg: dict,
    preset: str,
    n_seats: int = 4,
) -> list:
    """
    Python Arena 路径（同步 fallback / 调试）：
      - 至少 1 席用当前模型快照
      - 其余席位从 League 采样历史模型（League 为空则 RandomAgent）
    """
    temp    = float(sp_cfg.get("temperature", 0.8))
    top_p   = float(sp_cfg.get("top_p", 0.9))
    greedy  = bool(sp_cfg.get("greedy", False))
    AgentCls = LibriichiBoostedAgent if libriichi_available() else RinshanAgent

    agents = []
    for i in range(n_seats):
        if i == 0:
            agents.append(AgentCls(
                model=gen_model,
                name="current",
                device=str(device),
                temperature=temp, top_p=top_p, greedy=greedy,
            ))
            continue

        sd = league.sample_state_dict()
        if sd is not None:
            opp_model = _new_model(preset, torch.device("cpu"))
            _checked_load_state_dict(opp_model, sd, source="league opponent(python arena)")
            opp_model.eval()
            agents.append(AgentCls(
                model=opp_model,
                name=f"league_{i}",
                device="cpu",
                temperature=temp, top_p=top_p, greedy=greedy,
            ))
        else:
            agents.append(RandomAgent(name=f"random_{i}", seed=i))
    return agents


def _run_rust_self_play(
    gen_model: RinshanModel,
    opp_state: dict | None,
    device: torch.device,
    sp_cfg: dict,
    preset: str,
    iteration: int,
) -> list[GameRecord]:
    """
    Rust 自对弈后端（在生成线程中调用，只使用 gen_model 快照）。

    - opp_state 非空：TwoVsTwo（当前快照 2 席 vs League 采样 2 席）
    - opp_state 为空：SelfPlay（四席同模）

    注意：模型创建在 inference_mode 之外完成，只有真正的对局推进在
    inference_mode 内（避免在 inference_mode 中创建 Parameter）。
    """
    n_games        = int(sp_cfg.get("n_games_per_iter", 32))
    parallel_games = int(sp_cfg.get("parallel_games", n_games))
    parallel_games = max(1, min(parallel_games, n_games))
    if n_games <= 0:
        raise ValueError(f"self_play.n_games_per_iter 必须 > 0，实际 {n_games}")

    all_results: list = []
    generated = 0

    if opp_state is not None:
        # ── TwoVsTwo: 当前模型 2 席 vs League 历史对手 2 席 ──────────────
        from libriichi.arena import TwoVsTwo

        if n_games % 2 != 0:
            n_games += 1
        if parallel_games % 2 != 0:
            parallel_games += 1

        opp_model = _new_model(preset, torch.device("cpu"))
        _checked_load_state_dict(opp_model, opp_state, source="league opponent(rust arena)")
        opp_model.eval()

        agent_cur = _make_agent(gen_model, "current", device, sp_cfg)
        agent_opp = _make_agent(opp_model, "league", torch.device("cpu"), sp_cfg)

        arena = TwoVsTwo(disable_progress_bar=True)
        while generated < n_games:
            wave = min(parallel_games, n_games - generated)
            with torch.inference_mode():
                results = arena.py_vs_py(
                    agent_cur, agent_opp,
                    (iteration * 100000 + generated, 0),
                    wave // 2,
                )
            all_results.extend(results)
            generated += wave
    else:
        # ── SelfPlay: League 为空，四席同模 ──────────────────────────────
        from libriichi.arena import SelfPlay

        agent = _make_agent(gen_model, "current", device, sp_cfg)
        arena = SelfPlay(disable_progress_bar=True)
        while generated < n_games:
            wave = min(parallel_games, n_games - generated)
            with torch.inference_mode():
                results = arena.py_self_play(
                    agent,
                    (iteration * 100000 + generated, 0),
                    wave,
                )
            all_results.extend(results)
            generated += wave

    if not all_results:
        raise RuntimeError(
            f"iter {iteration}: Rust 自对弈没有产出任何对局"
            f"（n_games={n_games}, parallel_games={parallel_games}）"
        )
    return _records_from_rust_results(all_results)


# ─────────────────────────────────────────────
# 异步生成（独立线程 + 独立 eval 模型快照）
# ─────────────────────────────────────────────

class _EvalModelSnapshot:
    """
    自对弈专用的独立模型快照。

    生成线程只读这份快照；训练线程只更新自己的 model。主线程在两次
    自对弈之间调用 sync_from() 复制 state_dict（此时训练线程不在更新，
    因此不存在权重竞争），保证生成侧永远处于 eval() 且权重一致。
    """

    def __init__(self, preset: str, device: torch.device):
        self.preset = preset
        self.device = device
        self.model  = _new_model(preset, device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.sync_count = 0

    def sync_from(self, train_model: torch.nn.Module) -> None:
        state = _plain_state_dict(train_model)
        _checked_load_state_dict(
            self.model, state, source=f"stage4 gen-snapshot(sync #{self.sync_count + 1})"
        )
        self.model.eval()
        self.sync_count += 1

    @property
    def param_count(self) -> int:
        return sum(p.numel() for p in self.model.parameters())


class _GenerationJob:
    """
    在后台 daemon 线程执行一次自对弈生成；结果 / 异常通过 queue 回传。

    result() 会在调用线程重新抛出异常（附带生成线程的完整 traceback），
    确保生成失败不会被静默吞掉。
    """

    def __init__(self, fn, *, name: str = "stage4-selfplay"):
        self._queue: queue.Queue = queue.Queue(maxsize=1)
        self._thread = threading.Thread(target=self._worker, args=(fn,),
                                        name=name, daemon=True)
        self._thread.start()

    def _worker(self, fn) -> None:
        try:
            self._queue.put(("ok", fn()))
        except BaseException as exc:  # noqa: BLE001 - 必须捕获并回传给主线程
            self._queue.put(("err", exc, traceback.format_exc()))

    def result(self):
        status, *payload = self._queue.get()
        if status == "err":
            exc, tb = payload
            raise RuntimeError(f"自对弈生成线程异常:\n{tb}") from exc
        return payload[0]

    @property
    def alive(self) -> bool:
        return self._thread.is_alive()

    def join(self, timeout: float | None = None) -> None:
        self._thread.join(timeout)


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

def parse_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        description="Rinshan Stage 4：在线 IQL + League 自对弈",
    )
    parser.add_argument("config", nargs="?", help="configs/stage4_*.yaml")
    parser.add_argument("--stage3_ckpt", default=None,
                        help="覆盖配置中的 stage3_ckpt（必须存在）")
    parser.add_argument("--device", default=None, help="覆盖训练设备")
    parser.add_argument("--n_iters", type=int, default=None, help="覆盖迭代轮数")
    parser.add_argument("--save_dir", default=None, help="覆盖保存目录")
    parser.add_argument("--reward_clip", type=float, default=None,
                        help="IQL reward 裁剪阈值（默认 200）")
    parser.add_argument("--value_clip", type=float, default=None,
                        help="IQL value 裁剪阈值（默认 200）")
    parser.add_argument("--dry-run", action="store_true",
                        help="只校验配置 / checkpoint / 模型结构，不跑自对弈与训练")
    args, unknown = parser.parse_known_args(argv)
    if not args.config:
        parser.error("必须提供 config yaml 路径（用法见 --help）")
    # 其余 `--key value` 交给 load_config 覆盖配置
    args.overrides = unknown
    return args


# ─────────────────────────────────────────────
# 主训练循环
# ─────────────────────────────────────────────

def main(argv: list[str] | None = None):
    args = parse_args(argv)
    cfg = load_config(args.config, args.overrides)
    for cli_key in ("stage3_ckpt", "device", "n_iters", "save_dir",
                    "reward_clip", "value_clip"):
        val = getattr(args, cli_key)
        if val is not None:
            cfg[cli_key] = val
    logger.info("Stage 4 config:\n%s", cfg)

    # 启动时报告 libriichi 状态
    if libriichi_available():
        logger.info("libriichi available: candidate generation will use Rust engine")
    else:
        logger.warning(
            "libriichi NOT available: falling back to pure Python candidate generation"
        )

    # ── 基础参数 ───────────────────────────────
    device_str    = cfg.get("device", "cpu")
    device        = torch.device(device_str if torch.cuda.is_available() else "cpu")
    preset        = cfg.get("model_preset", "base")
    stage3_ckpt   = str(cfg.get("stage3_ckpt", "") or "")
    n_iters       = int(cfg.get("n_iters", 100))
    train_steps   = int(cfg.get("train_steps_per_iter", 500))
    batch_size    = int(cfg.get("batch_size", 32))
    save_dir      = Path(cfg.get("save_dir", "checkpoints/stage4"))
    save_every    = int(cfg.get("save_every", 10))      # 单位：iter
    log_every     = int(cfg.get("log_every", 1))        # 单位：iter
    reward_clip   = float(cfg.get("reward_clip", 200.0))
    value_clip    = float(cfg.get("value_clip", 200.0))

    if n_iters <= 0:
        raise ValueError(f"n_iters 必须 > 0，实际 {n_iters}")
    if train_steps < 0:
        raise ValueError(f"train_steps_per_iter 必须 >= 0，实际 {train_steps}")
    if batch_size <= 0:
        raise ValueError(f"batch_size 必须 > 0，实际 {batch_size}")

    # 自对弈参数
    sp_cfg = cfg.get("self_play", {}) or {}
    n_games_per_iter  = int(sp_cfg.get("n_games_per_iter", 32))
    game_length       = sp_cfg.get("game_length", "hanchan")
    self_play_backend = sp_cfg.get("backend", "rust_self_play")
    sp_preset         = sp_cfg.get("model_preset", preset)
    if sp_preset != preset:
        # League 里存的是按顶层 preset 构建的 state_dict，对手模型必须同结构
        logger.warning(
            "self_play.model_preset(%s) != model_preset(%s)，统一使用 %s",
            sp_preset, preset, preset,
        )
        sp_preset = preset

    # League 参数
    lc_cfg           = cfg.get("league", {}) or {}
    league_max_size  = int(lc_cfg.get("max_size", 8))
    league_lw        = float(lc_cfg.get("latest_weight", 0.5))
    snapshot_every   = int(lc_cfg.get("snapshot_every", 10))

    # Buffer 参数
    buf_cfg          = cfg.get("buffer", {}) or {}
    buf_capacity     = int(buf_cfg.get("capacity", 50_000))
    warmup_samples   = int(buf_cfg.get("warmup_samples", batch_size * 4))

    # ── 初始化组件 ──────────────────────────────
    # 关键：ckpt 不存在会在这里直接 raise（不允许静默随机初始化）
    current_model = _load_model(preset, stage3_ckpt, device)

    if args.dry_run:
        snapshot = _EvalModelSnapshot(preset, torch.device("cpu"))
        snapshot.sync_from(current_model)
        logger.info(
            "[dry-run] OK: ckpt=%s preset=%s params=%.2fM gen_snapshot_sync=%d "
            "reward_clip=%.1f value_clip=%.1f",
            stage3_ckpt, preset, snapshot.param_count / 1e6,
            snapshot.sync_count, reward_clip, value_clip,
        )
        return

    save_dir.mkdir(parents=True, exist_ok=True)

    league = League(
        max_size       = league_max_size,
        latest_weight  = league_lw,
        save_dir       = save_dir / "league",
        device         = "cpu",
    )
    league.update_current(current_model, step=0)
    league.snapshot(current_model, step=0)   # 把初始模型放入池

    buffer = OnlineBuffer(
        capacity     = buf_capacity,
        rank_scale   = float(cfg.get("rank_scale", 1.0)),
        score_scale  = float(cfg.get("score_scale", 1000.0)),
        reward_clip  = reward_clip,
    )

    # Trainer（Stage 3 模式 = IQL，CQL 权重降低用于在线场景）
    trainer_cfg = TrainerConfig(
        stage        = 3,   # 复用 IQL 损失
        device       = device_str,
        dtype        = cfg.get("dtype", "float32"),
        amp          = bool(cfg.get("amp", False)),
        compile      = bool(cfg.get("compile", False)),
        model_preset = preset,
        use_policy_head = _USE_POLICY_HEAD,
        lr           = float(cfg.get("lr", 1e-5)),
        weight_decay = float(cfg.get("weight_decay", 0.01)),
        warmup_steps = int(cfg.get("warmup_steps", 100)),
        total_steps  = n_iters * train_steps + 200,
        cosine_t_max = int(cfg.get("cosine_t_max", 0)),  # 0 = 自动推断
        save_dir     = str(save_dir),
        save_every   = 999_999,   # 由外层控制
        log_every    = int(cfg.get("log_every_steps", 50)),
        target_update_every = int(cfg.get("target_update_every", 200)),
        max_grad_norm = float(cfg.get("max_grad_norm", 1.0)),
        # 缺陷修复：默认 reward_clip=20 会截断大量局奖励（实测 max|r|≈177）。
        # 这里提高到 200 并逐轮打印裁剪比例；训练配置可覆盖。
        reward_clip  = reward_clip,
        value_clip   = value_clip,
    )
    trainer = Trainer(trainer_cfg)

    # 把已加载的权重复制进 Trainer（显式校验，避免 compile 前后 key 前缀不一致）
    _checked_load_state_dict(
        _unwrap_model(trainer.model), _plain_state_dict(current_model),
        source="stage3_ckpt -> trainer.model",
    )
    if trainer.target_model is not None:
        _checked_load_state_dict(
            _unwrap_model(trainer.target_model), _plain_state_dict(current_model),
            source="stage3_ckpt -> trainer.target_model",
        )
    current_model = trainer.model   # 让两者指向同一对象

    # CQL 调低（在线场景无需强保守约束）
    online_cql_weight = float(cfg.get("online_cql_weight", 0.1))

    # 生成侧独立快照（生成线程只用它，训练模型只在前台更新）
    use_async  = (self_play_backend == "rust_self_play")
    gen_device = torch.device(sp_cfg.get("device", device_str))
    if gen_device.type == "cuda" and not torch.cuda.is_available():
        gen_device = torch.device("cpu")
    snapshot = _EvalModelSnapshot(preset, gen_device) if use_async else None
    if snapshot is not None:
        snapshot.sync_from(current_model)
        logger.info(
            "Generation snapshot ready: preset=%s device=%s params=%.2fM",
            preset, gen_device, snapshot.param_count / 1e6,
        )

    def _sample_opp_state() -> dict | None:
        # 在主线程采样，避免生成线程与 League 写操作竞争
        return league.sample_state_dict()

    def _start_generation(iteration: int) -> _GenerationJob:
        assert snapshot is not None
        opp_state = _sample_opp_state()
        return _GenerationJob(
            lambda: _run_rust_self_play(
                snapshot.model, opp_state, gen_device, sp_cfg, sp_preset, iteration,
            ),
            name=f"stage4-gen-{iteration}",
        )

    # ── 主循环 ────────────────────────────────
    logger.info(
        "Starting Stage 4: %d iters × %d games/iter + %d train_steps/iter "
        "(backend=%s, async=%s, buffer=%d, warmup=%d, reward_clip=%.1f)",
        n_iters, n_games_per_iter, train_steps,
        self_play_backend, use_async, buf_capacity, warmup_samples, reward_clip,
    )

    total_games       = 0
    total_samples     = 0
    total_train_steps = 0
    t_start           = time.time()
    pending_job: _GenerationJob | None = None

    try:
        # ── 流水线初始化：提前启动第 1 轮生成 ────────────────────────
        if use_async:
            pending_job = _start_generation(1)
            logger.info("[pipeline] Prefetching iteration 1 in background...")

        for iteration in range(1, n_iters + 1):
            t_iter = time.time()

            # ── 1. 取本轮自对弈结果（同时预取下一轮）──────────────────
            if use_async:
                assert pending_job is not None
                records = pending_job.result()
                pending_job = None
                t_gen = time.time() - t_iter

                # 下一轮生成使用「当前训练权重」的独立快照（在训练前同步）
                if iteration < n_iters:
                    snapshot.sync_from(current_model)
                    pending_job = _start_generation(iteration + 1)
            else:
                # 同步路径（Python Arena fallback）
                if self_play_backend == "rust_self_play":
                    records = _run_rust_self_play(
                        current_model, _sample_opp_state(), device,
                        sp_cfg, sp_preset, iteration,
                    )
                else:
                    agents = _build_agents(
                        current_model, league, device, sp_cfg, sp_preset,
                    )
                    arena = Arena(
                        agents         = agents,
                        n_games        = n_games_per_iter,
                        game_length    = game_length,
                        base_seed      = iteration * 1000,
                        agent_rotation = "round_robin",
                        show_progress  = False,
                    )
                    records = arena.run()
                t_gen = time.time() - t_iter

            if not records:
                raise RuntimeError(f"iter {iteration}: 自对弈没有产出任何 GameRecord")

            total_games += len(records)
            n_new = buffer.ingest_records(records)
            total_samples += n_new

            # ── 2. 训练（等 buffer 预热后才开始）──────────────────────────
            t_train_start = time.time()
            iter_losses: list[float] = []

            if buffer.size >= warmup_samples:
                for batch in buffer.iter_batches(batch_size, train_steps):
                    batch["_online_cql_weight"] = online_cql_weight
                    loss_dict = trainer.train_step(batch)
                    total_train_steps += 1
                    iter_losses.append(loss_dict["total"])
            else:
                logger.info(
                    "[iter %d] Buffer warming up (%d/%d), skipping training",
                    iteration, buffer.size, warmup_samples,
                )

            t_train = time.time() - t_train_start

            # ── 3. 更新 League 的 current 引用 ──────
            base_model = _unwrap_model(current_model)
            league.update_current(base_model, step=total_train_steps)

            # 定期 snapshot
            if iteration % snapshot_every == 0:
                league.snapshot(base_model, step=total_train_steps)
                logger.info("  League snapshot added: %s", league)

            # ── 4. 日志 ────────────────────────────
            if iteration % log_every == 0:
                avg_loss = sum(iter_losses) / max(len(iter_losses), 1)
                elapsed  = time.time() - t_start
                games_ps = total_games / max(elapsed, 1e-9)
                all_scores = [s for r in records for s in r.final_scores]
                avg_score  = sum(all_scores) / max(len(all_scores), 1)
                rstats = buffer.reward_stats()
                logger.info(
                    "[iter %4d/%d] games=%d (%.2f/s)  buf=%d  "
                    "train_steps=%d  avg_loss=%.4f  avg_score=%.0f  "
                    "t_gen=%.1fs  t_train=%.1fs  "
                    "|r| mean=%.3f max=%.3f  clip(%.0f)=%.2f%%",
                    iteration, n_iters, total_games, games_ps, buffer.size,
                    total_train_steps, avg_loss, avg_score,
                    t_gen, t_train,
                    rstats["mean_abs"], rstats["max_abs"],
                    rstats["clip_threshold"], rstats["clip_ratio"] * 100.0,
                )
                if rstats["clip_ratio"] > 0.0:
                    logger.warning(
                        "iter %d: %.2f%% 的 reward 超过裁剪阈值 %.1f"
                        "（mean|r|=%.3f, max|r|=%.3f），若比例偏高请调大 reward_clip",
                        iteration, rstats["clip_ratio"] * 100.0,
                        rstats["clip_threshold"], rstats["mean_abs"],
                        rstats["max_abs"],
                    )

            # ── 5. 保存 ────────────────────────────
            if iteration % save_every == 0:
                ckpt_path = save_dir / f"iter_{iteration:06d}.pt"
                trainer.save(ckpt_path)
                logger.info("Saved checkpoint: %s", ckpt_path)
    finally:
        if pending_job is not None:
            if pending_job.alive:
                logger.warning(
                    "训练退出时仍有自对弈生成线程在运行；等待其结束"
                    "（daemon 线程不会阻塞进程退出）"
                )
                pending_job.join(timeout=5.0)
            pending_job = None
        if snapshot is not None:
            logger.info(
                "Generation snapshot sync count=%d", snapshot.sync_count,
            )

    # 训练结束
    trainer.save(save_dir / "final.pt")
    logger.info(
        "Stage 4 complete. Total: %d games, %d transitions ingested, "
        "%d train steps, %.0fs",
        total_games, total_samples, total_train_steps, time.time() - t_start,
    )
    logger.info(
        "Ingest stats: kyokus=%d empty_kyokus=%d terminal_adjusts=%d "
        "missing_decision_seats=%d",
        buffer.n_ingested_kyokus, buffer.n_empty_kyokus,
        buffer.n_terminal_adjusts, buffer.n_missing_decision,
    )


if __name__ == "__main__":
    main()
