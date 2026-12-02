"""RinshanTorchAgent — Rust token protocol 下的纯前向 Python 引擎。

与 `LibriichiBoostedAgent` 不同，这里 Python **不再重放任何游戏状态、不再构造
候选、不再做 token 编码**：

  Rust `RinshanBatchAgent`
    ├─ 维护权威 PlayerState / progression / meld token
    ├─ 生成主序列 tokens(200) + candidate mask(32) + belief tokens(145) + 候选 token 列表
    ├─ 打包成紧凑二进制（int32/u8，little-endian）
    └─ 调用本类的 `react_batch_tokens(payload, header)` → 只做模型前向
  返回 batch 内每个决策的候选下标；Rust 再把 token 还原成 mjai 事件并落盘/校验。

这是「像 Mortal 一样全面使用 Rust」的推理路径：Python 仅剩神经网络前向，
状态、候选、规则全部由 Rust 单一事实来源负责。
"""
from __future__ import annotations

import json
from typing import Optional

import numpy as np
import torch

# 与 Rust `state/rinshan_tokens.rs` 的常量必须一致
TOKEN_SEQ_LEN = 200      # 20 meta + 5 dora + 14 hand + 16 meld + 113 progression + 32 cand
BELIEF_LEN    = 145      # MAX_PROGRESSION_LEN + 20 + 12
MAX_CANDIDATES_LEN = 32

_PAYLOAD_FIXED = (
    TOKEN_SEQ_LEN * 4          # tokens i32
    + MAX_CANDIDATES_LEN       # candidate mask u8
    + TOKEN_SEQ_LEN            # pad mask u8
    + BELIEF_LEN * 4           # belief tokens i32
    + BELIEF_LEN               # belief pad mask u8
)


class RinshanTorchAgent:
    """只做 token→模型前向的轻量 agent（无状态）。"""

    engine_type: str = "rinshan"

    def __init__(
        self,
        model,
        name: str = "rinshan_torch",
        device: str = "cuda",
        temperature: float = 0.8,
        top_p: float = 0.9,
        greedy: bool = False,
        infer_dtype: str = "auto",
    ):
        self.model = model
        self.name = name
        self.device = torch.device(device)
        self.temperature = temperature
        self.top_p = top_p
        self.greedy = greedy
        self.infer_dtype = infer_dtype
        self.model.eval()

    # ── 推理 ──────────────────────────────────────────────────────
    def _make_autocast_ctx(self):
        if self.device.type != "cuda":
            return torch.autocast(device_type="cpu", enabled=False)
        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16}
        if self.infer_dtype == "fp32":
            return torch.autocast(device_type="cuda", enabled=False)
        if self.infer_dtype in dtype_map:
            return torch.autocast(device_type="cuda", dtype=dtype_map[self.infer_dtype])
        if torch.cuda.is_bf16_supported():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return torch.autocast(device_type="cuda", dtype=torch.float16)

    def react_batch_tokens(self, payload: bytes, header: str) -> str:
        """Rust 调用入口：返回每个决策选中的候选下标（JSON 数组）。"""
        metas = json.loads(header)
        payload = bytes(payload)
        expected = sum(_PAYLOAD_FIXED + int(m["n_cands"]) * 4 for m in metas)
        if len(payload) != expected:
            raise ValueError(
                f"token payload size mismatch: got {len(payload)}, expected {expected} "
                f"for {len(metas)} decisions"
            )

        tokens_list = []
        cand_mask_list = []
        pad_mask_list = []
        belief_list = []
        belief_pad_list = []
        cand_lens = []
        off = 0
        for meta in metas:
            n_cands = int(meta["n_cands"])
            if not 1 <= n_cands <= MAX_CANDIDATES_LEN:
                raise ValueError(f"invalid n_cands={n_cands} for seat {meta.get('seat')}")

            tok = np.frombuffer(payload, dtype="<i4", count=TOKEN_SEQ_LEN, offset=off)
            off += TOKEN_SEQ_LEN * 4
            cm = np.frombuffer(payload, dtype=np.uint8, count=MAX_CANDIDATES_LEN, offset=off)
            off += MAX_CANDIDATES_LEN
            pm = np.frombuffer(payload, dtype=np.uint8, count=TOKEN_SEQ_LEN, offset=off)
            off += TOKEN_SEQ_LEN
            bt = np.frombuffer(payload, dtype="<i4", count=BELIEF_LEN, offset=off)
            off += BELIEF_LEN * 4
            bpm = np.frombuffer(payload, dtype=np.uint8, count=BELIEF_LEN, offset=off)
            off += BELIEF_LEN
            cd = np.frombuffer(payload, dtype="<i4", count=n_cands, offset=off)
            off += n_cands * 4

            tokens_list.append(torch.from_numpy(tok.astype(np.int64)))
            cand_mask_list.append(torch.from_numpy(cm.astype(bool)))
            pad_mask_list.append(torch.from_numpy(pm.astype(bool)))
            belief_list.append(torch.from_numpy(bt.astype(np.int64)))
            belief_pad_list.append(torch.from_numpy(bpm.astype(bool)))
            cand_lens.append(n_cands)

        tokens = torch.stack(tokens_list).to(self.device)
        cand_mask = torch.stack(cand_mask_list).to(self.device)
        pad_mask = torch.stack(pad_mask_list).to(self.device)
        belief = torch.stack(belief_list).to(self.device)
        belief_pad = torch.stack(belief_pad_list).to(self.device)

        with torch.inference_mode(), self._make_autocast_ctx():
            actions, _q = self.model.react(
                tokens,
                cand_mask,
                pad_mask,
                belief,
                belief_pad,
                temperature=self.temperature,
                top_p=self.top_p,
                greedy=self.greedy,
            )

        out = [int(a) for a in actions.tolist()]
        for idx, n in zip(out, cand_lens):
            if idx < 0 or idx >= n:
                raise ValueError(f"model returned out-of-range candidate index {idx} (n={n})")
        return json.dumps(out)


def load_token_agent(
    model_path: str,
    preset: str = "base",
    device: str = "cuda",
    **kwargs,
) -> RinshanTorchAgent:
    """从 checkpoint 构造 token 协议 agent（本地调试/自对弈入口）。"""
    from scripts.run_self_play import load_model

    model = load_model(model_path, preset, device)
    return RinshanTorchAgent(model, device=device, **kwargs)
