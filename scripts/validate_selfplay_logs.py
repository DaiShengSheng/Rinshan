"""校验自对弈导出的 mjai 日志（Rust arena log_dir / run_self_play --log_dir）。

做法：对每一局日志，按 4 个座位分别用 libriichi 的权威 `PlayerState` 重放全部
事件；任何「AI 打出手牌里没有的牌 / 鸣牌拿到不存在的牌 / 非法立直 / 非法动作」
都会让 Rust 状态机报错。这是对旧 BUG（Python 决策与 Rust 状态不同步）的直接回归
测试，也可用于 Stage4 自对弈产物的冒烟校验。

用法：
  python scripts/validate_selfplay_logs.py <log_dir>
  python scripts/validate_selfplay_logs.py file1.json.gz file2.json
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import libriichi  # noqa: E402

# 项目内部 mjai 牌名 → libriichi 牌名
_TILE_MAP = {
    "1z": "E", "2z": "S", "3z": "W", "4z": "N",
    "5z": "P", "6z": "F", "7z": "C",
    "0m": "5mr", "0p": "5pr", "0s": "5sr",
}


def _tile(v):
    if not isinstance(v, str):
        return v
    return _TILE_MAP.get(v, v)


def _convert_event(ev: dict) -> dict:
    """转换为 libriichi mjai 格式（只翻译牌名字段）。"""
    out = dict(ev)
    t = out.get("type")
    if t == "ryuukyoku":
        out["type"] = "ryukyoku"
    for key in ("pai", "dora_marker"):
        if key in out:
            out[key] = _tile(out[key])
    if isinstance(out.get("consumed"), list):
        out["consumed"] = [_tile(x) for x in out["consumed"]]
    if isinstance(out.get("tehais"), list):
        out["tehais"] = [[_tile(x) for x in hand] for hand in out["tehais"]]
    if t == "kakan":
        # 内部日志的 kakan consumed 只有 2 张，libriichi 需要 3 张（补齐即可，
        # update 只用 pai，consumed 不参与状态）
        cons = list(out.get("consumed") or [])
        while len(cons) < 3:
            cons.append(out.get("pai"))
        out["consumed"] = cons
    if t in ("hora", "ryukyoku"):
        for key in ("scores", "tenpai_hands", "is_tsumo", "final_scores", "final_pts"):
            out.pop(key, None)
    return out


def iter_games(path: Path):
    """逐局产出事件列表（支持 .json / .jsonl / .json.gz / .mjai）。"""
    name = path.name.lower()
    if name.endswith(".json.gz"):
        with gzip.open(path, "rt", encoding="utf-8") as f:
            txt = f.read().strip()
        try:
            data = json.loads(txt)
        except json.JSONDecodeError:
            # Rust arena 导出的 .json.gz 实际是「一行一个 mjai 事件」的一局
            data = [json.loads(line) for line in txt.splitlines() if line.strip()]
        if isinstance(data, list):
            yield data
        elif isinstance(data, dict) and "events" in data:
            yield data["events"]
        elif isinstance(data, dict) and "log" in data:
            yield data["log"]
        return
    if name.endswith(".jsonl.gz") or name.endswith(".jsonl"):
        opener = gzip.open if name.endswith(".gz") else open
        with opener(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                if isinstance(obj, list):
                    yield obj
                elif "events" in obj:
                    yield obj["events"]
                elif "log" in obj:
                    yield obj["log"]
        return
    # .json / .mjai：整个文件是一局事件列表
    with open(path, encoding="utf-8") as f:
        txt = f.read().strip()
    if not txt:
        return
    try:
        data = json.loads(txt)
    except json.JSONDecodeError:
        # 一行一个事件的纯 mjai
        data = [json.loads(line) for line in txt.splitlines() if line.strip()]
    if isinstance(data, list):
        yield data
    elif "events" in data:
        yield data["events"]
    elif "log" in data:
        yield data["log"]


def validate_game(events: list[dict]) -> list[str]:
    """按 4 个座位重放；返回错误列表（空 = 通过）。"""
    errors: list[str] = []
    conv = []
    for ev in events:
        try:
            conv.append(_convert_event(ev))
        except Exception as e:  # pragma: no cover - 防御
            errors.append(f"event 转换失败: {ev}: {e}")
            return errors

    for seat in range(4):
        st = libriichi.state.PlayerState(seat)
        for idx, ev in enumerate(conv):
            try:
                st.update(json.dumps(ev))
            except Exception as e:
                errors.append(
                    f"seat{seat} event#{idx} {ev.get('type')} 非法: {e} "
                    f"(raw={events[idx]})"
                )
                break
    return errors


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="+", help="日志文件或目录")
    p.add_argument("--max_errors", type=int, default=20, help="最多打印多少条错误")
    args = p.parse_args()

    files: list[Path] = []
    for raw in args.paths:
        path = Path(raw)
        if path.is_dir():
            files.extend(sorted(path.rglob("*.*")))
        else:
            files.append(path)
    files = [f for f in files if f.is_file()]

    n_games = n_err = 0
    shown = 0
    failed_files = set()
    for f in files:
        try:
            for events in iter_games(f):
                n_games += 1
                errs = validate_game(events)
                if errs:
                    n_err += 1
                    failed_files.add(str(f))
                    for e in errs:
                        if shown < args.max_errors:
                            print(f"[FAIL] {f}: {e}")
                            shown += 1
        except Exception as e:
            n_err += 1
            failed_files.add(str(f))
            if shown < args.max_errors:
                print(f"[FAIL] {f}: 读取/解析失败: {e}")
                shown += 1

    print(f"\n检查 {len(files)} 个文件 / {n_games} 局：通过 {n_games - n_err}，失败 {n_err}")
    if failed_files:
        print("失败文件:")
        for f in sorted(failed_files):
            print("  ", f)
    return 0 if n_err == 0 else 1


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:  # pragma: no cover
        raise SystemExit(0)
