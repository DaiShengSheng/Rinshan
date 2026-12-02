"""向听数语义回归测试（Rust 绑定参数是 len_div3，不是 meld_count）。"""
from __future__ import annotations

import pytest

from rinshan.algo.shanten import calc_shanten
from rinshan.tile import Tile


NAMES = [
    "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
    "1p", "2p", "3p", "4p", "5p", "6p", "7p", "8p", "9p",
    "1s", "2s", "3s", "4s", "5s", "6s", "7s", "8s", "9s",
    "1z", "2z", "3z", "4z", "5z", "6z", "7z",
]


def counts_of(tiles: list[str]) -> list[int]:
    c = [0] * 34
    for t in tiles:
        c[Tile.from_mjai(t).tile_id] += 1
    return c


def test_closed_tenpai_is_zero():
    # 3 面子 + 2 对子（13 张）：听牌，应为 0（旧代码会错误返回 -1）
    c = counts_of([
        "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
        "1p", "1p", "2s", "2s",
    ])
    assert calc_shanten(c, 0) == 0


def test_closed_complete_is_minus_one():
    c = counts_of([
        "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m",
        "1p", "2p", "3p", "1s", "1s",
    ])
    assert calc_shanten(c, 0) == -1


def test_closed_13_not_tenpai():
    c = counts_of([
        "1m", "4m", "7m", "1p", "4p", "7p", "1s", "4s", "7s",
        "1z", "2z", "3z", "5z",
    ])
    assert calc_shanten(c, 0) >= 2


def test_one_meld_complete():
    # 1 副露 + 手牌 11 张：3 面子 + 对子 = 和牌
    c = counts_of([
        "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p", "1p",
    ])
    assert calc_shanten(c, 1) == -1


def test_one_meld_tenpai():
    # 1 副露 + 手牌 10 张：3 面子 + 单张 → 听牌
    c = counts_of([
        "1m", "2m", "3m", "4m", "5m", "6m", "7m", "8m", "9m", "1p",
    ])
    assert calc_shanten(c, 1) == 0


def test_two_melds_tenpai():
    # 2 副露 + 手牌 7 张：2 面子 + 单张 → 听牌
    c = counts_of(["1m", "2m", "3m", "4m", "5m", "6m", "7p"])
    assert calc_shanten(c, 2) == 0


def test_meld_count_semantics_monotonic():
    # 2 副露 + 手牌 8 张（等效 14 张）：4 面子 + 两面搭子 → 打一张即听牌，shanten 0
    c = counts_of(["1m", "2m", "3m", "4m", "5m", "6m", "7p", "8p"])
    assert calc_shanten(c, 2) == 0
    # 同样的 8 张如果没有副露，需要 3 个面子 + 将，至少 2 向听以上
    assert calc_shanten(c, 0) >= 3
    # 副露越多，所需面子越少，向听数应单调不增
    assert calc_shanten(c, 0) >= calc_shanten(c, 1) >= calc_shanten(c, 2)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
