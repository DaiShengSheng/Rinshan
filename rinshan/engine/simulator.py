"""
MjaiSimulator — 消费 mjai 格式 JSON 事件流，生成 Annotation 序列

流程：
  事件流（list of dict）
    → 逐局维护 GameState
    → 每个决策点生成 Annotation（未填 GRP 奖励）
    → 局结束后回填 delta score / rank 等结果标注

兼容天凤 mjai 格式（.json.gz，每行一个事件或完整局列表）。
"""
from __future__ import annotations

import os
import random
from copy import deepcopy
from typing import Iterator

from rinshan.tile import Tile, hand_to_counts
from rinshan.algo.shanten import calc_shanten, calc_waits
from rinshan.constants import (
    PROG_DISCARD_BASE, PROG_DISCARD_TSUMOGIRI_BASE,
    PROG_DRAW_BASE, PROG_RIICHI_BASE,
    PROG_CHI_BASE, PROG_PON_BASE, PROG_DAIMINKAN_BASE,
    PROG_ANKAN_BASE, PROG_KAKAN_BASE, PROG_NEWDORA_BASE,
    RIICHI_TOKEN,
    DISCARD_OFFSET, CHI_OFFSET, PON_OFFSET, DAIMINKAN_OFFSET,
    ANKAN_OFFSET, KAKAN_OFFSET,
    TSUMO_AGARI_TOKEN, RON_AGARI_TOKEN, RYUKYOKU_TOKEN, PASS_TOKEN,
)
from .state   import GameState, PlayerView, ActionCandidate
from .action  import (
    Action, ActionType,
    encode_action, chi_type_to_idx,
)
from rinshan.data.annotation import Annotation, AuxTargets


def _waits_of_hand(counts: list[int], meld_count: int) -> tuple[int, ...]:
    """13 张手牌的待张列表（Rust 批量接口；内部带 LRU 缓存）。"""
    return tuple(calc_waits(counts, meld_count))



class MjaiSimulator:
    """
    逐局解析 mjai 事件流，输出 Annotation 列表

    Usage:
        sim = MjaiSimulator()
        for ann in sim.parse_game(events, game_id="xxx"):
            process(ann)
    """

    def parse_game(
        self,
        events: list[dict],
        game_id: str = "unknown",
    ) -> list[Annotation]:
        """
        解析一局完整游戏的事件列表，返回所有决策点的 Annotation

        events: mjai 格式事件列表，形如：
          [{"type":"start_game", ...},
           {"type":"start_kyoku", ...},
           {"type":"tsumo", ...},
           {"type":"dahai", ...},
           ...]
        """
        annotations: list[Annotation] = []
        state = GameState()
        kyoku_annotations: list[Annotation] = []   # 本局的标注，局结束后回填

        for i, event in enumerate(events):
            etype = event.get("type", "")

            if etype == "start_game":
                state = GameState()

            elif etype == "start_kyoku":
                state, kyoku_annotations = self._handle_start_kyoku(
                    event, state, kyoku_annotations, annotations
                )

            elif etype == "tsumo":
                self._handle_tsumo(event, state)

            elif etype == "dahai":
                new_anns = self._handle_dahai(event, state, game_id)
                kyoku_annotations.extend(new_anns)

                # Look ahead: generate naki/ron/pass Annotations for all eligible players
                reaction_anns = self._handle_post_discard_reactions(
                    event, events[i + 1:], state, game_id
                )
                kyoku_annotations.extend(reaction_anns)

            elif etype in ("chi", "pon", "daiminkan"):
                # Annotations were already generated in _handle_post_discard_reactions.
                # Only update game state here.
                self._update_state_naki(event, state)

            elif etype in ("ankan", "kakan"):
                new_anns = self._handle_kan(event, state, game_id)
                kyoku_annotations.extend(new_anns)
                if etype == "kakan":
                    # 加杠 → 其他三家有「抢杠」荣和机会（Python 侧旧实现完全漏掉了这类决策点）
                    kakan_anns = self._handle_post_kakan_reactions(
                        event, events[i + 1:], state, game_id
                    )
                    kyoku_annotations.extend(kakan_anns)

            elif etype == "reach":
                new_anns = self._handle_riichi(event, state, game_id)
                kyoku_annotations.extend(new_anns)

            elif etype == "reach_accepted":
                seat = event.get("actor", 0)
                state.riichi_accepted[seat] = True
                state.in_riichi[seat] = True
                state.kyotaku += 1
                # 立直棒：与 libriichi PlayerState.reach_accepted 一致，从分数中扣 1000
                state.scores[seat] -= 1000

            elif etype == "dora":
                tile = Tile.from_mjai(event["dora_marker"])
                state.dora_indicators.append(tile)
                state.progression.append(PROG_NEWDORA_BASE + tile.tile_id)

            elif etype == "hora":
                # Generate TSUMO annotation if self-draw; RON already generated post-discard.
                new_anns = self._handle_hora(event, state, game_id)
                kyoku_annotations.extend(new_anns)
                self._handle_end_kyoku(event, state, kyoku_annotations, annotations)
                kyoku_annotations = []

            elif etype in ("ryukyoku", "ryuukyoku"):
                # Generate kyushu annotation if applicable.
                new_anns = self._handle_ryukyoku(event, state, game_id)
                kyoku_annotations.extend(new_anns)
                self._handle_end_kyoku(event, state, kyoku_annotations, annotations)
                kyoku_annotations = []

            elif etype == "end_kyoku":
                # 整场对局结算：更新最终分数，回填 final_delta_score / final_rank
                self._handle_end_game(event, state, annotations)

            elif etype == "end_game":
                break

        return annotations

    # ─────────────────────────────────────────
    # 事件处理器
    # ─────────────────────────────────────────

    def _handle_start_kyoku(
        self,
        event: dict,
        state: GameState,
        kyoku_anns: list[Annotation],
        all_anns: list[Annotation],
    ):
        """新局开始：重置局面，注意保留分数"""
        # 上局未正常结束就收到新局（数据异常）：丢弃未回填的标注，不写入 all_anns
        # 注：正常情况下 kyoku_anns 应已在 _handle_end_kyoku 里被清空
        if kyoku_anns:
            import logging
            logging.getLogger(__name__).warning(
                f"start_kyoku with {len(kyoku_anns)} un-finalized annotations, discarding"
            )

        # 解析新局信息
        bakaze_map = {"E": 0, "S": 1, "W": 2, "N": 3}
        bakaze = bakaze_map.get(event.get("bakaze", "E"), 0)
        kyoku  = event.get("kyoku", 1)
        honba  = event.get("honba", 0)
        kyotaku= event.get("kyotaku", 0)
        scores = event.get("scores", [25000]*4)
        dealer = event.get("oya", 0)

        # 手牌分发
        haipai = event.get("tehais", [[], [], [], []])
        hands  = []
        for h in haipai:
            hand = []
            for t in h:
                if t == "?":
                    continue   # 推理场景对手手牌不可见；复盘牌谱不会出现 '?'
                hand.append(Tile.from_mjai(t))
            hands.append(hand)

        dora_indicators = [Tile.from_mjai(event["dora_marker"])] if "dora_marker" in event else []

        new_state = GameState(
            round_wind      = bakaze,
            round_num       = kyoku,
            honba           = honba,
            kyotaku         = kyotaku,
            dealer          = dealer,
            scores          = list(scores),
            tiles_left      = 70,
            dora_indicators = dora_indicators,
            hands           = [list(h) for h in hands],
            discards        = [[] for _ in range(4)],
            melds           = [[] for _ in range(4)],
            riichi_declared = [False]*4,
            riichi_accepted = [False]*4,
            in_riichi       = [False]*4,
            current_player  = dealer,
            progression     = [],
        )
        new_state.self_first_turn = [True, True, True, True]
        new_state.at_rinshan = [False, False, False, False]
        return new_state, []

    def _handle_tsumo(self, event: dict, state: GameState):
        seat = event.get("actor", state.current_player)
        tile_str = event.get("pai", "?")
        if tile_str == "?":
            state.tiles_left -= 1
            state.progression.append(PROG_DRAW_BASE + seat)
            # 同巡临时振听：摸牌时清除（非立直者）
            if not state.in_riichi[seat]:
                state.furiten_junme[seat] = False
            return
        tile = Tile.from_mjai(tile_str)
        state.hands[seat].append(tile)
        state.tiles_left -= 1
        state.last_draw = tile
        state.current_player = seat
        state.progression.append(PROG_DRAW_BASE + seat)
        # 同巡临时振听：摸牌时清除（非立直者）
        if not state.in_riichi[seat]:
            state.furiten_junme[seat] = False

    def _handle_dahai(
        self, event: dict, state: GameState, game_id: str
    ) -> list[Annotation]:
        """打牌事件 → 生成打牌决策点标注

        候选集与推理侧保持一致（见 `_build_turn_candidate_tokens`）：

        - 通常回合：全手牌打牌 + 立直（若可）+ 自摸（若可）+ 暗杠/加杠（若可）+ 九种九牌
        - 立直宣言后的那一打（frame B）：只能打「打出后仍听牌」的牌（keep_shanten_discards），
          与 Rust 侧 `discard_candidates_aka()` 在 riichi_declared 状态下的合法集一致。
        """
        seat      = event.get("actor", 0)
        tile_str  = event.get("pai", "1z")
        tile      = Tile.from_mjai(tile_str)
        tsumogiri = event.get("tsumogiri", False)

        # ── 在移除手牌之前 生成标注 ──────────────────
        # 此时手牌 = 摸牌后的完整手牌（包含待打出的 tile）
        anns = []
        cands = self._build_turn_candidate_tokens(state, seat)
        chosen_token = self._discard_token(tile)

        if not cands:
            # 理论上不会发生；保守跳过，避免生成非法标签
            import logging
            logging.getLogger(__name__).warning(
                "dahai: empty candidate list seat=%d game=%s", seat, game_id
            )
        else:
            if chosen_token not in cands:
                # 数据异常（例如立直牌未保听）：保留全部候选并把标签退回 0，记录告警
                import logging
                logging.getLogger(__name__).warning(
                    "dahai: chosen %s not in candidates seat=%d game=%s; fallback index 0",
                    tile, seat, game_id,
                )
                chosen = 0
            else:
                chosen = cands.index(chosen_token)
            view = state.player_view(seat)
            anns.append(self._make_annotation(game_id, seat, view, state, cands, chosen))

        # ── 更新状态 ──────────────────────────────────
        state.self_first_turn[seat] = False
        state.forbidden_tiles[seat] = set()
        state.at_rinshan[seat] = False
        _remove_tile(state.hands[seat], tile)
        state.discards[seat].append(tile)
        state.last_discard = tile
        state.last_draw    = None

        # ── 振听更新 1：自家打出的牌是否在「当前」待张里 ────────────────
        # 规则：只要你当前听的任一张牌出现在你的河牌里（包括刚打出的），就振听
        # 前提：必须处于听牌状态（13张 shanten==0），否则没有待张，不触发振听
        # 立直中不在此更新（立直后待张固定，改由 _update_furiten_on_others_discard 处理）
        if not state.in_riichi[seat] and not state.furiten[seat]:
            counts_after = hand_to_counts(state.hands[seat])
            mc = len(state.melds[seat])
            # 只有当前处于听牌状态才检查
            if calc_shanten(counts_after, mc) == 0:
                current_waits = set()
                for w in range(34):
                    counts_after[w] += 1
                    if calc_shanten(counts_after, mc) == -1:
                        current_waits.add(w)
                    counts_after[w] -= 1
                # 待张出现在自家河牌里 → 永久振听
                discarded_ids = {t.tile_id for t in state.discards[seat]}
                if current_waits & discarded_ids:
                    state.furiten[seat] = True

        tile_idx = tile.tile_id if not tile.is_aka else {4: 34, 13: 35, 22: 36}[tile.tile_id]
        discard_base = PROG_DISCARD_TSUMOGIRI_BASE if tsumogiri else PROG_DISCARD_BASE
        prog_tok = discard_base + seat * 37 + tile_idx
        state.progression.append(prog_tok)

        return anns

    def _handle_post_discard_reactions(
        self, discard_event: dict, next_events: list[dict], state: GameState, game_id: str
    ) -> list[Annotation]:
        """
        After a discard, look ahead to see who reacted (naki or ron).
        Generate Annotation for everyone eligible.
        If they reacted, their chosen action is what they did.
        If they didn't (or weren't the ones who won in case of multiple eligible), they PASSED.
        """
        target = discard_event.get("actor", 0)
        pai = Tile.from_mjai(discard_event["pai"])
        
        # What did players do?
        # A player could:
        # - Hora (ron)
        # - Chi, Pon, Daiminkan
        # - Nothing (Pass)
        
        # Look ahead until we hit an event that resolves the reaction window
        # (which is when the next turn begins: tsumo, or the state advances via naki/hora)
        reactions = {}
        consumed_map = {}
        for ev in next_events:
            etype = ev.get("type", "")
            if etype == "hora":
                actor = ev.get("actor", 0)
                # target for hora should match discarder
                ev_target = ev.get("target", actor)
                if ev_target == target and actor != target:
                    reactions[actor] = ActionType.RON
            elif etype in ("chi", "pon", "daiminkan"):
                actor = ev.get("actor", 0)
                reactions[actor] = {"chi": ActionType.CHI, "pon": ActionType.PON, "daiminkan": ActionType.DAIMINKAN}[etype]
                consumed_map[actor] = [Tile.from_mjai(t) for t in ev.get("consumed", [])]
                break # Naki ends the reaction window (only one naki allowed)
            else:
                # Any other event (e.g. tsumo, ryukyoku, start_kyoku) means no more reactions to this discard
                break

        anns: list[Annotation] = []
        for seat in range(4):
            if seat == target:
                continue
            
            cands = self._compute_naki_candidates(state, seat, target, pai)
            if not cands:
                continue
            
            # They were eligible, what did they do?
            rtype = reactions.get(seat, ActionType.PASS)
            
            if rtype == ActionType.RON:
                actual_action = Action(ActionType.RON, actor=seat)
            elif rtype in (ActionType.CHI, ActionType.PON, ActionType.DAIMINKAN):
                actual_action = Action(
                    type=rtype,
                    tile=pai,
                    consumed=consumed_map[seat],
                    actor=seat,
                    target=target,
                )
            else:
                actual_action = Action(ActionType.PASS, actor=seat)

            chosen = self._find_action_idx(cands, actual_action)
            view = state.player_view(seat)
            ann  = self._make_annotation(game_id, seat, view, state, cands, chosen)
            anns.append(ann)

        # ── 振听更新 2&3：对手打出了某玩家的待张但该玩家没有荣 ─────────────
        # 遍历所有非打牌者，检查 pai 是否是他们的待张
        self._update_furiten_on_others_discard(state, target, pai, reactions)

        return anns

    def _update_furiten_on_others_discard(
        self, state: GameState, discarder: int, pai: "Tile", reactions: dict
    ) -> None:
        """
        对手（discarder）打出 pai 后，检查其他三家的振听状态：
        - 如果 pai 是某家的待张且该家没有荣（也就是没有 RON 反应）：
            - 非立直者 → 同巡临时振听（下次摸牌清除）
            - 立直者   → 立直永久振听（之后都不能荣）
        """
        for seat in range(4):
            if seat == discarder:
                continue
            # 已经永久振听的直接跳过
            if state.furiten[seat] or state.furiten_riichi[seat]:
                continue
            hand = state.hands[seat]
            if not hand:
                continue
            counts = hand_to_counts(hand)
            mc = len(state.melds[seat])
            n_tiles = sum(counts)
            # 只有处于「等待荣和」状态的玩家才可能有振听
            # 即：手牌 13 张（或副露后的等效张数）且 shanten==0
            expected_tiles = 13 - 3 * mc
            if n_tiles != expected_tiles:
                continue
            if calc_shanten(counts, mc) != 0:
                continue
            # 检查 pai 是否是该家的待张
            counts[pai.tile_id] += 1
            is_wait = (calc_shanten(counts, mc) == -1)
            counts[pai.tile_id] -= 1
            if not is_wait:
                continue
            # pai 是该家待张，但该家没有荣
            if reactions.get(seat) == ActionType.RON:
                continue
            if state.in_riichi[seat]:
                # 立直中：永久振听
                state.furiten_riichi[seat] = True
            else:
                # 非立直：同巡临时振听
                state.furiten_junme[seat] = True

    def _update_state_naki(self, event: dict, state: GameState):
        # 鸣牌后不再是「第一巡」，九种九牌不再可用
        actor = event.get("actor", 0)
        state.self_first_turn[actor] = False
        etype = event.get("type")
        if etype == "daiminkan":
            # 大明杠后也是岭上摸牌（岭上开花役）
            state.at_rinshan[actor] = True
        if etype in ("chi", "pon"):
            pai = Tile.from_mjai(event["pai"]).deaka().tile_id
            counts = hand_to_counts(state.hands[actor])
            forbidden: set[int] = set()
            if etype == "pon":
                if counts[pai] > 0:
                    forbidden.add(pai)
            else:
                consumed = sorted(
                    (Tile.from_mjai(t).deaka().tile_id for t in event.get("consumed", []))
                )
                if len(consumed) == 2:
                    mn, mx = consumed[0], consumed[1]
                    if counts[pai] > 0:
                        forbidden.add(pai)
                    if pai < mn:
                        # 吃 4s + 56s：禁止打 7s
                        if mx % 9 < 8 and counts[mx + 1] > 0:
                            forbidden.add(mx + 1)
                    elif pai > mx and mn % 9 != 0:
                        # 吃 7s + 56s：禁止打 4s
                        if counts[mn - 1] > 0:
                            forbidden.add(mn - 1)
            state.forbidden_tiles[actor] = forbidden
        """Update state for naki (chi/pon/daiminkan) - annotations are handled post-discard"""
        etype    = event["type"]
        actor    = event.get("actor", 0)
        target   = event.get("target", (actor - 1) % 4)
        pai      = Tile.from_mjai(event["pai"])
        consumed = [Tile.from_mjai(t) for t in event.get("consumed", [])]
        
        if etype == "chi":
            t1, t2 = sorted(consumed, key=lambda t: t.tile_id)
            suit = t1.tile_id // 9
            low  = min(t1.tile_id, t2.tile_id) % 9 + 1
            t_num = pai.number
            if   t_num == low + 2: form = 0
            elif t_num == low + 1: form = 1
            else:                  form = 2
            from rinshan.engine.action import chi_type_to_idx
            prog_tok = PROG_CHI_BASE + chi_type_to_idx(suit, low, form)
        elif etype == "pon":
            prog_tok = PROG_PON_BASE + actor * 34 + pai.tile_id
        else: # daiminkan
            prog_tok = PROG_DAIMINKAN_BASE + actor * 34 + pai.tile_id

        for t in consumed:
            _remove_tile(state.hands[actor], t)
        state.melds[actor].append((etype, [pai] + consumed))
        state.progression.append(prog_tok)
        state.current_player = actor
        state.last_draw = None

    def _handle_hora(self, event: dict, state: GameState, game_id: str) -> list[Annotation]:
        """Tsumo hora generates an annotation. Ron hora is already generated in post_discard_reactions."""
        actor = event.get("actor", 0)
        target = event.get("target", actor)
        anns = []
        if actor == target:
            # Tsumo：候选集 = 通常回合候选（含 TSUMO），标签 = TSUMO
            cands = self._build_turn_candidate_tokens(state, actor)
            if TSUMO_AGARI_TOKEN not in cands:
                import logging
                logging.getLogger(__name__).warning(
                    "hora(tsumo): TSUMO not in candidates seat=%d game=%s cands=%s",
                    actor, game_id, cands,
                )
            elif cands:
                chosen = cands.index(TSUMO_AGARI_TOKEN)
                view = state.player_view(actor)
                ann = self._make_annotation(game_id, actor, view, state, cands, chosen)
                anns.append(ann)
        return anns

    def _handle_ryukyoku(self, event: dict, state: GameState, game_id: str) -> list[Annotation]:
        """流局事件：如果其中一方是「九种九牌」宣言，则生成对应决策点标注。

        天凤 raw mjai 的 ryuukyoku 事件通常**没有 reason 字段**；九种九牌的可靠
        特征是 `tenpai_hands` 里某一家给出的是 **14 张**（宣言者完整的摸牌后手牌），
        普通的流局听牌手牌是 13 张。
        """
        anns = []
        kyushu_actor = None
        tenpai_hands = event.get("tenpai_hands") or {}
        for k, hand in tenpai_hands.items():
            if isinstance(hand, list) and len(hand) == 14:
                try:
                    kyushu_actor = int(k)
                except (TypeError, ValueError):
                    kyushu_actor = None
                break
        if event.get("reason") in ("kyushukyuhai", "九種九牌"):
            kyushu_actor = event.get("actor", state.current_player)
        if kyushu_actor is not None:
            actor = kyushu_actor
            cands = self._build_turn_candidate_tokens(state, actor)
            if RYUKYOKU_TOKEN not in cands:
                import logging
                logging.getLogger(__name__).warning(
                    "ryukyoku(kyushu): RYUKYOKU not in candidates seat=%d game=%s",
                    actor, game_id,
                )
            elif cands:
                chosen = cands.index(RYUKYOKU_TOKEN)
                view = state.player_view(actor)
                ann = self._make_annotation(game_id, actor, view, state, cands, chosen)
                anns.append(ann)
        return anns

    def _handle_kan(self, event: dict, state: GameState, game_id: str) -> list[Annotation]:
        """暗杠/加杠事件，在更新状态前生成决策点

        候选集 = 通常回合候选（含暗杠/加杠 token），标签 = 该杠。
        与推理侧一致：杠不是独立决策点，而是与打牌/立直/自摸并列的候选。
        """
        etype    = event["type"]
        actor    = event.get("actor", 0)
        consumed = [Tile.from_mjai(t) for t in event.get("consumed", [])]

        anns: list[Annotation] = []
        cands = self._build_turn_candidate_tokens(state, actor)

        if etype == "ankan":
            tile  = consumed[0] if consumed else None
            token = ANKAN_OFFSET + (tile.tile_id if tile else 0)
        else:  # kakan
            tile  = Tile.from_mjai(event["pai"])
            token = KAKAN_OFFSET + tile.tile_id

        if not cands:
            import logging
            logging.getLogger(__name__).warning(
                "kan: empty candidate list seat=%d game=%s", actor, game_id
            )
        elif token not in cands:
            import logging
            logging.getLogger(__name__).warning(
                "kan: token %d not in candidates seat=%d game=%s", token, actor, game_id
            )
        else:
            chosen = cands.index(token)
            view   = state.player_view(actor)
            anns.append(self._make_annotation(game_id, actor, view, state, cands, chosen))

        # ── 更新状态 ──────────────────────────────────
        state.self_first_turn[actor] = False
        state.at_rinshan[actor] = True   # 杠后自摸为岭上开花
        if etype == "ankan":
            for t in consumed:
                _remove_tile(state.hands[actor], t)
            state.melds[actor].append(("ankan", consumed))
            state.progression.append(PROG_ANKAN_BASE + actor * 34 + consumed[0].tile_id)
        else:  # kakan
            _remove_tile(state.hands[actor], tile)
            # 把 melds 里对应的 pon 升级为 kakan
            for i, (mtype, tiles) in enumerate(state.melds[actor]):
                if mtype == "pon" and tiles[0].tile_id == tile.tile_id:
                    state.melds[actor][i] = ("kakan", tiles + [tile])
                    break
            state.progression.append(PROG_KAKAN_BASE + actor * 34 + tile.tile_id)

        return anns

    def _handle_post_kakan_reactions(
        self,
        kakan_event: dict,
        next_events: list[dict],
        state: GameState,
        game_id: str,
    ) -> list[Annotation]:
        """加杠后生成其他三家的抢杠 / pass 决策点。

        与 Rust `PlayerState` 的 chankan 判定一致：未振听且「手牌 + 加杠牌」和牌，
        候选 = [RON, PASS]；否则不生成决策点。
        """
        kan_actor = kakan_event.get("actor", 0)
        pai = Tile.from_mjai(kakan_event["pai"])
        ron_seat = None
        for ev in next_events:
            etype = ev.get("type", "")
            if etype == "hora":
                actor = ev.get("actor", 0)
                target = ev.get("target", actor)
                if target == kan_actor and actor != kan_actor:
                    ron_seat = actor
            break  # chankan 窗口只到下一个事件

        anns: list[Annotation] = []
        for seat in range(4):
            if seat == kan_actor:
                continue
            if state.is_furiten(seat):
                continue
            counts = hand_to_counts(state.hands[seat])
            counts[pai.tile_id] += 1
            if calc_shanten(counts, len(state.melds[seat])) != -1:
                continue
            cands = [RON_AGARI_TOKEN, PASS_TOKEN]
            chosen = 0 if ron_seat == seat else 1
            view = state.player_view(seat)
            anns.append(self._make_annotation(game_id, seat, view, state, cands, chosen))
        return anns

    def _handle_riichi(self, event: dict, state: GameState, game_id: str) -> list[Annotation]:
        """立直宣言事件 → 生成「宣言决策点」标注

        关键点（旧实现把这里写成单候选，导致 BC 梯度恒为 0）：
        - 标注必须在 `riichi_declared=True` 与 `PROG_RIICHI` 写入 **之前** 生成，
          否则输入里会泄漏「我已经立直」的信息（推理时不存在该信息）；
        - 候选集 = 通常回合候选（全手牌打牌 + RIICHI + 自摸 + 杠 + 九种九牌），
          与推理侧 turn_action 的候选集一致，标签 = RIICHI；
        - 真正的立直弃牌由随后的 dahai 事件生成第二帧（frame B），候选集为「打出后仍听牌」。
        """
        seat = event.get("actor", 0)
        anns: list[Annotation] = []

        cands = self._build_turn_candidate_tokens(state, seat)
        if RIICHI_TOKEN not in cands:
            import logging
            logging.getLogger(__name__).warning(
                "reach: RIICHI not in candidates seat=%d game=%s cands=%s",
                seat, game_id, cands,
            )
        else:
            chosen = cands.index(RIICHI_TOKEN)
            view   = state.player_view(seat)
            anns.append(self._make_annotation(game_id, seat, view, state, cands, chosen))

        # ── 更新状态（在标注之后）──────────────────────────────
        state.riichi_declared[seat] = True
        # 记录立直宣言时已有的弃牌数，下一张打出的牌就是立直牌
        state.riichi_discard_idx[seat] = len(state.discards[seat])
        state.progression.append(PROG_RIICHI_BASE + seat)
        return anns

    def _handle_end_game(
        self,
        event: dict,
        state: GameState,
        all_anns: list[Annotation],
    ):
        """对局最终结算：用累计后的真实终局分回填所有标注的 final_delta_score / final_rank。

        兼容两种输入：
        - 旧 raw（event 带 final_scores）：优先用 event["final_scores"]；
        - 新 raw / 无 final_scores：用 simulator 逐局累加得到的 state.scores。
        """
        final_scores = event.get("final_scores")
        if not final_scores or len(final_scores) < 4:
            final_scores = list(state.scores)
        if len(final_scores) < 4:
            return

        final_ranks = _scores_to_ranks(final_scores)
        for ann in all_anns:
            seat = ann.player_id
            ann.final_rank = final_ranks[seat]
            # final_delta_score：终局分 - 初始分（25000）
            ann.final_delta_score = int(final_scores[seat]) - 25000

    def _handle_end_kyoku(
        self,
        event: dict,
        state: GameState,
        kyoku_anns: list[Annotation],
        all_anns: list[Annotation],
    ):
        """局结束：回填结果标注"""
        etype = event["type"]

        # 天凤 sc 的 delta 单位是 100 点；这里统一换算成实际点数。
        # 注意：raw 事件里的绝对 `scores` 字段在旧版解析器里可能已被错算
        # （100 点 delta 直接加到点数量分），因此以 deltas*100 累计为准。
        deltas_100 = event.get("deltas", [0] * 4)
        deltas_pts = [int(d) * 100 for d in deltas_100]
        new_scores = [state.scores[i] + deltas_pts[i] for i in range(4)]
        ranks = _scores_to_ranks(new_scores)

        # 回填每条标注的 round_delta_score（实际点数）；final_rank 在 end_game 统一覆盖
        for ann in kyoku_anns:
            seat = ann.player_id
            ann.round_delta_score = deltas_pts[seat]
            ann.final_rank        = ranks[seat]

        all_anns.extend(kyoku_anns)

        # 更新分数
        for i in range(4):
            state.scores[i] = new_scores[i]
        # B9 fix: 只有和了才清空供托，流局时供托保留到下一局
        if etype == "hora" and event.get("deltas"):
            state.kyotaku = 0

    # ─────────────────────────────────────────
    # 辅助方法
    # ─────────────────────────────────────────

    def _compute_ankan_candidates(self, state: GameState, seat: int) -> list[int]:
        """摸牌后可以暗杠的候选 token 列表（含 PASS）"""
        from rinshan.constants import ANKAN_OFFSET, PASS_TOKEN
        counts = [0] * 34
        for t in state.hands[seat]:
            counts[t.tile_id] += 1
        tokens = [ANKAN_OFFSET + i for i, c in enumerate(counts) if c >= 4]
        if not tokens:
            return []
        tokens.append(PASS_TOKEN)
        return tokens

    def _compute_kakan_candidates(self, state: GameState, seat: int) -> list[int]:
        """摸牌后可以加杠的候选 token 列表（含 PASS）"""
        from rinshan.constants import KAKAN_OFFSET, PASS_TOKEN
        ponned = set()
        for meld_type, tiles in state.melds[seat]:
            if meld_type == "pon":
                ponned.add(tiles[0].tile_id)
        counts = [0] * 34
        for t in state.hands[seat]:
            counts[t.tile_id] += 1
        tokens = [KAKAN_OFFSET + tid for tid in ponned if counts[tid] >= 1]
        if not tokens:
            return []
        tokens.append(PASS_TOKEN)
        return tokens

    def _compute_naki_candidates(
        self,
        state: GameState,
        seat: int,
        target: int,
        pai: "Tile",
    ) -> list[int]:
        """
        计算 seat 对 target 打出的 pai 能执行的鸣牌候选 token 列表。
        始终包含 PASS_TOKEN（选择不鸣）。
        若无任何鸣牌机会（只剩 PASS），返回空列表——表示不生成决策点。
        立直中的玩家只能荣和或 pass，不能吃/碰/杠。
        """
        from rinshan.constants import (
            CHI_OFFSET, PON_OFFSET, DAIMINKAN_OFFSET, PASS_TOKEN,
            RON_AGARI_TOKEN,
        )
        from rinshan.engine.action import chi_type_to_idx

        hand = state.hands[seat]
        counts = [0] * 34
        for t in hand:
            counts[t.tile_id] += 1

        tokens: list[int] = []

        # 立直中：只能荣和，不能吃/碰/杠
        if state.in_riichi[seat]:
            if self._can_ron(state, seat, pai):
                tokens.append(RON_AGARI_TOKEN)
            if not tokens:
                return []  # 立直中不能荣和，不生成决策点
            tokens.append(PASS_TOKEN)
            return tokens

        # 候选顺序与推理侧 `_LRStateTracker.build_candidates` 保持一致：
        #   RON → PON → CHI(form2/form1/form0) → DAIMINKAN → PASS
        # ── 荣和（需要役，与引擎 can_ron_agari 一致）──────
        if self._can_ron(state, seat, pai):
            tokens.append(RON_AGARI_TOKEN)

        # ── 牌山耗尽后的弃牌：只能荣和（河底捞鱼），不能吃/碰/杠 ──
        # 注意：荣和 token 已在上面统一加入，这里不要再 append 一次。
        if state.tiles_left == 0:
            if not tokens:
                return []
            tokens.append(PASS_TOKEN)
            return tokens

        # ── 碰（任意方向均可）────────────────────────
        if counts[pai.tile_id] >= 2:
            tokens.append(PON_OFFSET + pai.tile_id)

        # ── 吃（仅上家，且不是字牌）─────────────────
        is_upper = (target == (seat - 1) % 4)
        if is_upper and not pai.is_honor:
            suit  = pai.tile_id // 9
            num   = pai.tile_id % 9  # 0-based

            # can_chi_low：吃对象是最低张 → consumed=[num+1,num+2] → form=2, low=num(1-based)
            if num <= 6 and counts[suit*9 + num + 1] > 0 and counts[suit*9 + num + 2] > 0:
                tokens.append(CHI_OFFSET + chi_type_to_idx(suit, num + 1, 2))
            # can_chi_mid：吃对象是中间张 → consumed=[num-1,num+1] → form=1
            if num >= 1 and num <= 7 and counts[suit*9 + num - 1] > 0 and counts[suit*9 + num + 1] > 0:
                tokens.append(CHI_OFFSET + chi_type_to_idx(suit, num, 1))
            # can_chi_high：吃对象是最高张 → consumed=[num-2,num-1] → form=0, low=num-1(1-based)
            if num >= 2 and counts[suit*9 + num - 2] > 0 and counts[suit*9 + num - 1] > 0:
                tokens.append(CHI_OFFSET + chi_type_to_idx(suit, num - 1, 0))

        # ── 大明杠（手里有3张）───────────────────────
        if counts[pai.tile_id] >= 3:
            tokens.append(DAIMINKAN_OFFSET + pai.tile_id)

        if not tokens:
            return []  # 没有任何鸣牌机会，不生成决策点

        tokens.append(PASS_TOKEN)
        return tokens

    # ─────────────────────────────────────────
    # 决策点候选构造（训练侧，必须与推理侧一致）
    # 推理侧参考：libriichi_agent._LRStateTracker.build_candidates →
    #   discards(plain asc, aka asc) → RIICHI → TSUMO → ANKAN → KAKAN → RYUKYOKU
    # ─────────────────────────────────────────

    _AKA_TOKEN_BY_TILE = {4: 34, 13: 35, 22: 36}

    def _discard_token(self, tile: Tile) -> int:
        """Tile → 打牌 token（赤牌映射到 71/72/73）"""
        if tile.is_aka and tile.tile_id in self._AKA_TOKEN_BY_TILE:
            return DISCARD_OFFSET + self._AKA_TOKEN_BY_TILE[tile.tile_id]
        return DISCARD_OFFSET + tile.tile_id

    def _legal_discard_tokens(self, state: GameState, seat: int) -> list[int]:
        """手牌里所有可打出的牌（含赤宝牌身份），顺序与推理侧 valid_discards 一致：
        普通牌 token 升序，随后赤宝牌 token（71/72/73）升序。

        吃/碰后的一手要排除「喰い替え」禁止牌（与 libriichi forbidden_tiles 一致）。
        """
        forbidden = state.forbidden_tiles[seat]
        plain: set[int] = set()
        aka:   set[int] = set()
        for t in state.hands[seat]:
            if t.tile_id in forbidden:
                continue
            if t.is_aka:
                aka.add(t.tile_id)
            else:
                plain.add(t.tile_id)
        tokens = [DISCARD_OFFSET + tid for tid in sorted(plain)]
        for tid in sorted(aka):
            aka_idx = self._AKA_TOKEN_BY_TILE.get(tid)
            if aka_idx is not None:
                tokens.append(DISCARD_OFFSET + aka_idx)
        return tokens

    def _tenpai_preserving_discard_tokens(
        self, state: GameState, seat: int
    ) -> list[int]:
        """打出后仍听牌（shanten==0）的弃牌 token 列表（升序）。

        用于：
        - 立直宣言后的强制弃牌帧（frame B）；
        - can_riichi 判定（存在一张打牌后听牌的牌即可宣言）。
        """
        counts = hand_to_counts(state.hands[seat])
        meld_count = len(state.melds[seat])
        tokens: list[int] = []
        seen: set[tuple[int, bool]] = set()
        forbidden = state.forbidden_tiles[seat]
        for tile in state.hands[seat]:
            if tile.tile_id in forbidden:
                continue
            key = (tile.tile_id, tile.is_aka)
            if key in seen:
                continue
            seen.add(key)
            counts[tile.tile_id] -= 1
            if calc_shanten(counts, meld_count) == 0:
                tokens.append(self._discard_token(tile))
            counts[tile.tile_id] += 1
        return sorted(set(tokens))

    def _can_riichi(self, state: GameState, seat: int) -> bool:
        """立直宣言合法性（与天凤/libriichi 规则对齐）。"""
        if state.riichi_declared[seat] or state.in_riichi[seat]:
            return False
        # 门清：暗杠不破坏门清；吃/碰/大明杠/加杠都算副露
        if any(mtype != "ankan" for mtype, _tiles in state.melds[seat]):
            return False
        if state.scores[seat] < 1000:           # 点数 >= 1000
            return False
        if state.tiles_left < 4:                # 牌山 >= 4 张
            return False
        # 注意：振听不影响立直宣言（天凤/libriichi 规则允许振听立直，只是不能荣和），
        # 因此这里不能检查 is_furiten，否则会与推理侧 can_riichi 不一致。
        # 注意：libriichi 的 PlayerState.shanten 做了 .max(0)，和牌手在引擎里
        # 也被视为 shanten 0，can_riichi 仍可能为 True（引擎权威行为）。训练侧
        # 必须镜像该行为，否则出现「推理有 RIICHI 候选、训练没有」的错位。
        # 存在一张打牌后仍听牌的牌（覆盖 shanten 0/1 两种情况）
        return len(self._tenpai_preserving_discard_tokens(state, seat)) > 0

    def _can_tsumo_agari(self, state: GameState, seat: int) -> bool:
        """自摸和牌合法性（需要役）。"""
        counts = hand_to_counts(state.hands[seat])
        meld_count = len(state.melds[seat])
        if calc_shanten(counts, meld_count) != -1:
            return False
        win_tile = state.last_draw
        if win_tile is None:
            return False
        # 与 libriichi tsumo 的快捷条件一致：门清自摸 / 立直 / 海底 / 岭上 /
        # 天和·地和 本身即构成役，不需要再做役种判定（否则会漏掉这些和牌）。
        menzen = all(mtype == "ankan" for mtype, _ in state.melds[seat])
        no_calls = not any(state.melds[s] for s in range(4))
        if (
            menzen
            or state.in_riichi[seat]
            or state.riichi_accepted[seat]
            or state.tiles_left == 0
            or state.at_rinshan[seat]
            or (state.self_first_turn[seat] and no_calls)
        ):
            return True
        hand = list(state.hands[seat])
        # 从手牌去掉和牌张（优先赤身份）
        removed = False
        for i in range(len(hand) - 1, -1, -1):
            if hand[i].tile_id == win_tile.tile_id and hand[i].is_aka == win_tile.is_aka:
                hand.pop(i)
                removed = True
                break
        if not removed:
            for i in range(len(hand) - 1, -1, -1):
                if hand[i].tile_id == win_tile.tile_id:
                    hand.pop(i)
                    break
        try:
            from rinshan.engine.hora_calc import has_yaku
            return bool(has_yaku(
                hand=hand,
                win_tile=win_tile,
                melds=list(state.melds[seat]),
                is_tsumo=True,
                is_riichi=bool(state.in_riichi[seat] or state.riichi_accepted[seat]),
                player_wind=(seat - state.dealer) % 4,
                round_wind=state.round_wind,
            ))
        except Exception:
            return True

    def _can_ron(self, state: GameState, seat: int, pai: Tile) -> bool:
        """荣和合法性（振听 + 和牌形 + 役），与 libriichi can_ron_agari 对齐。"""
        if state.is_furiten(seat):
            if os.environ.get("RINSHAN_DEBUG_RON") and pai.tile_id == 14:
                import logging
                logging.getLogger(__name__).warning(
                    "can_ron=False(furiten): seat=%d win=%s furiten=%s junme=%s riichi=%s hand=%s",
                    seat, pai, state.furiten[seat], state.furiten_junme[seat],
                    state.furiten_riichi[seat], [str(t) for t in state.hands[seat]],
                )
            return False
        counts = hand_to_counts(state.hands[seat])
        counts[pai.tile_id] += 1
        if calc_shanten(counts, len(state.melds[seat])) != -1:
            return False
        # 立直（含一发）与河底捞鱼本身即役，与 libriichi dahai 的快捷条件一致
        if state.in_riichi[seat] or state.riichi_accepted[seat] or state.tiles_left == 0:
            return True
        try:
            from rinshan.engine.hora_calc import has_yaku
            res = bool(has_yaku(
                hand=list(state.hands[seat]),
                win_tile=pai,
                melds=list(state.melds[seat]),
                is_tsumo=False,
                is_riichi=bool(state.in_riichi[seat] or state.riichi_accepted[seat]),
                player_wind=(seat - state.dealer) % 4,
                round_wind=state.round_wind,
            ))
            if not res and os.environ.get("RINSHAN_DEBUG_RON"):
                import logging
                logging.getLogger(__name__).warning(
                    "can_ron=False(no yaku): seat=%d win=%s hand=%s melds=%s",
                    seat, pai, [str(t) for t in state.hands[seat]],
                    [[str(x) for x in tiles] for _, tiles in state.melds[seat]],
                )
            return res
        except Exception:
            return True

    def _kans_on_board(self, state: GameState) -> int:
        return sum(
            1
            for s in range(4)
            for mtype, _tiles in state.melds[s]
            if mtype in ("ankan", "kakan", "daiminkan")
        )

    def _ankan_tokens(self, state: GameState, seat: int) -> list[int]:
        """暗杠候选 token（不含 PASS）。立直宣言后不能杠（与 Rust reach() 清 can_ankan 对齐）。"""
        # 立直宣言后、尚未 accepted 的那一打不能杠（Rust reach() 清 can_ankan）；
        # 已 accepted 的立直仍可暗杠（要求不改变待张，走下面的 in_riichi 分支）。
        if state.riichi_declared[seat] and not state.in_riichi[seat]:
            return []
        if state.last_draw is None:
            return []
        if state.tiles_left == 0 or self._kans_on_board(state) >= 4:
            return []
        counts = hand_to_counts(state.hands[seat])
        tokens: list[int] = []
        if state.in_riichi[seat]:
            # 立直中暗杠要求不改变待张（Tenhou 规则）；这里只允许刚摸到的牌四张同型
            if state.last_draw is not None and counts[state.last_draw.tile_id] == 4:
                tokens.append(ANKAN_OFFSET + state.last_draw.tile_id)
            return tokens
        for tid, c in enumerate(counts):
            if c >= 4:
                tokens.append(ANKAN_OFFSET + tid)
        return tokens

    def _kakan_tokens(self, state: GameState, seat: int) -> list[int]:
        """加杠候选 token（不含 PASS）。

        立直宣言后（declared，含尚未 accepted 的那一打）不能杠：libriichi 在
        `reach()` 里会清掉 can_ankan/can_kakan，训练侧必须一致。
        """
        if state.riichi_declared[seat] or state.in_riichi[seat] or state.tiles_left == 0:
            return []
        # 只有自己摸牌后的回合才能加杠；吃/碰后的那一打不能杠（与 libriichi 对齐）
        if state.last_draw is None:
            return []
        if self._kans_on_board(state) >= 4:
            return []
        ponned = {tiles[0].tile_id for mtype, tiles in state.melds[seat] if mtype == "pon"}
        counts = hand_to_counts(state.hands[seat])
        return [KAKAN_OFFSET + tid for tid in sorted(ponned) if counts[tid] >= 1]

    def _can_kyushu_kyuhai(self, state: GameState, seat: int) -> bool:
        """九种九牌：自家本局第一巡（第一自摸）时，幺九牌种类 >= 9。

        规则：自家本局第一巡（第一自摸）且**全场还没有任何鸣牌/杠**（别人的打牌不影响），
        幺九牌种类 >= 9。旧实现要求「全场无打牌」过于严格，后来又漏掉「别人鸣牌后
        不能九种九牌」——Rust 在任意玩家鸣牌时清 can_w_riichi，这里必须对齐。
        """
        if len(state.hands[seat]) != 14:
            return False
        if not state.self_first_turn[seat]:
            return False
        if any(state.melds[s] for s in range(4)):
            return False
        yaochu = set([0, 8, 9, 17, 18, 26] + list(range(27, 34)))
        kinds = {t.tile_id for t in state.hands[seat] if t.tile_id in yaochu}
        return len(kinds) >= 9

    def _build_turn_candidate_tokens(self, state: GameState, seat: int) -> list[int]:
        """构造「自家回合动作」的候选 token 列表（与推理侧一致）。

        顺序：打牌（普通升序 + 赤牌）/ 立直 / 自摸 / 暗杠 / 加杠 / 九种九牌。
        - 已立直（accepted）：只能打刚摸到的那张（+自摸/暗杠）；
        - 立直宣言后的那一打（declared 未 accepted）：只能打保听的牌。
        """
        tokens: list[int] = []
        accepted = state.in_riichi[seat]
        declared = state.riichi_declared[seat] and not accepted

        if accepted:
            if state.last_draw is not None:
                tokens.append(self._discard_token(state.last_draw))
        elif declared:
            tokens.extend(self._tenpai_preserving_discard_tokens(state, seat))
        else:
            tokens.extend(self._legal_discard_tokens(state, seat))
            if self._can_riichi(state, seat):
                tokens.append(RIICHI_TOKEN)

        if self._can_tsumo_agari(state, seat):
            tokens.append(TSUMO_AGARI_TOKEN)

        tokens.extend(self._ankan_tokens(state, seat))
        tokens.extend(self._kakan_tokens(state, seat))

        if self._can_kyushu_kyuhai(state, seat):
            tokens.append(RYUKYOKU_TOKEN)

        # 去重保序（理论上不会重复，防御性处理）
        seen: set[int] = set()
        result: list[int] = []
        for tok in tokens:
            if tok not in seen:
                seen.add(tok)
                result.append(tok)
        return result

    def _compute_discard_candidates(
        self, state: GameState, seat: int
    ) -> ActionCandidate:
        """（兼容旧接口）回合动作候选摘要，候选 token 请用 _build_turn_candidate_tokens。"""
        cands = ActionCandidate()
        if state.in_riichi[seat]:
            if state.last_draw is not None:
                cands.discard_candidates = [state.last_draw.tile_id]
        elif state.riichi_declared[seat]:
            cands.discard_candidates = [
                t - DISCARD_OFFSET
                for t in self._tenpai_preserving_discard_tokens(state, seat)
                if t < DISCARD_OFFSET + 34
            ]
        else:
            cands.discard_candidates = sorted({t.tile_id for t in state.hands[seat]})
        cands.can_discard = bool(cands.discard_candidates)
        cands.can_riichi = self._can_riichi(state, seat)
        cands.can_tsumo = self._can_tsumo_agari(state, seat)
        cands.can_ankan = bool(self._ankan_tokens(state, seat))
        cands.can_kakan = bool(self._kakan_tokens(state, seat))
        cands.can_ryukyoku = self._can_kyushu_kyuhai(state, seat)
        return cands

    def _find_action_idx(self, cands: list[int], action: Action) -> int:
        token = encode_action(action)
        for i, c in enumerate(cands):
            if c == token:
                return i
        # 找不到对应 token：记录警告并返回 0（第一个候选）
        import logging
        logging.getLogger(__name__).debug(
            f"_find_action_idx: token {token} not in cands {cands}, fallback to 0"
        )
        return 0

    def _make_annotation(
        self,
        game_id: str,
        seat: int,
        view: PlayerView,
        state: GameState,
        cands: list[int],
        chosen: int,
    ) -> Annotation:
        counts = hand_to_counts(view.hand)
        meld_count = len(view.melds[0]) if view.melds else 0
        sht = calc_shanten(counts, meld_count)

        # ── 对手待张计算 ────────────────────────────────────────────
        # 一次计算后同时供 deal_in_risk / opp_tenpai / aux 使用，避免重复枚举。
        opp_wait_tiles = self._calc_opp_wait_tiles(state, seat)
        opp_tenpai = [0, 0, 0]
        for i in range(3):
            opp_abs = (seat + i + 1) % 4
            opp_hand = state.hands[opp_abs]
            if not opp_hand:
                continue
            if state.in_riichi[opp_abs]:
                opp_tenpai[i] = 1
                continue
            c = hand_to_counts(opp_hand)
            mc = len(state.melds[opp_abs])
            if sum(c) == 13 and calc_shanten(c, mc) == 0:
                opp_tenpai[i] = 1

        aux = AuxTargets(
            shanten        = sht,
            tenpai_prob    = float(sht <= 0),
            deal_in_risk   = self._calc_deal_in_risk(state, seat, opp_wait_tiles),
            opp_tenpai     = opp_tenpai,
            opp_wait_tiles = opp_wait_tiles,
        )

        # ── 立直上下文（旋转到 [0]=己方）──────────────────────────
        def _rot(lst, n):
            return lst[n:] + lst[:n]

        # 立直宣言牌：从 discards[seat][riichi_discard_idx[seat]] 读取
        riichi_discard_tile = []
        for s in range(4):
            idx = state.riichi_discard_idx[s]
            if idx >= 0 and idx < len(state.discards[s]):
                riichi_discard_tile.append(state.discards[s][idx])
            else:
                riichi_discard_tile.append(None)
        riichi_discard_tile = _rot(riichi_discard_tile, seat)

        # 宣言巡目：riichi_discard_idx 就是宣言时已打出的张数
        riichi_junme_abs = list(state.riichi_discard_idx)
        riichi_junme = _rot(riichi_junme_abs, seat)

        # 振听：存储综合振听状态（永久 | 立直永久 | 同巡临时）
        riichi_furiten = _rot(
            [state.is_furiten(s) for s in range(4)], seat
        )

        return Annotation(
            game_id              = game_id,
            player_id            = seat,
            round_wind           = view.round_wind,
            round_num            = view.round_num,
            honba                = view.honba,
            kyotaku              = view.kyotaku,
            scores               = list(view.scores),
            tiles_left           = view.tiles_left,
            hand                 = list(view.hand),
            dora_indicators      = list(view.dora_indicators),
            discards             = [list(d) for d in view.discards],
            melds                = [list(m) for m in view.melds],
            riichi_declared      = list(view.riichi_declared),
            riichi_discard_tile  = riichi_discard_tile,
            riichi_junme         = riichi_junme,
            riichi_furiten       = riichi_furiten,
            progression          = list(view.progression),
            action_candidates    = list(cands),
            action_chosen        = chosen,
            aux                  = aux,
            opponent_hands       = [
                list(state.hands[(seat + i + 1) % 4]) for i in range(3)
            ],
        )

    def _calc_opp_wait_tiles(
        self, state: GameState, seat: int
    ) -> list[list[int]]:
        """
        计算三个对手各自的待张 tile_id 列表（旋转后 opp0=(seat+1)%4）。

        - 已立直 / 13 张且听牌：枚举 34 种加牌（带 LRU 缓存）；
        - 14 张（刚摸牌）：取所有打法后的待张并集（保守估计）；
        - 其他：空列表；
        - 振听对手：空列表（无法荣和）。
        """
        result: list[list[int]] = []
        for i in range(3):
            opp = (seat + i + 1) % 4
            opp_hand = state.hands[opp]
            if not opp_hand or state.is_furiten(opp):
                result.append([])
                continue

            counts = hand_to_counts(opp_hand)
            mc = len(state.melds[opp])
            n_tiles = sum(counts)

            if state.in_riichi[opp]:
                result.append(list(_waits_of_hand(counts, mc)))
            elif n_tiles == 13 and calc_shanten(counts, mc) == 0:
                result.append(list(_waits_of_hand(counts, mc)))
            elif n_tiles == 14:
                waits_set: set[int] = set()
                for discard_t in range(34):
                    if counts[discard_t] == 0:
                        continue
                    counts[discard_t] -= 1
                    if calc_shanten(counts, mc) == 0:
                        for w in range(34):
                            counts[w] += 1
                            if calc_shanten(counts, mc) == -1:
                                waits_set.add(w)
                            counts[w] -= 1
                    counts[discard_t] += 1
                result.append(sorted(waits_set))
            else:
                result.append([])

        return result

    def _calc_deal_in_risk(
        self,
        state: GameState,
        seat: int,
        opp_waits: list[list[int]] | None = None,
    ) -> list[float]:
        """
        计算自家打出每张牌被荣和的风险度（Label B：对手待张集合）。

        risk[tile_id] = 听牌且未振听的对手中，tile 是其待张的对手数 / 3
        值域 = {0.0, 0.33, 0.67, 1.0}

        `opp_waits` 由 `_calc_opp_wait_tiles` 一次算出后复用，避免重复枚举
        （旧实现这里会把每个对手的待张重新算一遍，是标注热点之一）。
        """
        if opp_waits is None:
            opp_waits = self._calc_opp_wait_tiles(state, seat)
        danger_count = [0] * 34
        for waits in opp_waits:
            for w in waits:
                if 0 <= w < 34:
                    danger_count[w] += 1
        return [d / 3.0 for d in danger_count]



# ─────────────────────────────────────────────
# 辅助函数
# ─────────────────────────────────────────────

def _remove_tile(hand: list[Tile], tile: Tile):
    """从手牌中移除一张牌（优先移除匹配赤标记的）"""
    for i, t in enumerate(hand):
        if t.tile_id == tile.tile_id and t.is_aka == tile.is_aka:
            hand.pop(i)
            return
    # fallback：忽略赤标记
    for i, t in enumerate(hand):
        if t.tile_id == tile.tile_id:
            hand.pop(i)
            return


def _scores_to_ranks(scores: list[int]) -> list[int]:
    """分数 → 排名（0=一位，3=四位）"""
    order = sorted(range(4), key=lambda i: scores[i], reverse=True)
    ranks = [0] * 4
    for rank, seat in enumerate(order):
        ranks[seat] = rank
    return ranks
