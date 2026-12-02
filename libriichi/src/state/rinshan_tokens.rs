//! Rust-side tokenizer for the Rinshan policy model.
//!
//! Port of `rinshan/data/encoder.py` (main sequence + belief sequence) so that
//! self-play / arena inference no longer needs the Python `GameState` replay,
//! candidate builder, or encoder. This is the "single source of truth" path:
//! Rust owns the game state and produces the exact token tensors; Python only
//! runs the model forward.
//!
//! Token layout (must stay in sync with `rinshan/constants.py`):
//!   [0,33] tiles, [34,36] aka, [37,73] discard, [105,194] chi,
//!   [195,228] pon, [315,348] daiminkan, [429,462] ankan, [463,496] kakan,
//!   [497] riichi, [498] tsumo, [499] ron, [500] ryukyoku, [501] pass,
//!   [502,505] winds, [506,509] rounds, [510] game start, [511] round start,
//!   [512] pad, progression 513..1507, meta 1337..1359, belief ctx 1508..1547,
//!   score 1548..1611.
use super::PlayerState;
use crate::mjai::Event;
use crate::tile::Tile;

use anyhow::{Context, Result, bail, ensure};

// ── token constants ─────────────────────────────────────────────────────────
pub const TILE_OFFSET: u32 = 0;
pub const DISCARD_OFFSET: u32 = 37;
pub const CHI_OFFSET: u32 = 105;
pub const PON_OFFSET: u32 = 195;
pub const DAIMINKAN_OFFSET: u32 = 315;
pub const ANKAN_OFFSET: u32 = 429;
pub const KAKAN_OFFSET: u32 = 463;
pub const RIICHI_TOKEN: u32 = 497;
pub const TSUMO_AGARI_TOKEN: u32 = 498;
pub const RON_AGARI_TOKEN: u32 = 499;
pub const RYUKYOKU_TOKEN: u32 = 500;
pub const PASS_TOKEN: u32 = 501;
pub const WIND_OFFSET: u32 = 502;
pub const ROUND_OFFSET: u32 = 506;
pub const ROUND_START_TOKEN: u32 = 511;
pub const PAD_TOKEN: u32 = 512;

pub const PROG_DISCARD_BASE: u32 = 513;
pub const PROG_DRAW_BASE: u32 = 661;
pub const PROG_RIICHI_BASE: u32 = 665;
pub const PROG_CHI_BASE: u32 = 669;
pub const PROG_PON_BASE: u32 = 759;
pub const PROG_DAIMINKAN_BASE: u32 = 895;
pub const PROG_ANKAN_BASE: u32 = 1031;
pub const PROG_KAKAN_BASE: u32 = 1167;
pub const PROG_NEWDORA_BASE: u32 = 1303;
pub const PROG_DISCARD_TSUMOGIRI_BASE: u32 = 1360;

pub const HONBA_OFFSET: u32 = 1337;
pub const KYOTAKU_OFFSET: u32 = 1346;
pub const TILES_OFFSET: u32 = 1351;
pub const RIICHI_JUNME_OFFSET: u32 = 1508;
pub const RIICHI_FURITEN_OFFSET: u32 = 1544;
pub const SCORE_OFFSET: u32 = 1548;

pub const MAX_GAME_META_LEN: usize = 20;
pub const MAX_DORA_LEN: usize = 5;
pub const MAX_HAND_LEN: usize = 14;
pub const MAX_MELD_LEN: usize = 16;
pub const MAX_PROGRESSION_LEN: usize = 113;
pub const MAX_CANDIDATES_LEN: usize = 32;
pub const SEQ_LEN: usize = MAX_GAME_META_LEN
    + MAX_DORA_LEN
    + MAX_HAND_LEN
    + MAX_MELD_LEN
    + MAX_PROGRESSION_LEN
    + MAX_CANDIDATES_LEN;
/// Matches `rinshan/model/belief.py` default (MAX_PROGRESSION_LEN + 20 + 12).
pub const BELIEF_LEN: usize = MAX_PROGRESSION_LEN + 20 + 12;

#[inline]
#[must_use]
pub fn tile_token(t: Tile) -> u32 {
    // Tile ids: 0-33 normal, 34-36 aka. The tile token space uses the same ids.
    t.as_u8() as u32
}

#[inline]
#[must_use]
pub fn discard_token(t: Tile) -> u32 {
    DISCARD_OFFSET + t.as_u8() as u32
}

#[inline]
#[must_use]
fn score_token(score: i32, seat: usize) -> u32 {
    let bin = ((score + 60_000) / 10_000).clamp(0, 15) as u32;
    SCORE_OFFSET + seat as u32 * 16 + bin
}

#[inline]
fn push_pad(v: &mut Vec<u32>, target_len: usize) {
    while v.len() < target_len {
        v.push(PAD_TOKEN);
    }
}

/// One decision point encoded into model input tensors.
#[derive(Debug, Clone)]
pub struct EncodedDecision {
    pub tokens: Vec<u32>,
    pub candidate_mask: Vec<u8>,
    pub pad_mask: Vec<u8>,
    pub belief_tokens: Vec<u32>,
    pub belief_pad_mask: Vec<u8>,
    pub candidates: Vec<u32>,
}

/// Turn-action candidate tokens, ordered exactly like the Python agent:
/// `discards(plain asc, aka asc) → RIICHI → TSUMO → ANKAN → KAKAN → RYUKYOKU`.
#[must_use]
pub fn turn_candidates(state: &PlayerState) -> Vec<u32> {
    let cans = state.last_cans();
    let mut out = Vec::with_capacity(24);

    if cans.can_discard {
        let valid = state.discard_candidates_aka();
        for (i, ok) in valid.iter().enumerate() {
            if *ok {
                out.push(DISCARD_OFFSET + i as u32);
            }
        }
    }
    if cans.can_riichi {
        out.push(RIICHI_TOKEN);
    }
    if cans.can_tsumo_agari {
        out.push(TSUMO_AGARI_TOKEN);
    }
    if cans.can_ankan {
        for t in state.ankan_candidates() {
            out.push(ANKAN_OFFSET + t.deaka().as_u8() as u32);
        }
    }
    if cans.can_kakan {
        for t in state.kakan_candidates() {
            out.push(KAKAN_OFFSET + t.deaka().as_u8() as u32);
        }
    }
    if cans.can_ryukyoku {
        out.push(RYUKYOKU_TOKEN);
    }
    out
}

/// Naki / pass candidate tokens, ordered like the Python agent:
/// `RON → PON → CHI(low/mid/high) → DAIMINKAN → PASS`.
#[must_use]
pub fn naki_candidates(state: &PlayerState) -> Vec<u32> {
    let cans = state.last_cans();
    let mut out = Vec::with_capacity(8);
    if cans.can_ron_agari {
        out.push(RON_AGARI_TOKEN);
    }
    if cans.can_pon {
        if let Some(t) = state.last_kawa_tile() {
            out.push(PON_OFFSET + t.deaka().as_u8() as u32);
        }
    }
    if let Some(t) = state.last_kawa_tile() {
        let tid = t.deaka().as_u8();
        let suit = (tid / 9) as u32;
        let num0 = (tid % 9) as u32; // 0-based
        // form 2: called tile is the lowest (consumed = num0+1, num0+2)
        if cans.can_chi_low {
            out.push(CHI_OFFSET + suit * 30 + num0 * 3 + 2);
        }
        // form 1: called tile is the middle (consumed = num0-1, num0+1)
        if cans.can_chi_mid {
            out.push(CHI_OFFSET + suit * 30 + (num0 - 1) * 3 + 1);
        }
        // form 0: called tile is the highest (consumed = num0-2, num0-1)
        if cans.can_chi_high {
            out.push(CHI_OFFSET + suit * 30 + (num0 - 2) * 3 + 0);
        }
        if cans.can_daiminkan {
            out.push(DAIMINKAN_OFFSET + tid as u32);
        }
    }
    out.push(PASS_TOKEN);
    out
}

fn hand_tokens(state: &PlayerState) -> Vec<u32> {
    let tehai = state.tehai();
    let akas = state.akas_in_hand();
    let mut out = Vec::with_capacity(14);
    for tid in 0..34usize {
        let count = tehai[tid] as usize;
        if count == 0 {
            continue;
        }
        let aka_idx = match tid {
            4 => Some(0usize),
            13 => Some(1),
            22 => Some(2),
            _ => None,
        };
        let mut normal = count;
        if let Some(ai) = aka_idx {
            if akas[ai] {
                normal = count.saturating_sub(1);
            }
        }
        for _ in 0..normal {
            out.push(tid as u32);
        }
        if let Some(ai) = aka_idx {
            if akas[ai] {
                out.push([34u32, 35, 36][ai]);
            }
        }
    }
    out
}

fn round_wind(state: &PlayerState) -> u32 {
    // bakaze is a Tile: E=27, S=28, W=29, N=30.
    (state.bakaze.as_u8() as u32).saturating_sub(27)
}

/// Build the main 200-token sequence + candidate mask + belief sequence.
#[must_use]
pub fn encode(
    state: &PlayerState,
    progression: &[u32],
    melds_by_seat: &[Vec<Vec<u32>>; 4],
    candidates: &[u32],
) -> EncodedDecision {
    let pid = state.player_id() as usize;

    // ── 1. GAME META (20) ─────────────────────────────
    let mut tokens: Vec<u32> = Vec::with_capacity(SEQ_LEN);
    tokens.push(ROUND_START_TOKEN);
    tokens.push(WIND_OFFSET + round_wind(state));
    tokens.push(ROUND_OFFSET + state.kyoku() as u32);
    tokens.push(HONBA_OFFSET + (state.honba() as u32).min(8));
    tokens.push(KYOTAKU_OFFSET + (state.kyotaku() as u32).min(4));
    tokens.push(TILES_OFFSET + (state.tiles_left as u32 / 9).min(8));
    for seat in 0..4usize {
        tokens.push(score_token(state.scores[seat], seat));
    }
    push_pad(&mut tokens, MAX_GAME_META_LEN);

    // ── 2. DORA (5) ───────────────────────────────────
    let dora_start = tokens.len();
    for t in state.dora_indicators.iter().take(MAX_DORA_LEN) {
        tokens.push(tile_token(*t));
    }
    push_pad(&mut tokens, dora_start + MAX_DORA_LEN);

    // ── 3. HAND (14) ──────────────────────────────────
    let hand_start = tokens.len();
    tokens.extend(hand_tokens(state).into_iter().take(MAX_HAND_LEN));
    push_pad(&mut tokens, hand_start + MAX_HAND_LEN);

    // ── 4. OWN MELDS (16) ─────────────────────────────
    let meld_start = tokens.len();
    let own_melds = &melds_by_seat[pid];
    for meld in own_melds.iter().take(4) {
        for tok in meld.iter().take(4) {
            tokens.push(*tok);
        }
    }
    push_pad(&mut tokens, meld_start + MAX_MELD_LEN);

    // ── 5. PROGRESSION (113, tail) ────────────────────
    let prog_start = tokens.len();
    let prog: &[u32] = if progression.len() > MAX_PROGRESSION_LEN {
        &progression[progression.len() - MAX_PROGRESSION_LEN..]
    } else {
        progression
    };
    tokens.extend_from_slice(prog);
    push_pad(&mut tokens, prog_start + MAX_PROGRESSION_LEN);

    // ── 6. CANDIDATES (32) ────────────────────────────
    let cand_start = tokens.len();
    let n_cands = candidates.len().min(MAX_CANDIDATES_LEN);
    tokens.extend_from_slice(&candidates[..n_cands]);
    push_pad(&mut tokens, cand_start + MAX_CANDIDATES_LEN);
    debug_assert_eq!(tokens.len(), SEQ_LEN);

    let pad_mask: Vec<u8> = tokens.iter().map(|t| u8::from(*t == PAD_TOKEN)).collect();
    let mut candidate_mask = vec![0u8; MAX_CANDIDATES_LEN];
    for m in candidate_mask.iter_mut().take(n_cands) {
        *m = 1;
    }

    // ── 7. BELIEF sequence ────────────────────────────
    // Public info only: META+DORA, 4 seats melds, riichi flags, riichi context,
    // then as much recent progression as fits (tail-preserving).
    let mut belief: Vec<u32> = tokens[..MAX_GAME_META_LEN + MAX_DORA_LEN].to_vec();

    // riichi context needs kawa; compute before borrowing melds for long.
    for rel in 0..4usize {
        let abs = (pid + rel) % 4;
        for meld in melds_by_seat[abs].iter().take(4) {
            for tok in meld.iter().take(4) {
                belief.push(*tok);
            }
        }
    }

    // riichi declared flags (relative order: self, +1, +2, +3)
    let declared_rel: [bool; 4] = {
        let mut out = [false; 4];
        for (rel, slot) in out.iter_mut().enumerate() {
            *slot = state.riichi_declared[rel];
        }
        out
    };
    for d in declared_rel {
        belief.push(if d { RIICHI_TOKEN } else { PAD_TOKEN });
    }

    // riichi context: 3 tokens per seat (discard tile, junme bin, furiten=PAD)
    for rel in 0..4usize {
        let (rd_tile, junme) = riichi_context(state, rel);
        match rd_tile {
            Some(t) => belief.push(tile_token(t)),
            None => belief.push(PAD_TOKEN),
        }
        match junme {
            Some(j) => belief.push(RIICHI_JUNME_OFFSET + rel as u32 * 9 + (j / 2).min(8)),
            None => belief.push(PAD_TOKEN),
        }
        // RIICHI_FURITEN token is disabled in the Python encoder; keep PAD for parity.
        belief.push(PAD_TOKEN);
    }

    let remaining = BELIEF_LEN.saturating_sub(belief.len());
    if remaining > 0 {
        let take = remaining.min(prog.len());
        belsay_append_tail(&mut belief, prog, take);
    }
    push_pad(&mut belief, BELIEF_LEN);
    belief.truncate(BELIEF_LEN);
    let belief_pad_mask: Vec<u8> = belief.iter().map(|t| u8::from(*t == PAD_TOKEN)).collect();

    EncodedDecision {
        tokens,
        candidate_mask,
        pad_mask,
        belief_tokens: belief,
        belief_pad_mask,
        candidates: candidates[..n_cands].to_vec(),
    }
}

#[inline]
fn belsay_append_tail(dst: &mut Vec<u32>, prog: &[u32], take: usize) {
    if take == 0 {
        return;
    }
    let start = prog.len() - take;
    dst.extend_from_slice(&prog[start..]);
}

/// Convert a chosen action token back to an mjai `Event` (nominal tiles;
/// the agent canonicalizes physical tile identities afterwards).
pub fn token_to_event(state: &PlayerState, token: u32) -> Result<Event> {
    let actor = state.player_id();
    match token {
        RIICHI_TOKEN => return Ok(Event::Reach { actor }),
        TSUMO_AGARI_TOKEN => {
            return Ok(Event::Hora {
                actor,
                target: actor,
                deltas: None,
                ura_markers: None,
            });
        }
        RON_AGARI_TOKEN => {
            let target = state.last_cans().target_actor;
            return Ok(Event::Hora {
                actor,
                target,
                deltas: None,
                ura_markers: None,
            });
        }
        RYUKYOKU_TOKEN => return Ok(Event::Ryukyoku { deltas: None }),
        PASS_TOKEN => return Ok(Event::None),
        _ => {}
    }

    if (DISCARD_OFFSET..DISCARD_OFFSET + 37).contains(&token) {
        let tid = (token - DISCARD_OFFSET) as u8; // 0-33 normal, 34-36 aka
        let pai = Tile::new_unchecked(tid);
        let tsumogiri = state
            .last_self_tsumo()
            .is_some_and(|t| t.deaka() == pai.deaka() && t.is_aka() == pai.is_aka());
        return Ok(Event::Dahai {
            actor,
            pai,
            tsumogiri,
        });
    }

    if (CHI_OFFSET..CHI_OFFSET + 90).contains(&token) {
        let idx = (token - CHI_OFFSET) as u32;
        let suit = idx / 30;
        let rem = idx % 30;
        let low = rem / 3 + 1; // 1-based
        let form = rem % 3;
        let base = suit * 9 + low - 1; // 0-based tile id of the lowest tile
        let (c0, c1, pai_tid) = match form {
            0 => (base, base + 1, base + 2),
            1 => (base, base + 2, base + 1),
            _ => (base + 1, base + 2, base),
        };
        let pai = physical_kawa_tile(state, pai_tid as u8);
        return Ok(Event::Chi {
            actor,
            target: state.last_cans().target_actor,
            pai,
            consumed: [Tile::new_unchecked(c0 as u8), Tile::new_unchecked(c1 as u8)],
        });
    }

    if (PON_OFFSET..PON_OFFSET + 34).contains(&token) {
        let tid = (token - PON_OFFSET) as u8;
        let pai = physical_kawa_tile(state, tid);
        return Ok(Event::Pon {
            actor,
            target: state.last_cans().target_actor,
            pai,
            consumed: [pai, pai],
        });
    }
    if (DAIMINKAN_OFFSET..DAIMINKAN_OFFSET + 34).contains(&token) {
        let tid = (token - DAIMINKAN_OFFSET) as u8;
        let pai = physical_kawa_tile(state, tid);
        return Ok(Event::Daiminkan {
            actor,
            target: state.last_cans().target_actor,
            pai,
            consumed: [pai, pai, pai],
        });
    }
    if (ANKAN_OFFSET..ANKAN_OFFSET + 34).contains(&token) {
        let tid = (token - ANKAN_OFFSET) as u8;
        let t = Tile::new_unchecked(tid);
        return Ok(Event::Ankan {
            actor,
            consumed: [t, t, t, t],
        });
    }
    if (KAKAN_OFFSET..KAKAN_OFFSET + 34).contains(&token) {
        let tid = (token - KAKAN_OFFSET) as u8;
        let t = Tile::new_unchecked(tid);
        return Ok(Event::Kakan {
            actor,
            pai: t,
            consumed: [t, t, t],
        });
    }

    bail!("cannot convert action token {token} to mjai event")
}


/// Riichi declaration discard tile + declaration turn (number of discards before
/// the riichi discard), mirroring `MjaiSimulator._make_annotation`.
fn riichi_context(state: &PlayerState, rel: usize) -> (Option<Tile>, Option<u32>) {
    if !state.riichi_declared[rel] {
        return (None, None);
    }
    let mut seen = 0u32;
    for item in state.kawa[rel].iter().flatten() {
        if item.sutehai.is_riichi {
            return (Some(item.sutehai.tile), Some(seen));
        }
        seen += 1;
    }
    // 立直宣言后、立直牌尚未打出（frame B）：junme = 已打出张数
    (None, Some(seen))
}

/// Encode the current state as a single decision; used by the agent.
#[must_use]
pub fn encode_candidates(
    state: &PlayerState,
    progression: &[u32],
    melds_by_seat: &[Vec<Vec<u32>>; 4],
    candidates: &[u32],
) -> Result<EncodedDecision> {
    let mut cands = candidates.to_vec();
    ensure!(
        !cands.is_empty(),
        "empty candidate list for player {}",
        state.player_id()
    );
    if cands.len() > MAX_CANDIDATES_LEN {
        cands.truncate(MAX_CANDIDATES_LEN);
    }
    Ok(encode(state, progression, melds_by_seat, &cands))
}

/// Progression token for one mjai event (mirrors `MjaiSimulator` handlers).
#[must_use]
pub fn progression_token(ev: &Event) -> Option<u32> {
    match ev {
        Event::Tsumo { actor, .. } => Some(PROG_DRAW_BASE + *actor as u32),
        Event::Dahai {
            actor,
            pai,
            tsumogiri,
        } => {
            let base = if *tsumogiri {
                PROG_DISCARD_TSUMOGIRI_BASE
            } else {
                PROG_DISCARD_BASE
            };
            Some(base + *actor as u32 * 37 + pai.as_u8() as u32)
        }
        Event::Reach { actor } => Some(PROG_RIICHI_BASE + *actor as u32),
        // 与 Python 训练侧一致：新宝牌 progression token 用 deaka 后的 tile id
        // （赤宝牌 5mr/5pr/5sr 与普通 5 同 token）。
        Event::Dora { dora_marker } => {
            Some(PROG_NEWDORA_BASE + dora_marker.deaka().as_u8() as u32)
        }
        Event::Chi {
            actor: _,
            target: _,
            pai,
            consumed,
        } => {
            let a = consumed[0].deaka().as_u8();
            let b = consumed[1].deaka().as_u8();
            let min = a.min(b);
            let max = a.max(b);
            let t = pai.deaka().as_u8();
            let suit = (min / 9) as u32;
            let low_num1 = (min % 9) as u32 + 1; // 1-based low tile of the chi group
            let form = if t < min {
                2u32
            } else if t < max {
                1u32
            } else {
                0u32
            };
            Some(PROG_CHI_BASE + suit * 30 + (low_num1 - 1) * 3 + form)
        }
        Event::Pon {
            actor, pai, ..
        } => Some(PROG_PON_BASE + *actor as u32 * 34 + pai.deaka().as_u8() as u32),
        Event::Daiminkan { actor, pai, .. } => Some(
            PROG_DAIMINKAN_BASE + *actor as u32 * 34 + pai.deaka().as_u8() as u32,
        ),
        Event::Ankan { actor, consumed } => Some(
            PROG_ANKAN_BASE + *actor as u32 * 34 + consumed[0].deaka().as_u8() as u32,
        ),
        Event::Kakan { actor, pai, .. } => Some(
            PROG_KAKAN_BASE + *actor as u32 * 34 + pai.deaka().as_u8() as u32,
        ),
        _ => None,
    }
}

/// Update the per-seat meld token lists (declaration order, `[pai] + consumed`
/// for chi/pon/daiminkan, matching the training annotation format).
pub fn track_melds(melds: &mut [Vec<Vec<u32>>; 4], ev: &Event) {
    match ev {
        Event::Chi {
            actor,
            pai,
            consumed,
            ..
        }
        | Event::Pon {
            actor,
            pai,
            consumed,
            ..
        } => {
            let mut row = vec![tile_token(*pai)];
            row.extend(consumed.iter().map(|t| tile_token(*t)));
            melds[*actor as usize].push(row);
        }
        Event::Daiminkan {
            actor,
            pai,
            consumed,
            ..
        } => {
            let mut row = vec![tile_token(*pai)];
            row.extend(consumed.iter().map(|t| tile_token(*t)));
            melds[*actor as usize].push(row);
        }
        Event::Ankan { actor, consumed } => {
            melds[*actor as usize].push(consumed.iter().map(|t| tile_token(*t)).collect());
        }
        Event::Kakan { actor, pai, .. } => {
            let seat = *actor as usize;
            let tid = pai.deaka().as_u8();
            for row in melds[seat].iter_mut() {
                if row.len() == 3 && row[0] == tid as u32 {
                    row.push(tile_token(*pai));
                    break;
                }
            }
        }
        _ => {}
    }
}

/// Reset per-kyoku progression & meld tracking.
pub fn reset_kyoku(progression: &mut Vec<u32>, melds: &mut [Vec<Vec<u32>>; 4]) {
    progression.clear();
    for seat in melds.iter_mut() {
        seat.clear();
    }
}


/// Prefer the physical (aka-aware) tile of the latest kawa discard; fall back to
/// a plain tile when the token does not match it (defensive).
fn physical_kawa_tile(state: &PlayerState, tid: u8) -> Tile {
    match state.last_kawa_tile() {
        Some(t) if t.deaka().as_u8() == tid => t,
        _ => Tile::new_unchecked(tid),
    }
}

/// Replay a full mjai event list for one seat and encode every decision point.
/// Used by conformance tests (Python `encoder.py` vs Rust tokenizer).
pub fn encode_events(
    events: &[Event],
    seat: u8,
) -> Result<Vec<(usize, EncodedDecision)>> {
    let mut st = PlayerState::new(seat);
    let mut progression: Vec<u32> = Vec::new();
    let mut melds: [Vec<Vec<u32>>; 4] = std::array::from_fn(|_| Vec::new());
    let mut out = Vec::new();
    for (event_idx, ev) in events.iter().enumerate() {
        st.update(ev)
            .with_context(|| format!("update failed at event {ev:?}"))?;
        if matches!(ev, Event::StartKyoku { .. }) {
            reset_kyoku(&mut progression, &mut melds);
        }
        if let Some(tok) = progression_token(ev) {
            progression.push(tok);
        }
        track_melds(&mut melds, ev);
        if st.last_cans().can_act() {
            let cans = st.last_cans();
            let turn = cans.can_discard
                || cans.can_riichi
                || cans.can_tsumo_agari
                || cans.can_ankan
                || cans.can_kakan
                || cans.can_ryukyoku;
            let cands = if turn {
                turn_candidates(&st)
            } else {
                naki_candidates(&st)
            };
            out.push((event_idx, encode_candidates(&st, &progression, &melds, &cands)?));
        }
    }
    Ok(out)
}
