/// RinshanBatchAgent — Rust-side adapter for the Rinshan Python AI engine.
///
/// Unlike MortalBatchAgent (which passes numpy feature matrices), this agent
/// passes raw mjai event JSON + a pending-decision dict directly to the Python
/// method `react_batch_requests(items)`, matching the signature expected by
/// `rinshan.self_play.agent.RinshanAgent`.
///
/// Python engine contract:
/// ```python
/// class RinshanAgent:
///     engine_type: str = "rinshan"
///     name: str
///
///     def react_batch_requests(
///         self,
///         requests: list[tuple[int, list[dict], dict]],
///     ) -> list[dict]:
///         ...
/// ```
///
/// Each request tuple is `(seat, player_events, pending)` where:
/// - `seat`          – player seat 0-3
/// - `player_events` – full mjai event log from this player's PoV (JSON dicts)
/// - `pending`       – decision context dict, e.g.:
///     turn_action:  {"type":"turn_action", "in_riichi": bool, "_game_key": str}
///     naki_or_pass: {"type":"naki_or_pass", "can_ron": bool,
///                    "discarder": int, "tile": str, "_game_key": str}
///
/// The response list contains mjai action dicts:
///   {"type":"dahai", "actor":0, "pai":"3m", "tsumogiri":false}
///   {"type":"reach", "actor":0}
///   {"type":"pon",   "actor":1, "target":0, "pai":"3m", "consumed":["3m","3m"]}
///   {"type":"hora",  "actor":1, "target":0, "pai":"3m"}
///   {"type":"tsumo", "actor":0}
///   {"type":"pass",  "actor":1}
use super::{BatchAgent, InvisibleState};
use crate::hand::tiles_to_string;
use crate::must_tile;
use crate::arena::GameResult;
use crate::mjai::{Event, EventExt};
use crate::state::PlayerState;
use crate::state::rinshan_tokens as rt;
use crate::tile::Tile;
use crate::tuz;

use anyhow::{Context, Result, bail, ensure};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyList, PyTuple};
use serde_json as json;
use std::sync::atomic::{AtomicU64, Ordering};

/// Process-wide unique id assigned to every `RinshanBatchAgent` instance.
///
/// `game_key` used to be `rust:g{game_counter}:i{index}` with a randomized
/// initial `game_counter`; two agent instances (e.g. one Python engine shared by
/// several Rust arena agents) could pick colliding counters. The Python-side
/// caches (`_state_cache`, `_lr_trackers`) are keyed by `game_key`, so a
/// collision silently mixed per-game state. Deriving the key from a
/// process-unique agent id makes the namespaces disjoint by construction.
static NEXT_RINSHAN_AGENT_ID: AtomicU64 = AtomicU64::new(1);

// ─── Tile name translation ────────────────────────────────────────────────────
//
// libriichi uses Tenhou-style honor tile names: E S W N P F C
// Rinshan Python uses mjai-style numeric names:  1z 2z 3z 4z 5z 6z 7z
//
// We translate every tile-string field in the serialised JSON event tree so
// that `Tile.from_mjai()` on the Python side works without modification.

fn libriichi_tile_to_rinshan(s: &str) -> &str {
    match s {
        "E"  => "1z", "S"  => "2z", "W"  => "3z", "N"  => "4z",
        "P"  => "5z", "F"  => "6z", "C"  => "7z",
        // aka (red-five) variants – libriichi uses e.g. "5mr", "5pr", "5sr"
        // which Rinshan also calls "0m", "0p", "0s"
        "5mr" => "0m", "5pr" => "0p", "5sr" => "0s",
        other => other,
    }
}

fn rinshan_tile_to_libriichi(s: &str) -> &str {
    match s {
        "1z" => "E",  "2z" => "S",  "3z" => "W",  "4z" => "N",
        "5z" => "P",  "6z" => "F",  "7z" => "C",
        "0m" => "5mr", "0p" => "5pr", "0s" => "5sr",
        other => other,
    }
}

/// Recursively walk a `serde_json::Value` and translate every string value
/// that looks like a tile name from libriichi format to Rinshan format.
fn translate_tiles_to_rinshan(v: &mut json::Value) {
    match v {
        json::Value::String(s) => {
            let translated = libriichi_tile_to_rinshan(s.as_str());
            if translated != s.as_str() {
                *s = translated.to_owned();
            }
        }
        json::Value::Array(arr) => {
            for item in arr.iter_mut() {
                translate_tiles_to_rinshan(item);
            }
        }
        json::Value::Object(map) => {
            // Only translate fields that are known tile fields.
            // This avoids accidentally mangling "type", "actor", etc.
            const TILE_FIELDS: &[&str] = &[
                "pai", "dora_marker", "bakaze", "consumed",
                "ura_markers", "tile",
            ];
            for (k, val) in map.iter_mut() {
                if TILE_FIELDS.contains(&k.as_str()) {
                    translate_tiles_to_rinshan(val);
                } else if k == "tehais" {
                    translate_tiles_to_rinshan(val);
                }
            }
        }
        _ => {}
    }
}

/// Translate tile names in a Python-response dict from Rinshan → libriichi.
fn translate_tiles_to_libriichi(v: &mut json::Value) {
    match v {
        json::Value::String(s) => {
            let translated = rinshan_tile_to_libriichi(s.as_str());
            if translated != s.as_str() {
                *s = translated.to_owned();
            }
        }
        json::Value::Array(arr) => {
            for item in arr.iter_mut() {
                translate_tiles_to_libriichi(item);
            }
        }
        json::Value::Object(map) => {
            const TILE_FIELDS: &[&str] = &["pai", "consumed"];
            for (k, val) in map.iter_mut() {
                if TILE_FIELDS.contains(&k.as_str()) {
                    translate_tiles_to_libriichi(val);
                }
            }
        }
        _ => {}
    }
}

/// Truncate a raw payload for inclusion in an error message.
fn response_snippet(s: &str) -> &str {
    const MAX: usize = 512;
    if s.len() <= MAX {
        return s;
    }
    let mut end = MAX;
    while !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Attach the authoritative observation snapshot to a pending decision dict.
///
/// Python consumes these fields to fix up aka identities of naki `consumed`
/// lists and to avoid relying on its own (potentially drifted) replay state:
///
/// - `tehai`: 34-length array of deaka'd tile counts (index = tile id, m/p/s then ESWNPFC)
/// - `akas`:  `[5m, 5p, 5s]` – whether the red five is currently in hand
/// - `last_tsumo`: tile just drawn by this player in Rinshan notation
///   (`"3m"`, `"0p"`, ...) or `null` when the player is not holding a fresh draw
///   (e.g. after chi/pon, or while responding to another player's discard)
fn insert_observation_snapshot(
    map: &mut json::Map<String, json::Value>,
    state: &PlayerState,
    last_tsumo: Option<Tile>,
) {
    let tehai: Vec<json::Value> = state
        .tehai()
        .iter()
        .map(|&count| json::Value::Number(count.into()))
        .collect();
    map.insert("tehai".into(), json::Value::Array(tehai));

    let akas: Vec<json::Value> = state
        .akas_in_hand()
        .iter()
        .map(|&has_aka| json::Value::Bool(has_aka))
        .collect();
    map.insert("akas".into(), json::Value::Array(akas));

    let last_tsumo = last_tsumo.map_or(json::Value::Null, |tile| {
        json::Value::String(libriichi_tile_to_rinshan(&tile.to_string()).to_owned())
    });
    map.insert("last_tsumo".into(), last_tsumo);
}

/// Rewrite the physical identity (plain vs aka) of tiles that are being
/// consumed from the player's own hand so they exactly match the authoritative
/// Rust state (`state.tehai` + `state.akas_in_hand`).
///
/// The deaka'd multiset is kept unchanged; only aka identities are adjusted:
/// - a requested aka is kept only when the red five is actually in hand;
/// - a requested plain five is turned into the aka when the hand only has the
///   red copy left (otherwise the exported log would reference a tile that does
///   not exist).
///
/// Returns an error when the requested deaka multiset cannot be satisfied at
/// all (i.e. the Python side has drifted from the authoritative hand).
fn canonicalize_hand_tiles(tiles: &mut [Tile], state: &PlayerState) -> Result<()> {
    if tiles.is_empty() {
        return Ok(());
    }

    let tehai = state.tehai();
    let akas = state.akas_in_hand();
    let hand = || tiles_to_string(&tehai, akas);

    let mut need = [0_u8; 34];
    for &tile in tiles.iter() {
        need[tile.deaka().as_usize()] += 1;
    }
    for (tile_id, &needed) in need.iter().enumerate() {
        if needed == 0 {
            continue;
        }
        ensure!(
            tehai[tile_id] >= needed,
            "cannot consume {}x {}: only {} in hand (hand: {})",
            needed,
            must_tile!(tile_id),
            tehai[tile_id],
            hand(),
        );
    }

    for (tile_id, &needed) in need.iter().enumerate() {
        if needed == 0 {
            continue;
        }
        let deaka = must_tile!(tile_id);
        let aka_idx = if tile_id == tuz!(5m) {
            Some(0)
        } else if tile_id == tuz!(5p) {
            Some(1)
        } else if tile_id == tuz!(5s) {
            Some(2)
        } else {
            None
        };
        let available_aka = aka_idx.map_or(0, |idx| u8::from(akas[idx]));
        let available_plain = tehai[tile_id].saturating_sub(available_aka);

        let positions: Vec<usize> = tiles
            .iter()
            .enumerate()
            .filter(|&(_, &tile)| tile.deaka().as_usize() == tile_id)
            .map(|(pos, _)| pos)
            .collect();
        debug_assert_eq!(positions.len(), needed as usize);

        let requested_akas = positions.iter().filter(|&&pos| tiles[pos].is_aka()).count() as u8;
        let mut use_akas = requested_akas.min(available_aka);
        if needed - use_akas > available_plain {
            // Not enough plain copies in hand: some requested-plain slot must
            // become the aka copy instead.
            use_akas = needed - available_plain;
        }
        debug_assert!(use_akas <= available_aka);

        let mut is_aka = vec![false; positions.len()];
        let mut budget = use_akas;
        // Keep aka identity for slots that asked for it first.
        for (slot, &pos) in positions.iter().enumerate() {
            if budget > 0 && tiles[pos].is_aka() {
                is_aka[slot] = true;
                budget -= 1;
            }
        }
        // Then promote plain slots when only the red copy is left.
        for (slot, &pos) in positions.iter().enumerate() {
            if budget == 0 {
                break;
            }
            if !is_aka[slot] && !tiles[pos].is_aka() {
                is_aka[slot] = true;
                budget -= 1;
            }
        }
        if budget != 0 {
            bail!(
                "cannot resolve aka identity of {deaka} (need {needed}, hand: {})",
                hand(),
            );
        }

        for (slot, &pos) in positions.iter().enumerate() {
            tiles[pos] = if is_aka[slot] {
                deaka.akaize()
            } else {
                deaka
            };
        }
    }

    Ok(())
}

/// Canonicalize the tile identities of an action response so that the event
/// written to the game log (and broadcast to every player) references the
/// actual physical tiles held by the actor.
///
/// Only naki actions are touched; `dahai` is handled by the fallback logic in
/// `get_reaction`, and events without tile payloads are returned unchanged.
fn canonicalize_event(event: Event, state: &PlayerState) -> Result<Event> {
    Ok(match event {
        Event::Chi {
            actor,
            target,
            pai,
            mut consumed,
        } => {
            canonicalize_hand_tiles(&mut consumed, state)
                .context("invalid chi response: consumed tiles do not match the authoritative hand")?;
            Event::Chi {
                actor,
                target,
                pai,
                consumed,
            }
        }
        Event::Pon {
            actor,
            target,
            pai,
            mut consumed,
        } => {
            canonicalize_hand_tiles(&mut consumed, state)
                .context("invalid pon response: consumed tiles do not match the authoritative hand")?;
            Event::Pon {
                actor,
                target,
                pai,
                consumed,
            }
        }
        Event::Daiminkan {
            actor,
            target,
            pai,
            mut consumed,
        } => {
            canonicalize_hand_tiles(&mut consumed, state).context(
                "invalid daiminkan response: consumed tiles do not match the authoritative hand",
            )?;
            Event::Daiminkan {
                actor,
                target,
                pai,
                consumed,
            }
        }
        Event::Ankan { actor, mut consumed } => {
            canonicalize_hand_tiles(&mut consumed, state)
                .context("invalid ankan response: consumed tiles do not match the authoritative hand")?;
            Event::Ankan { actor, consumed }
        }
        Event::Kakan {
            actor,
            pai,
            mut consumed,
        } => {
            // `pai` is the tile taken from hand to complete the kan.
            let mut pai_slice = [pai];
            canonicalize_hand_tiles(&mut pai_slice, state)
                .context("invalid kakan response: pai does not match the authoritative hand")?;
            let pai = pai_slice[0];
            // `consumed` describes the already-melded pon set, which is no
            // longer part of the hand. Restore its aka identities from the
            // recorded fuuro set instead.
            if let Some(pon_set) = state.own_pon_set_of(pai) {
                consumed = pon_set;
            } else {
                log::warn!(
                    "rinshan agent: kakan {pai} has no matching pon fuuro set; keeping consumed {consumed:?}",
                );
            }
            Event::Kakan {
                actor,
                pai,
                consumed,
            }
        }
        other => other,
    })
}

pub struct RinshanBatchAgent {
    engine: PyObject,
    name: String,
    player_ids: Vec<u8>,

    /// Per-player mjai event log (from that player's PoV), stored as
    /// pre-serialised JSON strings so we can pass a single JSON array
    /// to Python instead of building PyDict objects per event.
    /// Index matches `player_ids`.
    logs: Vec<Vec<String>>,

    /// Per-slot progression token history (public info, reset per kyoku).
    progressions: Vec<Vec<u32>>,

    /// Per-slot meld token lists for all 4 seats, in declaration order.
    melds_by_seat: Vec<[Vec<Vec<u32>>; 4]>,

    /// Encoded model inputs for the pending decision of each slot (token protocol).
    encodings: Vec<Option<rt::EncodedDecision>>,

    /// Chosen action token per slot (token protocol).
    chosen_tokens: Vec<Option<u32>>,

    /// Whether the Python engine implements the token-only protocol.
    use_token_protocol: bool,

    /// Track how many arena-log events each slot has already serialised,
    /// so we only process the *new* suffix on each set_scene call.
    log_cursor: Vec<usize>,

    /// Pending decisions collected during set_scene, consumed in get_reaction.
    /// None means no decision needed for this slot.
    pending: Vec<Option<json::Value>>,

    /// Cached responses from the last batch call.
    /// Indexed by position in player_ids.
    responses: Vec<Option<json::Value>>,

    /// Whether get_reaction has already run the batch for this round.
    evaluated: bool,

    /// Process-wide unique id of this agent instance, used as the namespace
    /// prefix of `game_key`.
    agent_id: u64,

    /// Monotonically increasing counter, incremented on each new game batch
    /// (`start_game` with index 0). Used to make game_key unique across
    /// different games played by this agent.
    game_counter: u64,
}

impl RinshanBatchAgent {
    pub fn new(engine: PyObject, player_ids: &[u8]) -> Result<Self> {
        let name = Python::with_gil(|py| {
            engine
                .bind_borrowed(py)
                .getattr("name")?
                .extract::<String>()
        })?;

        let size = player_ids.len();
        let agent_id = NEXT_RINSHAN_AGENT_ID.fetch_add(1, Ordering::Relaxed);
        let use_token_protocol = Python::with_gil(|py| {
            engine
                .bind_borrowed(py)
                .hasattr("react_batch_tokens")
                .unwrap_or(false)
        });
        Ok(Self {
            engine,
            name,
            player_ids: player_ids.to_vec(),
            logs: vec![vec![]; size],
            progressions: vec![Vec::new(); size],
            melds_by_seat: vec![std::array::from_fn(|_| Vec::new()); size],
            encodings: vec![None; size],
            chosen_tokens: vec![None; size],
            use_token_protocol,
            log_cursor: vec![0; size],
            pending: vec![None; size],
            responses: vec![None; size],
            evaluated: false,
            agent_id,
            game_counter: 0,
        })
    }

    /// Stable per-game-slot key handed to Python. Python uses it as the key of
    /// its per-game state caches, so it must be unique across agents and games
    /// and must stay constant for the whole game (across kyoku and reach).
    fn game_key(&self, index: usize) -> String {
        format!("rust:{}:g{}:i{}", self.agent_id, self.game_counter, index)
    }

    /// Incrementally append new events from `log[cursor..]` to the per-player
    /// pre-serialised log. Only processes the *new* suffix since the last call,
    /// avoiding O(full-history) work on every decision step.
    fn push_event(&mut self, index: usize, log: &[EventExt]) {
        let seat = self.player_ids[index] as usize;
        let cursor = self.log_cursor[index];

        for ext in &log[cursor..] {
            let ev = &ext.event;
            let json_str: Option<String> = (|| -> Option<String> { match ev {
                // Hide opponent tsumo pai.
                Event::Tsumo { actor, .. } if *actor as usize != seat => {
                    let mut v = json::to_value(ev).ok()?;
                    if let Some(o) = v.as_object_mut() {
                        o.insert("pai".to_owned(), json::Value::String("?".to_owned()));
                    }
                    json::to_string(&v).ok()
                }
                // StartKyoku — hide other players' tehais, translate tile names.
                Event::StartKyoku {
                    bakaze,
                    dora_marker,
                    kyoku,
                    honba,
                    kyotaku,
                    oya,
                    scores,
                    tehais,
                } => {
                    let masked_tehais: Vec<json::Value> = tehais
                        .iter()
                        .enumerate()
                        .map(|(i, hand)| {
                            if i == seat {
                                let tiles: Vec<json::Value> = hand
                                    .iter()
                                    .map(|t| {
                                        json::Value::String(
                                            libriichi_tile_to_rinshan(&t.to_string()).to_owned(),
                                        )
                                    })
                                    .collect();
                                json::Value::Array(tiles)
                            } else {
                                json::Value::Array(
                                    (0..13)
                                        .map(|_| json::Value::String("?".to_owned()))
                                        .collect(),
                                )
                            }
                        })
                        .collect();
                    let mut m = json::Map::new();
                    m.insert("type".into(), "start_kyoku".into());
                    m.insert(
                        "bakaze".into(),
                        json::Value::String(
                            libriichi_tile_to_rinshan(&bakaze.to_string()).to_owned(),
                        ),
                    );
                    m.insert(
                        "dora_marker".into(),
                        json::Value::String(
                            libriichi_tile_to_rinshan(&dora_marker.to_string()).to_owned(),
                        ),
                    );
                    m.insert("kyoku".into(), json::Value::Number((*kyoku).into()));
                    m.insert("honba".into(), json::Value::Number((*honba).into()));
                    m.insert("kyotaku".into(), json::Value::Number((*kyotaku).into()));
                    m.insert("oya".into(), json::Value::Number((*oya).into()));
                    m.insert(
                        "scores".into(),
                        json::Value::Array(
                            scores.iter().map(|&s| json::Value::Number(s.into())).collect(),
                        ),
                    );
                    m.insert("tehais".into(), json::Value::Array(masked_tehais));
                    json::to_string(&json::Value::Object(m)).ok()
                }
                _ => {
                    let mut v = json::to_value(ev).ok()?;
                    translate_tiles_to_rinshan(&mut v);
                    json::to_string(&v).ok()
                }
            }})();
            // Track public token history (progression + melds) for the encoder.
            if matches!(ev, Event::StartKyoku { .. }) {
                rt::reset_kyoku(&mut self.progressions[index], &mut self.melds_by_seat[index]);
            }
            if let Some(tok) = rt::progression_token(ev) {
                self.progressions[index].push(tok);
            }
            rt::track_melds(&mut self.melds_by_seat[index], ev);

            if let Some(s) = json_str {
                self.logs[index].push(s);
            }
        }
        self.log_cursor[index] = log.len();
    }

    /// Build the pending dict for turn_action (it's the player's own turn).
    fn build_turn_pending(state: &PlayerState, game_key: &str) -> json::Value {
        let cans = state.last_cans();
        let mut m = json::Map::new();
        m.insert("type".into(), "turn_action".into());
        m.insert(
            "in_riichi".into(),
            json::Value::Bool(state.self_riichi_accepted()),
        );
        m.insert("can_tsumo".into(), json::Value::Bool(cans.can_tsumo_agari));
        m.insert("can_riichi".into(), json::Value::Bool(cans.can_riichi));
        m.insert("can_ankan".into(), json::Value::Bool(cans.can_ankan));
        m.insert("can_kakan".into(), json::Value::Bool(cans.can_kakan));

        // Pass Rust-authoritative ankan/kakan tile lists so Python never needs
        // to rely on tracker.ankan_candidates() / tracker.kakan_candidates().
        if cans.can_ankan {
            let tiles: Vec<json::Value> = state
                .ankan_candidates()
                .iter()
                .map(|t| json::Value::String(libriichi_tile_to_rinshan(&t.to_string()).to_owned()))
                .collect();
            m.insert("ankan_candidates".into(), json::Value::Array(tiles));
        }
        if cans.can_kakan {
            let tiles: Vec<json::Value> = state
                .kakan_candidates()
                .iter()
                .map(|t| json::Value::String(libriichi_tile_to_rinshan(&t.to_string()).to_owned()))
                .collect();
            m.insert("kakan_candidates".into(), json::Value::Array(tiles));
        }
        m.insert(
            "can_ryukyoku".into(),
            json::Value::Bool(cans.can_ryukyoku),
        );

        // Quick-path 1: accepted riichi with no optional side action => forced tsumogiri.
        if state.self_riichi_accepted()
            && cans.can_discard
            && !cans.can_tsumo_agari
            && !cans.can_ankan
            && !cans.can_kakan
            && !cans.can_ryukyoku
        {
            if let Some(tile) = state.last_self_tsumo() {
                m.insert("forced_type".into(), json::Value::String("dahai".into()));
                m.insert(
                    "forced_pai".into(),
                    json::Value::String(libriichi_tile_to_rinshan(&tile.to_string()).to_owned()),
                );
                m.insert("forced_tsumogiri".into(), json::Value::Bool(true));
            }
        }

        // Quick-path 2: exactly one discard candidate and no competing optional action.
        if cans.can_discard
            && !cans.can_riichi
            && !cans.can_tsumo_agari
            && !cans.can_ankan
            && !cans.can_kakan
            && !cans.can_ryukyoku
        {
            let candidates = state.discard_candidates_aka();
            let mut only_idx = None;
            for (i, &ok) in candidates.iter().enumerate() {
                if !ok {
                    continue;
                }
                match only_idx.take() {
                    None => only_idx = Some(i),
                    Some(_) => {
                        only_idx = Some(usize::MAX);
                        break;
                    }
                }
            }
            if let Some(i) = only_idx.filter(|&i| i != usize::MAX) {
                let pai = match i as u8 {
                    0..=33 => must_tile!(i),
                    34 => must_tile!(34_u8),
                    35 => must_tile!(35_u8),
                    36 => must_tile!(36_u8),
                    _ => unreachable!(),
                };
                let tsumogiri = state.last_self_tsumo().is_some_and(|t| t == pai);
                m.insert("forced_type".into(), json::Value::String("dahai".into()));
                m.insert(
                    "forced_pai".into(),
                    json::Value::String(libriichi_tile_to_rinshan(&pai.to_string()).to_owned()),
                );
                m.insert("forced_tsumogiri".into(), json::Value::Bool(tsumogiri));
            }
        }

        // Pass Rust's authoritative discard candidates to Python so it never
        // selects a tile that is not actually in the Rust-side tehai.
        // Encodes each legal tile as its rinshan mjai string, e.g. "3m", "0p".
        //
        // This is sent for every discardable turn, including after a reach
        // declaration / while in riichi: `discard_candidates_aka` already
        // applies the riichi rule (accepted => tsumogiri only, declared =>
        // keep/next shanten discards), and Python must not fall back to
        // enumerating its own hand (that is how an illegal discard such as "1s
        // not in Rust hand" used to be proposed).
        if cans.can_discard {
            let candidates = state.discard_candidates_aka();
            let valid: Vec<json::Value> = candidates
                .iter()
                .enumerate()
                .filter_map(|(i, &ok)| {
                    if !ok {
                        return None;
                    }
                    let tile = match i as u8 {
                        0..=33 => must_tile!(i),
                        34 => must_tile!(34_u8),
                        35 => must_tile!(35_u8),
                        36 => must_tile!(36_u8),
                        _ => return None,
                    };
                    Some(json::Value::String(
                        libriichi_tile_to_rinshan(&tile.to_string()).to_owned(),
                    ))
                })
                .collect();
            m.insert("valid_discards".into(), json::Value::Array(valid));
        }

        // Authoritative observation snapshot (see `insert_observation_snapshot`).
        insert_observation_snapshot(&mut m, state, state.last_self_tsumo());

        m.insert("_game_key".into(), json::Value::String(game_key.to_owned()));
        json::Value::Object(m)
    }

    /// Build the pending dict for naki_or_pass (responding to another player).
    fn build_naki_pending(state: &PlayerState, game_key: &str) -> json::Value {
        let cans = state.last_cans();
        let tile_str = state
            .last_kawa_tile()
            .map(|t| libriichi_tile_to_rinshan(&t.to_string()).to_owned())
            .unwrap_or_else(|| "?".to_owned());
        let discarder = cans.target_actor;

        let mut m = json::Map::new();
        m.insert("type".into(), "naki_or_pass".into());
        m.insert("can_ron".into(), json::Value::Bool(cans.can_ron_agari));
        m.insert("can_pon".into(), json::Value::Bool(cans.can_pon));
        m.insert(
            "can_daiminkan".into(),
            json::Value::Bool(cans.can_daiminkan),
        );
        m.insert(
            "can_chi_low".into(),
            json::Value::Bool(cans.can_chi_low),
        );
        m.insert(
            "can_chi_mid".into(),
            json::Value::Bool(cans.can_chi_mid),
        );
        m.insert(
            "can_chi_high".into(),
            json::Value::Bool(cans.can_chi_high),
        );
        m.insert("discarder".into(), json::Value::Number(discarder.into()));
        m.insert("tile".into(), json::Value::String(tile_str));

        // Authoritative observation snapshot (see `insert_observation_snapshot`).
        // The player is responding to another player's discard, so there is no
        // fresh self draw to report.
        insert_observation_snapshot(&mut m, state, None);

        m.insert("_game_key".into(), json::Value::String(game_key.to_owned()));
        json::Value::Object(m)
    }

    /// Run the Python batch inference for all pending slots.
    ///
    /// Protocol: call `react_batch_requests_json(items_json)` where
    /// `items_json` is a single JSON string encoding a list of
    /// `[seat, events_json_str, pending_json_str]` triples.
    /// Python returns a JSON string encoding a list of response dicts.
    /// This avoids per-event PyDict construction and per-response json.dumps.
    fn evaluate(&mut self) -> Result<()> {
        if self.use_token_protocol {
            return self.evaluate_tokens();
        }

        // Collect all slots that have a pending decision.
        let batch: Vec<(usize, &Vec<String>, &json::Value)> = self
            .pending
            .iter()
            .enumerate()
            .filter_map(|(i, p)| p.as_ref().map(|pv| (i, &self.logs[i], pv)))
            .collect();

        if batch.is_empty() {
            return Ok(());
        }

        // Serialise the entire batch as a single JSON string:
        // [[seat, "[...events json...]", "{...pending json...}"], ...]
        // Using pre-serialised event strings avoids re-serialising each event.
        let batch_json: String = {
            let mut arr = String::with_capacity(4096);
            arr.push('[');
            for (k, (i, events, pending)) in batch.iter().enumerate() {
                if k > 0 { arr.push(','); }
                let seat = self.player_ids[*i] as u8;
                let events_json = format!("[{}]", events.join(","));
                let pending_json = json::to_string(pending)
                    .with_context(|| format!("cannot serialize pending decision for seat {seat}"))?;
                // Encode events_json and pending_json as JSON strings (escaped).
                let events_json_escaped = json::to_string(&events_json)
                    .with_context(|| format!("cannot escape event log for seat {seat}"))?;
                let pending_json_escaped = json::to_string(&pending_json)
                    .with_context(|| format!("cannot escape pending decision for seat {seat}"))?;
                arr.push_str(&format!(
                    "[{},{},{}]",
                    seat, events_json_escaped, pending_json_escaped
                ));
            }
            arr.push(']');
            arr
        };

        let responses_json: String = Python::with_gil(|py| -> Result<String> {
            let engine = self.engine.bind_borrowed(py);
            if engine.hasattr(intern!(py, "react_batch_requests_json"))? {
                // Fast path: one JSON string in, one JSON string out. Any
                // exception raised here is a real engine error and must
                // propagate (it used to be silently retried through the slow
                // path, hiding malformed responses).
                engine
                    .call_method1(intern!(py, "react_batch_requests_json"), (&batch_json,))
                    .context(
                        "react_batch_requests_json raised: Python engine failed to answer the batch",
                    )?
                    .extract::<String>()
                    .context("react_batch_requests_json did not return a JSON string")
            } else {
                // Compatibility path for engines without the JSON-string API.
                let requests = PyList::empty(py);
                for (i, events, pending) in &batch {
                    let seat = self.player_ids[*i] as i64;
                    let py_events = PyList::empty(py);
                    let json_mod = py.import("json")?;
                    for ev_str in *events {
                        let d = json_mod.call_method1(intern!(py, "loads"), (ev_str.as_str(),))?;
                        py_events.append(d)?;
                    }
                    let py_pending = json_value_to_py_dict(py, pending)?;
                    let tup = PyTuple::new(py, [
                        seat.into_pyobject(py)?.into_any().unbind(),
                        py_events.into_any().unbind(),
                        py_pending.into_any().unbind(),
                    ])?;
                    requests.append(tup)?;
                }
                let res = engine
                    .call_method1(intern!(py, "react_batch_requests"), (requests,))
                    .context("react_batch_requests raised: Python engine failed to answer the batch")?;
                let json_mod = py.import("json")?;
                json_mod
                    .call_method1(intern!(py, "dumps"), (res,))?
                    .extract::<String>()
                    .context("react_batch_requests did not serialize to a JSON string")
            }
        })?;

        let raw_responses: Vec<json::Value> =
            json::from_str(&responses_json).with_context(|| {
                format!(
                    "malformed batch response from Python ({} bytes): {}",
                    responses_json.len(),
                    response_snippet(&responses_json),
                )
            })?;
        ensure!(
            raw_responses.len() == batch.len(),
            "response count mismatch: Python returned {} responses for {} pending decisions",
            raw_responses.len(),
            batch.len(),
        );

        // Store responses back by original index.
        for ((i, _, _), resp) in batch.iter().zip(raw_responses.into_iter()) {
            self.responses[*i] = Some(resp);
        }

        Ok(())
    }

    /// Rust-native token protocol: send encoded token arrays to Python, which
    /// only runs the model forward and returns candidate indices.
    ///
    /// Safety: the payload layout must match `RinshanTorchAgent.react_batch_tokens`
    /// (tokens i32xSEQ_LEN, cand_mask u8x32, pad_mask u8xSEQ_LEN,
    ///  belief i32xBELIEF_LEN, belief_mask u8xBELIEF_LEN, candidates i32xn).
    fn evaluate_tokens(&mut self) -> Result<()> {
        let batch: Vec<(usize, rt::EncodedDecision)> = self
            .encodings
            .iter()
            .enumerate()
            .filter_map(|(i, enc)| enc.clone().map(|e| (i, e)))
            .collect();
        if batch.is_empty() {
            return Ok(());
        }

        let mut header = String::with_capacity(batch.len() * 32);
        header.push('[');
        let mut payload: Vec<u8> = Vec::with_capacity(
            batch.len() * (rt::SEQ_LEN * 4 + rt::BELIEF_LEN * 4 + rt::MAX_CANDIDATES_LEN * 8),
        );
        for (k, (i, enc)) in batch.iter().enumerate() {
            if k > 0 {
                header.push(',');
            }
            header.push_str(&format!(
                "{{\"seat\":{},\"n_cands\":{}}}",
                self.player_ids[*i],
                enc.candidates.len()
            ));
            for tok in &enc.tokens {
                payload.extend_from_slice(&(*tok as i32).to_le_bytes());
            }
            payload.extend_from_slice(&enc.candidate_mask);
            payload.extend_from_slice(&enc.pad_mask);
            for tok in &enc.belief_tokens {
                payload.extend_from_slice(&(*tok as i32).to_le_bytes());
            }
            payload.extend_from_slice(&enc.belief_pad_mask);
            for tok in &enc.candidates {
                payload.extend_from_slice(&(*tok as i32).to_le_bytes());
            }
        }
        header.push(']');

        let result_json: String = Python::with_gil(|py| -> Result<String> {
            let engine = self.engine.bind_borrowed(py);
            let py_bytes = PyBytes::new(py, &payload);
            engine
                .call_method1(
                    intern!(py, "react_batch_tokens"),
                    (py_bytes, header.as_str()),
                )
                .context("react_batch_tokens raised: Python token engine failed to answer the batch")?
                .extract::<String>()
                .context("react_batch_tokens did not return a JSON string")
        })?;

        let indices: Vec<usize> = json::from_str(&result_json).with_context(|| {
            format!(
                "malformed token-protocol response from Python ({} bytes): {}",
                result_json.len(),
                response_snippet(&result_json),
            )
        })?;
        ensure!(
            indices.len() == batch.len(),
            "token response count mismatch: Python returned {} indices for {} pending decisions",
            indices.len(),
            batch.len(),
        );
        for ((i, enc), idx) in batch.into_iter().zip(indices.into_iter()) {
            let tok = *enc.candidates.get(idx).with_context(|| {
                format!(
                    "token engine returned out-of-range action index {idx} (n={}) for seat {}",
                    enc.candidates.len(),
                    self.player_ids[i],
                )
            })?;
            self.chosen_tokens[i] = Some(tok);
        }
        Ok(())
    }
}

/// Convert a `serde_json::Value` into a Python `dict` (shallow, recursive).
fn json_value_to_py_dict<'py>(
    py: Python<'py>,
    value: &json::Value,
) -> Result<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    if let json::Value::Object(map) = value {
        for (k, v) in map {
            let py_v = json_value_to_pyobject(py, v)?;
            dict.set_item(k, py_v)?;
        }
    }
    Ok(dict)
}

fn json_value_to_pyobject<'py>(
    py: Python<'py>,
    value: &json::Value,
) -> Result<Bound<'py, PyAny>> {
    Ok(match value {
        json::Value::Null => py.None().into_bound(py),
        json::Value::Bool(b) => {
            let py_bool = b.into_pyobject(py)?;
            <pyo3::Bound<'_, pyo3::types::PyBool> as Clone>::clone(&py_bool).into_any()
        }
        json::Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                i.into_pyobject(py)?.into_any()
            } else if let Some(f) = n.as_f64() {
                f.into_pyobject(py)?.into_any()
            } else {
                n.to_string().into_pyobject(py)?.into_any()
            }
        }
        json::Value::String(s) => s.as_str().into_pyobject(py)?.into_any(),
        json::Value::Array(arr) => {
            let list = PyList::empty(py);
            for item in arr {
                list.append(json_value_to_pyobject(py, item)?)?;
            }
            list.into_any()
        }
        json::Value::Object(_) => json_value_to_py_dict(py, value)?.into_any(),
    })
}

/// Convert a mjai action dict (from Python) to an `EventExt`.
/// Python returns Rinshan tile names (1z-7z, 0m/0p/0s), translate back to
/// libriichi names (E/S/W/N/P/F/C, 5mr/5pr/5sr) before deserialising.
///
/// A malformed response is an error, not an implicit `Event::None`: silently
/// turning it into "no action" used to make the arena draw a tile instead of
/// the expected discard ("consecutive tsumo" corruption). `{"type": "pass"}`
/// is the only special case: mjai has no pass event (a pass is encoded as the
/// absence of an action), so it is mapped to `Event::None` explicitly.
fn py_dict_to_event(resp: &json::Value, player_id: u8) -> Result<EventExt> {
    match resp.get("type").and_then(json::Value::as_str) {
        Some("pass" | "none") => return Ok(EventExt::no_meta(Event::None)),
        Some(_) => (),
        None => bail!(
            "malformed action response from Python for seat {player_id}: missing \"type\" field, raw response: {resp}"
        ),
    }

    let mut v = resp.clone();
    translate_tiles_to_libriichi(&mut v);
    let event: Event = json::from_value(v).with_context(|| {
        format!("malformed action response from Python for seat {player_id}: {resp}")
    })?;
    Ok(EventExt::no_meta(event))
}

// ─── BatchAgent impl ─────────────────────────────────────────────────────────

impl BatchAgent for RinshanBatchAgent {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn set_scene(
        &mut self,
        index: usize,
        log: &[EventExt],
        state: &PlayerState,
        _invisible_state: Option<InvisibleState>,
    ) -> Result<()> {
        self.evaluated = false;
        self.responses[index] = None;
        self.encodings[index] = None;
        self.chosen_tokens[index] = None;

        // Rebuild this player's PoV log.
        self.push_event(index, log);

        if !state.last_cans().can_act() {
            self.pending[index] = None;
            return Ok(());
        }

        // game_key: stable per-slot identifier (agent id + game counter +
        // slot index; no kyoku/honba) so that the Python-side state cache
        // survives across kyoku transitions while staying unique across agent
        // instances and parallel games.
        let game_key = self.game_key(index);

        let cans = state.last_cans();
        let pending = if cans.can_discard
            || cans.can_riichi
            || cans.can_tsumo_agari
            || cans.can_ankan
            || cans.can_kakan
            || cans.can_ryukyoku
        {
            // Player's own turn.
            Self::build_turn_pending(state, &game_key)
        } else {
            // Responding to another player's discard.
            Self::build_naki_pending(state, &game_key)
        };

        self.pending[index] = Some(pending);

        if self.use_token_protocol {
            let turn = cans.can_discard
                || cans.can_riichi
                || cans.can_tsumo_agari
                || cans.can_ankan
                || cans.can_kakan
                || cans.can_ryukyoku;
            let candidates = if turn {
                rt::turn_candidates(state)
            } else {
                rt::naki_candidates(state)
            };
            // 单候选直接由 Rust 决定，不打扰 Python（立直后强制摸切、唯一可打牌等
            // 场景占实战决策的很大比例；旧 Python 路径同样有 forced fast-path）。
            if candidates.len() == 1 {
                self.chosen_tokens[index] = Some(candidates[0]);
            } else {
                self.encodings[index] = Some(rt::encode_candidates(
                    state,
                    &self.progressions[index],
                    &self.melds_by_seat[index],
                    &candidates,
                )?);
            }
        }

        Ok(())
    }

    fn get_reaction(
        &mut self,
        index: usize,
        _log: &[EventExt],
        state: &PlayerState,
        _invisible_state: Option<InvisibleState>,
    ) -> Result<EventExt> {
        if !self.evaluated {
            self.evaluate()?;
            self.evaluated = true;
        }

        let seat = self.player_ids[index];

        // Take the pending decision, but keep a copy of what was asked so that
        // `valid_discards` can be used as a trusted recovery set when the Rust
        // state has drifted.
        let pending = self.pending[index].take();
        let pending_type = pending
            .as_ref()
            .and_then(|p| p.get("type"))
            .and_then(json::Value::as_str)
            .unwrap_or("unknown")
            .to_owned();
        let pending_valid_discards: Vec<Tile> = pending
            .as_ref()
            .and_then(|p| p.get("valid_discards"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str())
                    .filter_map(|s| {
                        // valid_discards is in Rinshan format; convert to libriichi
                        // format first, then parse.
                        rinshan_tile_to_libriichi(s).parse::<Tile>().ok()
                    })
                    .collect()
            })
            .unwrap_or_default();

        let token = self.chosen_tokens[index].take();
        let response = self.responses[index].take();
        let response_desc = if let Some(tok) = token {
            format!("token:{tok}")
        } else if let Some(r) = &response {
            r.to_string()
        } else {
            bail!(
                "missing action response for seat {seat} (slot {index}, pending type \"{pending_type}\"): \
                 Python returned no response for this decision"
            );
        };

        let raw_event = if let Some(tok) = token {
            rt::token_to_event(state, tok).with_context(|| {
                format!("cannot convert action token {tok} to a mjai event for seat {seat}")
            })?
        } else {
            let resp = response
                .as_ref()
                .expect("checked above: response is present when token is absent");
            py_dict_to_event(resp, seat)?.event
        };
        // Rewrite the physical tile identities (aka vs plain) of naki actions
        // so the event written to the log matches the authoritative hand. This
        // is the Rust-side fix for the exported-mjson "5m vs 5mr" corruption.
        let event = canonicalize_event(raw_event, state)?;

        // A `pass`/`none` for the player's own turn is exactly the old silent
        // `Event::None` fallback that made the board draw a tile instead of the
        // expected discard ("consecutive tsumo"). Fail loudly instead.
        if pending_type == "turn_action" && matches!(&event, Event::None) {
            bail!(
                "malformed action response: seat {seat} returned pass/none for its own turn_action, \
                 but a legal discard/tsumo action is required; raw response: {response_desc}"
            );
        }

        // ── Dahai sanity-check ───────────────────────────────────────────────
        // Python can still propose a tile that is not a legal discard in the
        // current Rust state (model/hand drift, stale candidates under
        // parallel_games>1). Catch it and recover using the following priority:
        //   1. The same deaka tile the model chose, if it appears in the
        //      pending's valid_discards (state may have drifted but the tile was
        //      legal at request time → try it first).
        //   2. The first tile of the pending's valid_discards that is still
        //      legal in the current Rust state.
        //   3. tsumogiri the last drawn tile, if available.
        //   4. The first legally discardable tile according to current state.
        if let Event::Dahai { pai, .. } = &event {
            let pai = *pai;
            if !state.last_cans().can_discard {
                bail!(
                    "invalid discard candidate: seat {seat} returned dahai {pai} but it is not its turn \
                     (pending type \"{pending_type}\"); raw response: {response_desc}"
                );
            }
            let valid = state.discard_candidates_aka();
            if !valid[pai.as_usize()] {
                let hand = tiles_to_string(&state.tehai(), state.akas_in_hand());
                let reason = if pai.is_aka() && valid[pai.deaka().as_usize()] {
                    "the red five is not in hand"
                } else if !pai.is_aka() && valid[pai.deaka().as_usize()] {
                    "only the red five copy is in hand"
                } else {
                    "not in hand"
                };
                log::warn!(
                    "rinshan agent: invalid discard candidate: seat {seat} chose {pai} \
                     ({reason}; hand {hand}), attempting recovery (pending type \"{pending_type}\")",
                );
                // recovery 1: model's chosen tile (aka-normalized) from valid_discards
                if let Some(&vd_tile) = pending_valid_discards
                    .iter()
                    .find(|&&t| t.deaka() == pai.deaka() && valid[t.as_usize()])
                {
                    let tsumogiri = state.last_self_tsumo().is_some_and(|t| t == vd_tile);
                    log::warn!(
                        "rinshan agent: invalid discard candidate: recovered as {vd_tile} \
                         (aka identity fix, seat {seat})",
                    );
                    return Ok(EventExt::no_meta(Event::Dahai {
                        actor: seat,
                        pai: vd_tile,
                        tsumogiri,
                    }));
                }
                // recovery 2: first tile in valid_discards that is valid now
                if let Some(&vd_tile) = pending_valid_discards
                    .iter()
                    .find(|&&t| valid[t.as_usize()])
                {
                    let tsumogiri = state.last_self_tsumo().is_some_and(|t| t == vd_tile);
                    log::warn!(
                        "rinshan agent: invalid discard candidate: recovered with first \
                         pending valid_discard {vd_tile} (seat {seat})",
                    );
                    return Ok(EventExt::no_meta(Event::Dahai {
                        actor: seat,
                        pai: vd_tile,
                        tsumogiri,
                    }));
                }
                // recovery 3: tsumogiri
                if let Some(tsumo) = state.last_self_tsumo() {
                    log::warn!(
                        "rinshan agent: invalid discard candidate: recovered by tsumogiri \
                         {tsumo} (seat {seat})",
                    );
                    return Ok(EventExt::no_meta(Event::Dahai {
                        actor: seat,
                        pai: tsumo,
                        tsumogiri: true,
                    }));
                }
                // recovery 4: first valid tile in current Rust state
                if let Some(idx) = valid.iter().position(|&ok| ok) {
                    let fallback_pai = must_tile!(idx);
                    log::warn!(
                        "rinshan agent: invalid discard candidate: recovered with first legal \
                         tile {fallback_pai} (seat {seat})",
                    );
                    return Ok(EventExt::no_meta(Event::Dahai {
                        actor: seat,
                        pai: fallback_pai,
                        tsumogiri: false,
                    }));
                }
                bail!(
                    "invalid discard candidate: seat {seat} chose {pai} ({reason}) and no legal \
                     recovery exists (hand {hand}); raw response: {response_desc}"
                );
            }
        }

        Ok(EventExt::no_meta(event))
    }

    fn start_game(&mut self, index: usize) -> Result<()> {
        // Increment the per-agent game counter once per game batch (index==0);
        // per-slot uniqueness comes from `agent_id` + `index`.
        if index == 0 {
            self.game_counter += 1;
        }
        // Reset per-game state including the incremental cursor.
        self.logs[index].clear();
        self.log_cursor[index] = 0;
        self.pending[index] = None;
        self.responses[index] = None;
        self.encodings[index] = None;
        self.chosen_tokens[index] = None;
        self.progressions[index].clear();
        for seat in self.melds_by_seat[index].iter_mut() {
            seat.clear();
        }
        Ok(())
    }

    fn end_kyoku(&mut self, index: usize) -> Result<()> {
        // board.take_log() clears the Rust-side log at kyoku end, so the
        // next kyoku's log slice starts from 0 again. Reset the cursor here
        // so push_event doesn't try to slice into a shorter-than-cursor log.
        self.log_cursor[index] = 0;
        self.logs[index].clear();
        self.pending[index] = None;
        self.responses[index] = None;
        self.encodings[index] = None;
        self.chosen_tokens[index] = None;
        rt::reset_kyoku(&mut self.progressions[index], &mut self.melds_by_seat[index]);
        Ok(())
    }

    fn end_game(&mut self, _index: usize, _result: &GameResult) -> Result<()> {
        Ok(())
    }
}
