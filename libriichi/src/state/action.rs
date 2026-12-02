use super::PlayerState;
use crate::chi_type::ChiType;
use crate::hand::tiles_to_string;
use crate::mjai::Event;
use crate::tile::Tile;
use crate::{must_tile, tu8, tuz};

use anyhow::{Result, bail, ensure};
use pyo3::prelude::*;
use serde::Serialize;

#[pyclass]
#[derive(Debug, Default, Clone, Copy, Serialize)]
pub struct ActionCandidate {
    #[pyo3(get)]
    pub can_discard: bool,
    #[pyo3(get)]
    pub can_chi_low: bool,
    #[pyo3(get)]
    pub can_chi_mid: bool,
    #[pyo3(get)]
    pub can_chi_high: bool,
    #[pyo3(get)]
    pub can_pon: bool,
    #[pyo3(get)]
    pub can_daiminkan: bool,
    #[pyo3(get)]
    pub can_kakan: bool,
    #[pyo3(get)]
    pub can_ankan: bool,
    #[pyo3(get)]
    pub can_riichi: bool,
    #[pyo3(get)]
    pub can_tsumo_agari: bool,
    #[pyo3(get)]
    pub can_ron_agari: bool,
    #[pyo3(get)]
    pub can_ryukyoku: bool,

    #[pyo3(get)]
    pub target_actor: u8,
}

#[pymethods]
impl ActionCandidate {
    #[getter]
    #[inline]
    #[must_use]
    pub const fn can_chi(&self) -> bool {
        self.can_chi_low || self.can_chi_mid || self.can_chi_high
    }

    #[getter]
    #[inline]
    #[must_use]
    pub const fn can_kan(&self) -> bool {
        self.can_daiminkan || self.can_kakan || self.can_ankan
    }

    #[getter]
    #[inline]
    #[must_use]
    pub const fn can_agari(&self) -> bool {
        self.can_tsumo_agari || self.can_ron_agari
    }

    #[getter]
    #[inline]
    #[must_use]
    pub const fn can_pass(&self) -> bool {
        self.can_chi() || self.can_pon || self.can_daiminkan || self.can_ron_agari
    }

    #[getter]
    #[inline]
    #[must_use]
    pub const fn can_act(&self) -> bool {
        self.can_discard
            || self.can_chi()
            || self.can_pon
            || self.can_kan()
            || self.can_riichi
            || self.can_agari()
            || self.can_ryukyoku
    }

    fn __repr__(&self) -> String {
        format!("{self:?}")
    }
}

impl PlayerState {
    /// Check if `action` is a valid reaction to the current state.
    pub fn validate_reaction(&self, action: &Event) -> Result<()> {
        let cans = self.last_cans;

        match action {
            Event::Ryukyoku { .. } => {
                ensure!(cans.can_ryukyoku, "cannot ryukyoku");
                return Ok(());
            }
            Event::None => {
                return Ok(());
            }
            _ => (),
        };

        if let Some(actor) = action.actor() {
            ensure!(
                actor == self.player_id,
                "actor is {actor}, not self ({})",
                self.player_id,
            );
        } else {
            bail!("action does not have actor and is not ryukyoku");
        }

        match *action {
            Event::Dahai { pai, tsumogiri, .. } => {
                ensure!(cans.can_discard, "cannot discard");
                self.ensure_tiles_in_hand(&[pai])?;
                if tsumogiri {
                    if let Some(tile) = self.last_self_tsumo {
                        ensure!(tile == pai, "cannot tsumogiri");
                    } else {
                        bail!("tsumogiri but the player has not dealt any tile yet");
                    }
                }
            }

            Event::Reach { .. } => {
                ensure!(cans.can_riichi, "cannot riichi");
            }

            Event::Chi {
                actor,
                target,
                pai,
                consumed,
            } => {
                ensure!((target + 1) % 4 == actor, "chi from non-kamicha");
                ensure!(
                    self.fuuro_overview[0].len() < self.fuuro_overview[0].capacity(),
                    "rule violation: fuuro overflow (already {} fuuro sets)",
                    self.fuuro_overview[0].len()
                );
                ensure!(
                    matches!(self.last_kawa_tile, Some(tile) if tile == pai),
                    "chi target is not the last kawa tile",
                );
                self.ensure_tiles_in_hand_exact(&consumed)?;

                match ChiType::new(consumed, pai) {
                    ChiType::Low => ensure!(cans.can_chi_low, "cannot chi low"),
                    ChiType::Mid => ensure!(cans.can_chi_mid, "cannot chi mid"),
                    ChiType::High => ensure!(cans.can_chi_high, "cannot chi high"),
                }
            }
            Event::Pon {
                actor,
                target,
                pai,
                consumed,
            } => {
                ensure!(target != actor, "pon from itself");
                ensure!(
                    matches!(self.last_kawa_tile, Some(tile) if tile == pai),
                    "pon target is not the last kawa tile",
                );
                ensure!(cans.can_pon, "cannot pon");
                ensure!(
                    self.fuuro_overview[0].len() < self.fuuro_overview[0].capacity(),
                    "rule violation: fuuro overflow (already {} fuuro sets)",
                    self.fuuro_overview[0].len()
                );
                self.ensure_tiles_in_hand_exact(&consumed)?;
            }

            Event::Daiminkan {
                actor,
                target,
                pai,
                consumed,
            } => {
                ensure!(target != actor, "daiminkan from itself");
                ensure!(
                    matches!(self.last_kawa_tile, Some(tile) if tile == pai),
                    "daiminkan target is not the last kawa tile",
                );
                ensure!(cans.can_daiminkan, "cannot daiminkan");
                ensure!(
                    self.fuuro_overview[0].len() < self.fuuro_overview[0].capacity(),
                    "rule violation: fuuro overflow (already {} fuuro sets)",
                    self.fuuro_overview[0].len()
                );
                self.ensure_tiles_in_hand_exact(&consumed)?;
            }
            Event::Kakan { pai, .. } => {
                ensure!(cans.can_kakan, "cannot kakan");
                ensure!(
                    self.kakan_candidates.contains(&pai.deaka()),
                    "cannot kakan {pai}",
                );
                self.ensure_tiles_in_hand_exact(&[pai])?;
            }
            Event::Ankan { consumed, .. } => {
                ensure!(cans.can_ankan, "cannot ankan");
                let tile = consumed[0].deaka();
                ensure!(self.ankan_candidates.contains(&tile), "cannot ankan {tile}");
                self.ensure_tiles_in_hand_exact(&consumed)?;
            }

            Event::Hora { target, .. } => {
                if target == self.player_id {
                    ensure!(cans.can_tsumo_agari, "cannot tsumo agari");
                } else {
                    ensure!(cans.can_ron_agari, "cannot ron agari");
                }
            }

            Event::None => return Ok(()),

            _ => bail!("unexpected action {action:?}"),
        };

        Ok(())
    }

    fn ensure_tiles_in_hand(&self, tiles: &[Tile]) -> Result<()> {
        for &tile in tiles {
            ensure!(
                self.tehai[tile.deaka().as_usize()] > 0,
                "{tile} is not in hand",
            );
            if tile.is_aka() {
                ensure!(
                    self.akas_in_hand[tile.as_usize() - tuz!(5mr)],
                    "{tile} is not in hand",
                );
            }
        }
        Ok(())
    }

    /// Exact physical-tile check for tiles that must all be consumed from the
    /// player's own hand (chi/pon/daiminkan consumed, ankan consumed, kakan pai).
    ///
    /// In addition to the deaka count check done by [`Self::ensure_tiles_in_hand`],
    /// this checks that the requested number of plain and aka copies of each tile
    /// is actually present in the hand. For example, an ankan request of four
    /// plain `5m` fails when the hand holds three plain `5m` plus `5mr`, because
    /// the red five has to appear in the consumed list.
    ///
    /// This is stricter than [`Self::ensure_tiles_in_hand`] and is deliberately
    /// not used for `dahai`, where aka identity is handled by the agent layer.
    fn ensure_tiles_in_hand_exact(&self, tiles: &[Tile]) -> Result<()> {
        let mut need = [0_u8; 34];
        let mut need_akas = [0_u8; 3];
        for &tile in tiles {
            need[tile.deaka().as_usize()] += 1;
            match tile.as_u8() {
                tu8!(5mr) => need_akas[0] += 1,
                tu8!(5pr) => need_akas[1] += 1,
                tu8!(5sr) => need_akas[2] += 1,
                _ => (),
            }
        }

        let hand = || tiles_to_string(&self.tehai, self.akas_in_hand);

        for (tile_id, &needed) in need.iter().enumerate() {
            if needed == 0 {
                continue;
            }
            let tile = must_tile!(tile_id);
            ensure!(
                self.tehai[tile_id] >= needed,
                "{tile} count mismatch: need {needed}, have {} (hand: {})",
                self.tehai[tile_id],
                hand(),
            );
        }

        for (aka_idx, &tile_id) in [tuz!(5m), tuz!(5p), tuz!(5s)].iter().enumerate() {
            if need[tile_id] == 0 {
                continue;
            }
            let tile = must_tile!(tile_id);
            let requested_akas = need_akas[aka_idx];
            ensure!(
                requested_akas <= 1,
                "duplicated aka {tile} in action (hand: {})",
                hand(),
            );
            let available_aka = u8::from(self.akas_in_hand[aka_idx]);
            ensure!(
                requested_akas <= available_aka,
                "aka {tile} is not in hand (hand: {})",
                hand(),
            );
            let available_plain = self.tehai[tile_id].saturating_sub(available_aka);
            ensure!(
                need[tile_id] - requested_akas <= available_plain,
                "not enough plain {tile} in hand: need {}, have {available_plain} (hand: {})",
                need[tile_id] - requested_akas,
                hand(),
            );
        }

        Ok(())
    }

    /// Returns the physical tiles of the player's own pon set of `tile`, if any.
    ///
    /// Only 3-tile own fuuro sets whose tiles are all `tile` are considered, so
    /// chi sets are never matched. Used to restore the aka identity of a kakan's
    /// already-melded tiles (they are no longer part of the hand).
    pub(crate) fn own_pon_set_of(&self, tile: Tile) -> Option<[Tile; 3]> {
        self.fuuro_overview[0]
            .iter()
            .find(|set| set.len() == 3 && set.iter().all(|t| t.deaka() == tile.deaka()))
            .and_then(|set| <[Tile; 3]>::try_from(set.as_slice()).ok())
    }
}
