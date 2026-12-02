# Rinshan

*"Rinshan Kaihou. The winning tile from where you least expect it."*

Rinshan is a training framework for 4-player Japanese Riichi Mahjong AI, built around explicit incomplete-information modeling and a four-stage curriculum. It is a personal research project, not affiliated with any game platform or corporation.

This repository provides the model architecture, training pipeline, self-play engine, and data processing tools. It does **not** include training data or pretrained weights.

---

## Design

The central research question Rinshan addresses is: **how should a Mahjong AI reason under partial observability without oracle access?**

Most existing approaches either ignore the incomplete-information structure entirely (treating Mahjong as if all hands were visible) or handle it implicitly through large-scale behavioral cloning. Rinshan instead models uncertainty explicitly at inference time via a dedicated Belief Network, and uses a learned dense reward signal to make offline RL tractable.

### Belief Network

At every decision point, only a fraction of the game state is observable — the current player cannot see opponents' hand tiles. Rinshan addresses this with a Belief Network that runs alongside the policy: it takes all public information (discards, melds, riichi declarations, tile counts) and produces a probability distribution over each opponent's concealed hand tiles. This belief vector is injected into the policy encoder at every step, giving the policy a structured summary of what is unknown.

This is architecturally distinct from oracle distillation approaches, which train a full-information teacher and distill into a partial-information student. Rinshan's belief module operates entirely from observable information and is jointly trainable with the policy.

### Policy Transformer

The main policy network is a decoder-style Transformer following the LLaMA design (RoPE positional encoding, RMSNorm, SwiGLU activations, Grouped Query Attention). The input sequence encodes the full observable game history as discrete tokens: meta information (seat wind, round, scores), dora indicators, hand tiles, melds, and the progression of all players' discards and declarations. The belief vector from the Belief Network is concatenated as an additional context embedding.

The architecture scales across three presets:

| Preset | Hidden dim | Layers | Heads | Parameters |
|--------|-----------|--------|-------|------------|
| nano   | 256        | 4      | 4     | ~6.7M      |
| base   | 768        | 12     | 12    | ~81M       |
| large  | 1536       | 24     | 16    | ~500M      |

### Token Space and Action Candidates

The model vocabulary is **1612 tokens**, covering board state (tile, dora, wind/round/score
tokens), public progression events (draw/discard/chi/pon/kan/riichi/new-dora), and the
action tokens used for candidate scoring:

- **Discard**: 37 tokens (34 tile types + 3 aka-dora variants)
- **Chi**: 90 tokens (3 suits × 10 low positions × 3 forms)
- **Pon / Ankan / Kakan / Daiminkan**: 34 tokens each
- **Special**: Riichi, Tsumo agari, Ron agari, Ryuukyoku, Pass

Each decision point is a fixed 200-token sequence + a 32-slot candidate mask; the model
scores only the legal candidates. **The candidate list, tokenization, and game state are
produced by the Rust engine** (see below), so training and inference share one source of
truth.

### Output Head

The inference head is a Dueling Q/V architecture with per-candidate Q values. Action
selection samples from a Top-p distribution over legal candidates weighted by the model
logits (Q values, or the independent policy head when the checkpoint was trained with it);
a deterministic policy is exploitable once opponents model it. Stage 3 training adds a
separate candidate policy head so advantage-weighted behavioural cloning operates on
policy logits instead of Q values.

Auxiliary heads are trained jointly to predict: shanten number, tenpai probability,
deal-in risk per tile, and opponent tenpai state. These serve as auxiliary supervision and
as interpretable diagnostic signals.

### GRP: Game Result Predictor

Offline RL in Mahjong faces a sparse reward problem — terminal outcomes (rank, score) only
arrive at game end, hundreds of steps after most decisions. Rinshan trains a separate
LSTM-based Game Result Predictor (GRP) on annotated game records to predict the expected
terminal rank distribution from any mid-game state. The GRP output is used as a dense
per-step reward signal during Stage 3 training.

The GRP is a learned module, not a hand-crafted reward shaping function. Its predictions are
bounded to the human-data distribution, which is a known limitation for Stage 3 but a
deliberate trade-off against the complexity of reward engineering.

### Mahjong Engine (Rust arena / Python annotator)

Self-play and live play run in the **Rust engine** (`libriichi`, forked from Mortal):
authoritative state, full Tenhou Phoenix rules, seeded RNG, and the arena scheduler. Actions
selected by the model are validated and canonicalized in Rust before entering the log.

The data path is **Rust-first**: Rust maintains the authoritative `PlayerState`, builds the
legal candidate list, maintains the public progression/meld history, and encodes the exact
token tensors (main sequence + belief sequence) that the model consumes. Python only runs
the neural network forward pass (`rinshan/self_play/token_agent.py`). This removes the
old "Python replays a second game state and encodes it" architecture, which was the root
cause of the AI/Rust state desynchronization bug (model asks to discard a tile the Rust hand
does not contain) and made CPU cost scale with game length.

The Python engine (`rinshan/engine/`) remains for **offline annotation / analysis only**
(parsing human logs, computing auxiliary labels). It is not used in self-play.

---

## Training Pipeline

Rinshan uses a four-stage curriculum. Records are first converted to mjai-compatible JSON,
annotated into decision-point samples, and back-filled with GRP reward signals before
training begins.

**Stage 1 — Behavioral Cloning**
Supervised learning on high-level human game records. Trains a base policy that imitates
expert play. Convergence is fast and stable; this stage serves as initialization for all
subsequent stages.

**Stage 2 — Oracle Distillation**
A full-information teacher observes the complete game state; a partial-information student
learns to match the teacher's decisions given only observable information. When
full-information data is unavailable, the stage falls back to self-distillation using the
Stage 1 model as a soft teacher.

**Stage 3 — Offline IQL**
Implicit Q-Learning on the annotated dataset with GRP-derived dense rewards. The online
model is trained against an EMA target network. Conservative Q-Learning (CQL)
regularization prevents value overestimation on out-of-distribution actions. Behaviour
cloning / distillation / AWR terms are applied to a dedicated candidate policy head.

**Stage 4 — Online Self-Play**
Agents play against themselves and past checkpoints, updating from real game outcomes
rather than GRP estimates. A `League` pool of historical checkpoints is maintained to
prevent strategy collapse. Checkpoints are only promoted after passing an arena/behaviour
gate.

---

## Setup

```bash
git clone https://github.com/DaiShengSheng/Rinshan.git
cd Rinshan
pip install -e .

# Rust engine (libriichi fork): build + install the Python extension
cd libriichi
maturin build --release --out ../dist
pip install --force-reinstall --no-deps ../dist/libriichi-*.whl
```

Python 3.11 + PyTorch 2.x are required. CUDA is only needed for training/self-play; **data
annotation is CPU-only** and does not touch the GPU.

---

## Quick Start

This repository does not ship training data, checkpoints, or the internal tenhou log
collection/annotation tooling. Prepare annotated data in the `Annotation` JSONL format
consumed by `rinshan/data/dataset.py`, then:

```bash
# 1) Fill GRP rewards (after training a GRP)
python scripts/train_grp.py ...
python scripts/fill_grp_rewards.py ...

# 2) Train stages 1 → 4
python scripts/train_stage1.py --config configs/stage1_base.yaml
python scripts/train_stage2.py --config configs/stage2_base.yaml
python scripts/train_stage3.py --config configs/stage3_base.yaml
python scripts/train_stage4.py --config configs/stage4_base.yaml

# 3) Self-play (Rust token protocol by default: Rust state/encode, Python forward only)
python scripts/run_self_play.py --mode ai --ckpt checkpoints/stage2_best.pt \
    --n_games 4 --device cuda --greedy

# 4) Validate exported logs against the authoritative Rust state machine
python scripts/validate_selfplay_logs.py <log_dir>

# 5) Run unit tests
pytest -q
```

Tokenizer parity between the Rust encoder and the Python training encoder is covered by
`tests/test_rust_token_conformance.py` (skipped when the raw sample / debug API is absent).

---

## Roadmap

- [x] Stage 1: Behavioral Cloning framework + weight-transfer bug fixes
- [x] Stage 2: Oracle Distillation framework
- [x] Stage 3: Offline IQL framework (policy head + IQL target fixes; retraining pending)
- [x] Rust Mahjong Engine (full Tenhou rules, seeded RNG) + Rust token inference path
- [x] Python Mahjong Engine for offline annotation / analysis
- [x] Stage 4: Online Self-Play + League framework (runnable; retraining pending)
- [x] Evaluation tooling (self-play log validator, tokenizer conformance test, behaviour gate)
- [ ] Retrain on re-annotated data and establish a behavioural benchmark
- [ ] Inference server / live game interface

---

## Acknowledgements

[Mortal](https://github.com/Equim-chan/Mortal) and [Kanachan](https://github.com/Cryolite/kanachan) are the primary prior works this project builds on and differs from. The mjai event format is used as the internal game representation standard.

---

## License

The Rinshan Python package and training code are released under the MIT License;
see [LICENSE](LICENSE).

The bundled Rust engine `libriichi/` is a fork of Mortal's libriichi and retains its
upstream license terms (AGPL-3.0-or-later, as declared in `libriichi/Cargo.toml`).
