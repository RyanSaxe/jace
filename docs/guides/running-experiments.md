# Running experiments

Entry points run via `uv run python -m <module>`; scripts live in `scripts/`.
Pass `--help` to any command for full flags and defaults.

## 10-deck self-play lab

Train on the 10 built-in `elemental-world-v2` decks (no external data):

```sh
uv run python -m jace.train.ten_decks \
  --runs-dir ../jace-runs \
  --run-id lab-baseline \
  --updates 150 \
  --num-envs 32 \
  --collect-workers 8 \
  --eval-every 25
```

Outputs go to `<runs-dir>/<experiment>/<run-id>/`.

## Full-data 17Lands self-play

Train on cached 17Lands decks (`decks.pt`) with Flagship defaults (`modern`
`w384l6` backbone, `z_loss_coef=1e-4`, `stream_norm`, `focus_film`,
`minibatch_size=512`, `damped` schedule, `ema=0.996`, periodic `FDN` cross-set
eval, and atomic resume):

```sh
uv run python -m jace.train.full_data \
  --runs-dir ../jace-runs \
  --run-id tla-self-play \
  --decks-path ../jace-runs/data/decks.pt \
  --belief-stream \
  --collect-workers 8 \
  --eval-workers 8
```

Resume from `resume-state.pt` (weights, Adam, EMA, `SnapshotPool`):

```sh
uv run python -m jace.train.full_data \
  --runs-dir ../jace-runs \
  --run-id tla-self-play \
  --decks-path ../jace-runs/data/decks.pt \
  --updates 2500 \
  --resume
```

Pass `--init-checkpoint <path>` with a new `--run-id` to start a fresh schedule
from a `.safetensors` checkpoint. `--belief-stream` defaults to the O(1)
recurrent GRU encoder (`--belief-encoder gru`) with `--belief-aux-weight 0.0` to
train `BeliefNet` and `DeckScorer` online from recorded self-play games without
perturbing the policy trunk. Nested card-pool curricula remain opt-in via
`--curriculum-stages`.

## Belief, `DeckScorer`, and search Arena

Train a standalone `FormatPrior`, history-aware `BeliefNet`, and pre-game
`DeckScorer` from closed-decklist gameplay:

```sh
uv run python -m jace.train.belief \
  --decks-path ../jace-runs/data/decks.pt \
  --out-dir ../jace-runs/belief/tla \
  --format tla \
  --checkpoint path/to/policy.safetensors \
  --train-games 300 \
  --val-games 120
```

Run mirrored Arena head-to-head matches with closed-decklist local search
(`jace.forks.arena`, defaulting to Base Exp2: `horizon=24`,
`confidence_skip_prob=0.98`, unpruned `root_filter="all"`) or inspect the
Bradley-Terry leaderboard (`jace.eval.arena`):

```sh
uv run python -m jace.forks.arena match \
  --runs-dir ../jace-runs \
  --format tla \
  --model-a path/to/policy.safetensors \
  --model-b path/to/policy.safetensors \
  --search-worlds 16 \
  --belief-id tla \
  --deals 50

uv run python -m jace.eval.arena leaderboard --runs-dir ../jace-runs --format tla
```

Launch Jace Studio to inspect replays, edit counterfactual opponent beliefs, run
98%-gated local search, and browse Arena leaderboards and puzzles:

```sh
uv run --extra studio python -m jace.studio --runs-dir ../jace-runs
```

## Google Colab GPUs

`scripts/colab_run.py` provisions (or attaches to via `--reuse-session`) a Colab
VM via `uvx --from google-colab-cli colab`, streams large uploads (`> 8 MiB`,
such as `decks.pt`) compressed over `colab ssh` stdin with SHA-256 verification
(falling back to chunked `colab upload`), bootstraps `uv` over SSH, and launches
`jace.train.full_data` detached via `colab exec` so SSH tunnels never hang.
`--high-mem` is automatically omitted on `A100`, `G4`, and `H100` where Colab
rejects `shape=hm`. On CUDA runtimes, `jace.train.full_data` defaults
`--precision auto` to `bf16` and enables `--live-tokens` automatically alongside
the `modern` backbone defaults (`--stream-norm`, `--focus-film`,
`--z-loss-coef 1e-4`). A tunnel-free `colab exec` loop polls every 2 minutes
with process-tree `RSS_MB` reporting (and optional `--max-rss-gb` auto-restart),
syncs `metrics.jsonl`, `config.json`, chunked SHA-256 verified
`checkpoints/resume-state.pt` files (over `--download-chunk-mb`, default 256
MiB), and incremental `games/` replays and `forensics/` reports every
`--sync-interval-s`, and stops the VM unless `--keep-vm` is set. Arguments after
`--` forward to `jace.train.full_data`.

```sh
# Dry-run: inspect commands and bootstrap script (drop --dry-run to launch)
uv run scripts/colab_run.py \
  --session tla-colab \
  --gpu L4 \
  --keep-vm \
  --decks-path ../jace-runs/data/decks.pt \
  --backup-dir ../jace-runs/colab/tla-self-play \
  --run-id tla-self-play \
  --dry-run \
  -- \
  --updates 600 \
  --curriculum-stages 90:0,180:200,347:400

# Attach to a warm VM (skips provisioning and unchanged decks.pt upload)
uv run scripts/colab_run.py \
  --reuse-session tla-colab \
  --decks-path ../jace-runs/data/decks.pt \
  --backup-dir ../jace-runs/colab/tla-self-play-2 \
  --run-id tla-self-play-2 \
  -- \
  --updates 1000
```

## Screening and head-to-head judging

`jace.train.harness` runs warm-start screens or standalone adaptive matches
(`100 -> 200 -> 500` deals) and prints a JSON verdict (`PROMOTE`, `KILL`, or
`INCONCLUSIVE`):

```sh
# Warm-start screen with counterfactual forks on declare_attacker
uv run python -m jace.train.harness \
  --runs-dir ../jace-runs \
  --run-id fork-screen \
  --init-checkpoint path/to/baseline.safetensors \
  --forks-per-update 32 \
  --fork-kinds declare_attacker

# Standalone adaptive head-to-head
uv run python -m jace.train.harness \
  --runs-dir ../jace-runs \
  --eval-only \
  --candidate path/to/candidate.safetensors \
  --baseline path/to/baseline.safetensors
```

## Academy play and replays

Checkpoints ship with `.policy.json` specs and JSONL recordings; exact commands
appear in `forensics/iter-XXXX.json`:

```sh
uv run managym academy play \
  --policy path/to/checkpoints/iter-0100.policy.json \
  --opponent iter-0100

uv run managym academy replay path/to/games/eval-iter-0100.jsonl
```

## Custom RL loops

`jace.rl` composes plain callables:

| Extension point | Signature | Built-ins |
| --- | --- | --- |
| Credit | `CreditFn: (Trajectory) -> CreditTargets` | `gae_wdl`, `monte_carlo` |
| Row selection | `SelectFn: (Tensor) -> Tensor` | `top_fraction`, `all_rows` |
| Loss | `LossFn: (PolicyBatch) -> LossBreakdown` | `damped_policy_loss`, `ppo_loss` |
| Schedule | `LossScheduleFn: (int) -> tuple[float, float, LossFn]` | `DecaySchedule`, `DampedSchedule` |
| Collection | `CollectFn(agent, *, opponent_entry, update_idx) -> RolloutBatch` | `LocalShardedCollector`, `MultiProcessCollector.collect` |
| Aux loss | `PrepareAuxFn: (ActorCritic, int) -> AuxLossFn \| None` | `ForkCollectorPool`, `build_batched_fork_aux_loss` |

```python
from jace.rl import TrainConfig, UpdateConfig, damped_policy_loss, gae_wdl, top_fraction, train_self_play

history = train_self_play(
    agent,
    optimizer,
    obs_space=obs_space,
    deck_source=deck_source,
    credit=gae_wdl(gamma=1.0, lam_policy=0.5, lam_value=0.8),
    select=top_fraction(0.5, minimum=0.01),
    loss=damped_policy_loss(clip=0.2, collection_kl=0.1, magnet_kl=0.01, value_coef=1.0),
    config=TrainConfig(updates=50, update=UpdateConfig(device="cpu")),
)
```
