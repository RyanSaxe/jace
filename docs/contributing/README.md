# Contributing

## Setup and checks

```sh
uv sync
prek install               # install local git hooks matching CI
uv run --locked pytest -q  # unit tests
prek run --all-files       # run all repository checks
```

## Package layout

See [Architecture](../concepts/architecture.md) for the solution design and why
each seam exists.

| Package / path | Owns |
| --- | --- |
| `jace.train` | Gameplay self-play CLIs (`full_data`, `ten_decks`, `harness`) |
| `jace.studio` | Local evaluation workbench backend (`app`, `runs`, `index`, `board`, `replay`, `inference`, `analysis`, `benchmarks`, `scryfall`) |
| `jace.forks` | Counterfactual forks, batched playouts, horizon audits (`collect`, `batch`, `audit`) |
| `jace.eval` | Mirrored deals, parallel adaptive judging, Arena ledger, forensics, probe diffs (`deals`, `parallel`, `arena`, `report`, `puzzles`, `forensics`, `diffs`) |
| `jace.collect` | v11 `ActorCritic` factory, deck/curriculum loading, collectors (`agent`, `decks`, `local`, `pool`) |
| `jace.rl` | Pure-tensor RL math (`credit`, `losses`, `select`, `schedules`, `ema`, `pool`, `prefetch`, `diagnostics`) and `loop` |
| `jace.storage` | Gameplay folders (`gameplay.py`) and locked, SHA-256 verified run records (`pretrain.py`) |
| `jace.cards` | `CardPool`, `CardRecord`, `CardId`, `Pool`, `Deck`, and `Rarity` |
| `jace.data` | 17Lands/MTGJSON loaders, CRC-32 splits, program tokens, `catalog` seam |
| `jace.manabot_seam` | Sole authorized isolation boundary to upstream `manabot` (retirement seam) |
| `jace.modules` | Shared transformer builder, packed `encode_real`, device selection |
| `scripts/` | Standalone PEP 723 scripts (`colab_run.py`) |

## Entry points

| Command | Purpose |
| --- | --- |
| `uv run python -m jace.train.ten_decks` | 10-deck self-play lab with optional forks |
| `uv run python -m jace.train.full_data` | Full 17Lands self-play with curricula, snapshots, resume |
| `uv run python -m jace.train.harness` | Warm-start screens and `--eval-only` adaptive head-to-head |
| `uv run python -m jace.eval.arena` | Arena head-to-head matches, Bradley-Terry leaderboard, and reports |
| `uv run scripts/colab_run.py` | Provision, sync, and stop Colab GPU training sessions |

## State machines

| Component | States | Owner |
| --- | --- | --- |
| Pretraining run | `created` -> `running` -> `completed` / `failed` / `interrupted` | `jace.storage.pretrain.writing` |
| Historical pool | Bounded FIFO ring of CPU snapshots + EMA win rates | `jace.rl.pool.SnapshotPool` |
| Worker pool | Persistent spawned CPU workers (`req_queues` / `res_queue`) | `jace.collect.pool.MultiProcessCollector` |

## Design guidelines

- Follow the architectural seams in [Architecture](../concepts/architecture.md).
- Prefer functions and frozen dataclasses; add a class only for grouped fields
  or explicit state.
- Inject dependencies (`Callable` or `Protocol`) instead of module globals.
- Keep hot-path per-decision work batched in tensors or NumPy arrays.
- Record design-shaping papers, datasets, or repos in
  [Sources](../reference/sources.md) in the same commit.

## Tests

- Test through each module's public `__all__` exports.
- Use real tensors, small models, and synthetic `Trajectory` / `PolicyBatch`
  inputs instead of mocks.
- Keep unit tests fast and independent of 17Lands data.
