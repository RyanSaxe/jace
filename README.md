# jace

jace is a self-play reinforcement learning system for Magic: The Gathering on
the `managym` Rust rules engine. A shared program-reading card encoder
generalizes across unseen cards and formats, with Limited (draft, deck building,
and play) as the flagship end-to-end benchmark.

> [!NOTE]
> Work in progress. Development currently focuses on Phase A (format-agnostic
> gameplay self-play, closed-decklist opponent belief, and local search). Phase
> B will connect drafting and deck building into the full Limited loop and has
> not started yet.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/approach-dark.svg">
  <img alt="Jace architecture: shared program card encoder feeding Draft, Deck Build, Play, Self-Play RL, and Evaluation." src="assets/approach-light.svg">
</picture>

## Approach

Magic couples hidden information, vast card pools, and multi-stage decisions. In
Limited, an agent drafts from unseen boosters, builds a 40-card deck, and plays
with hidden hands, libraries, and decklists.

- **Shared program card encoder.** Models read `managym` engine program tokens
  alone, with no per-card IDs, fixed card heads, or usage stats, so unseen cards
  generalize across sets and formats from their mechanics.
- **Format-agnostic gameplay and Limited stages.** A closed-decklist
  actor-critic with a 3-class Win/Draw/Loss (WDL) critic plays any legal deck.
  Phase B extends the same card representation to drafting in 8-seat pods and
  building legal 40-card decks for Limited.
- **Opponent belief and confidence-gated search.** Pure-tensor format priors and
  a history-aware belief model infer hidden opponent hands and decks from public
  play. Local search samples legal opponent worlds and runs horizon rollouts on
  uncertain moves, skipping rollouts when the policy is already confident.
- **Stabilized self-play, evaluation, and Jace Studio.** Training pairs
  undiscounted WDL GAE, top-fraction advantage filtering, a damped dual-KL loss,
  even-odds snapshots, color-balanced curricula, and counterfactual forks.
  Evaluation combines mirrored paired deals, adaptive stopping, Bradley-Terry
  Arena ratings, tactical puzzles, forensics, probe diffs, and a local workbench
  UI for inspecting replays, editing beliefs, and running search.

## Quick start

Requires Python 3.13, [uv](https://docs.astral.sh/uv/), and Rust (to compile
`managym`).

```sh
git clone https://github.com/RyanSaxe/jace.git
cd jace
uv sync --extra studio
uv run --extra studio pytest -q                     # unit tests
uv run python -m jace.train.ten_decks --help        # 10-deck lab (no external data)
uv run python -m jace.train.full_data --help        # full 17Lands self-play
uv run python -m jace.train.belief --help           # standalone belief and DeckScorer training
uv run python -m jace.forks.arena --help            # closed-decklist search Arena matches
uv run scripts/colab_run.py --help                  # Google Colab GPU launcher
npm --prefix web ci && npm --prefix web run build
uv run --extra studio python -m jace.studio --runs-dir ../jace-runs  # Jace Studio UI
```

See [Install](docs/getting-started/install.md) for setup and 17Lands data.

## Documentation

| Page                                                      | Topic                                                         |
| --------------------------------------------------------- | ------------------------------------------------------------- |
| [Install](docs/getting-started/install.md)                | Setup, tests, smoke run, 17Lands data                         |
| [Architecture](docs/concepts/architecture.md)             | Solution architecture, data flow, and boundaries              |
| [Gameplay RL](docs/concepts/gameplay-rl.md)               | Policy backbone, self-play loop, curricula, forks             |
| [Limited models](docs/concepts/limited-models.md)         | Shared program tokens and Phase B Limited plan                |
| [Evaluation](docs/concepts/evaluation.md)                 | Mirrored deals, adaptive judge, Arena, puzzles, Studio        |
| [Running experiments](docs/guides/running-experiments.md) | Training, belief, search Arena, Colab, screening, custom loop |
| [Data](docs/reference/data.md)                            | 17Lands/MTGJSON loaders, caching, CRC-32 splits               |
| [Run records](docs/reference/run-records.md)              | Gameplay folders, resume, and locked run records              |
| [Sources](docs/reference/sources.md)                      | Papers, repos, and datasets behind the design                 |
| [Contributing](docs/contributing/README.md)               | Setup, checks, package layout, CLIs, and testing              |

## Notice

jace is unofficial Fan Content permitted under the Fan Content Policy. Not
approved/endorsed by Wizards. Portions of the materials used are property of
Wizards of the Coast. ©Wizards of the Coast LLC.
