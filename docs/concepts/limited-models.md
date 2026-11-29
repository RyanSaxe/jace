# Limited models (Phase B roadmap)

Drafting and deck building are deferred to Phase B while Phase A focuses on
gameplay self-play, evaluation, and belief/search. The legacy v1 transformer
`CardEncoder`, `jace.draft`, `jace.decks`, and `jace.pretrain` packages were
removed so Phase B starts cleanly on top of gameplay's single program-token
encoder design.

## Shared program-token encoder principle

- **Program tokens (`jace.data.programs`).** `program_tokens` encodes each
  card's `managym` engine program into padded integer token sequences (`0`
  `PADDING_TOKEN`, `1` `NO_PROGRAM_TOKEN`, `2` `UNKNOWN_TOKEN`, `3+` catalog
  pairs up to `MAX_PROGRAM_TOKENS = 256`), with no per-card IDs or usage
  statistics.
- **One encoder pattern, per-task heads.** All neural models share the same
  packed-GRU program-token encoder pattern used in gameplay RL, with each
  downstream task (gameplay, belief, and future draft/deckbuilding models)
  owning its own projection head rather than freezing a separate v1 transformer
  table.
- **Card metadata (`jace.cards`).** `CardPool`, `CardRecord`, `CardId`, `Pool`,
  `Deck`, and `Rarity` remain as a zero-engine leaf shared by 17Lands loaders
  and downstream models.
