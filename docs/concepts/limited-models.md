# Limited models

Drafting and deck building belong to Phase B and have not started yet. Phase A
currently covers gameplay self-play, closed-decklist opponent belief, local
search, and evaluation.

Phase B will connect drafting and deck building directly onto the same card
representation and gameplay engine so self-play outcomes feed back into every
stage of Limited.

## Shared foundations already in place

- **Program tokens (`jace.data.programs`).** `program_tokens` encodes each
  card's `managym` engine program into padded integer token sequences (`0`
  `PADDING_TOKEN`, `1` `NO_PROGRAM_TOKEN`, `2` `UNKNOWN_TOKEN`, `3+` catalog
  pairs up to `MAX_PROGRAM_TOKENS = 256`), with no per-card IDs or usage
  statistics.
- **One encoder pattern, per-task heads.** Models share the packed-GRU
  program-token encoder pattern used in gameplay RL, and each task (gameplay,
  belief, and future drafting and deck-building models) owns its own projection
  head.
- **Card and deck metadata (`jace.cards`).** `CardPool`, `CardRecord`, `CardId`,
  `Pool`, `Deck`, and `Rarity` stay a zero-engine leaf shared by 17Lands loaders
  and downstream models.
