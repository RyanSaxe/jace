"""Card metadata, indexed card pools, and the shared packed-GRU program card encoder.

Every module refers to a card by its integer `CardId` within a `CardPool`.
This package is a zero-engine leaf: it owns card identities, pools, decks,
rarities, and the canonical pure-PyTorch `PackedProgramEncoder` over padded
`managym` program token ids. Each downstream model reads cards through the
`CardVectors` protocol and owns its own task-specific projection head.
"""

from jace.cards.pool import CardId, CardPool, CardRecord, Deck, DuplicateCardError, Pool, Rarity
from jace.cards.program_encoder import (
    CardTable,
    CardVectors,
    PackedProgramEncoder,
    ProgramSchedule,
    own_parameters,
    pack_programs,
    packed_gru,
)

__all__ = (
    "CardId",
    "CardPool",
    "CardRecord",
    "CardTable",
    "CardVectors",
    "Deck",
    "DuplicateCardError",
    "PackedProgramEncoder",
    "Pool",
    "ProgramSchedule",
    "Rarity",
    "own_parameters",
    "pack_programs",
    "packed_gru",
)
