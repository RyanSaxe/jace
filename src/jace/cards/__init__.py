"""Card metadata and indexed card pools shared by human-data loaders and models.

Every module refers to a card by its integer `CardId` within a `CardPool`.
This package is a zero-engine leaf: it owns card identities, pools, decks, and
rarities only. Neural card encoding follows the single packed-GRU program-token
encoder pattern with per-task projection heads rather than a separate v1
transformer encoder.
"""

from jace.cards.pool import CardId, CardPool, CardRecord, Deck, DuplicateCardError, Pool, Rarity

__all__ = (
    "CardId",
    "CardPool",
    "CardRecord",
    "Deck",
    "DuplicateCardError",
    "Pool",
    "Rarity",
)
