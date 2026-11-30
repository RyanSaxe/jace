"""Human data: the real card pool, human drafts and human decks, as tensors.

`read_set` reads one card set through the `spells` package. The card
attributes come from MTGJSON, and the card statistics, human picks and
games come from the free 17Lands public datasets. The other functions take
the tables `read_set` returns rather than a set code, so they also work on
a small table made by hand.

`program_tokens` turns each card's engine program into padded token ids.
This package does not import the game engine directly; `jace.data.catalog`
is the narrow seam that reads the engine's card catalog and vocabulary.
"""

from jace.data.cards import SetCards, card_table
from jace.data.decks import HumanDecks, load_decks
from jace.data.drafts import RESULT_FLOOR, HumanDrafts, PoolAtSecondPickError, load_drafts
from jace.data.programs import (
    FIRST_PROGRAM_TOKEN,
    MAX_PROGRAM_TOKENS,
    NO_PROGRAM_TOKEN,
    PADDING_TOKEN,
    UNKNOWN_TOKEN,
    ProgramTooLongError,
    program_tokens,
    program_tokens_for_names,
)
from jace.data.seventeen_lands import SetData, SetNotDownloadedError, read_set
from jace.data.store import CardColumnsError, StaleCacheError

__all__ = (
    "FIRST_PROGRAM_TOKEN",
    "MAX_PROGRAM_TOKENS",
    "NO_PROGRAM_TOKEN",
    "PADDING_TOKEN",
    "RESULT_FLOOR",
    "UNKNOWN_TOKEN",
    "CardColumnsError",
    "HumanDecks",
    "HumanDrafts",
    "PoolAtSecondPickError",
    "ProgramTooLongError",
    "SetCards",
    "SetData",
    "SetNotDownloadedError",
    "StaleCacheError",
    "card_table",
    "load_decks",
    "load_drafts",
    "program_tokens",
    "program_tokens_for_names",
    "read_set",
)
