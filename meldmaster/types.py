from __future__ import annotations

from enum import IntEnum
from typing import NamedTuple

NUM_SUITS = 4
NUM_RANKS = 13
NUM_CARDS = NUM_SUITS * NUM_RANKS


class Suit(IntEnum):
    SPADES = 0
    HEARTS = 1
    DIAMONDS = 2
    CLUBS = 3


class Rank(IntEnum):
    ACE = 0
    TWO = 1
    THREE = 2
    FOUR = 3
    FIVE = 4
    SIX = 5
    SEVEN = 6
    EIGHT = 7
    NINE = 8
    TEN = 9
    JACK = 10
    QUEEN = 11
    KING = 12


_RANK_SYMBOLS = "A23456789TJQK"
_SUIT_SYMBOLS = "SHDC"


class Card(NamedTuple):
    suit: Suit
    rank: Rank

    def __repr__(self) -> str:
        return f"{_RANK_SYMBOLS[self.rank]}{_SUIT_SYMBOLS[self.suit]}"


def card_index(card: Card) -> int:
    return card.suit * NUM_RANKS + card.rank


def card_from_index(index: int) -> Card:
    suit = Suit(index // NUM_RANKS)
    rank = Rank(index % NUM_RANKS)
    return Card(suit, rank)


def card_value(card: Card) -> int:
    if card.rank == Rank.ACE or card.rank >= Rank.TEN:
        return 10
    return int(card.rank) + 1


ALL_CARD_INDICES: tuple[int, ...] = tuple(range(NUM_CARDS))
