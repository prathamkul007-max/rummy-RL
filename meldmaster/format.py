from __future__ import annotations

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from meldmaster.types import Card, card_from_index

MAGIC_BYTES = b"RMYB"
VERSION = 1
HEADER_SIZE = 32

ActionType = Literal["draw_open", "draw_closed", "discard", "declare"]


@dataclass
class Action:

    type: ActionType
    card: int | None = None

    def __repr__(self) -> str:
        if self.card is not None:
            c = card_from_index(self.card)
            return f"{self.type}({c})"
        return self.type


@dataclass
class GameHistory:

    seed: int
    wildcard_rank: int
    result: float
    p0_hand: list[int]
    p1_hand: list[int]
    open_card: int
    wildcard_card: int
    actions: list[Action]
    p0_name: str | None = None
    p1_name: str | None = None
    date: str | None = None
    event: str | None = None

    def num_actions(self) -> int:
        return len(self.actions)

    def num_turns(self) -> int:
        return len(self.actions) // 2


def save_binary(games: list[GameHistory], path: str | Path) -> None:
    path = Path(path)
    with path.open("wb") as f:
        f.write(MAGIC_BYTES)
        f.write(struct.pack("B", VERSION))
        f.write(struct.pack("<I", len(games)))
        f.write(b"\x00" * 23)

        offset_table_pos = f.tell()
        f.write(b"\x00" * (8 * len(games)))

        offsets = []
        for game in games:
            offsets.append(f.tell())
            _write_game_binary(f, game)

        f.seek(offset_table_pos)
        for offset in offsets:
            f.write(struct.pack("<Q", offset))


def _write_game_binary(f, game: GameHistory) -> None:
    f.write(struct.pack("<q", game.seed))
    f.write(struct.pack("B", game.wildcard_rank))
    f.write(struct.pack("<f", game.result))

    for card in game.p0_hand:
        f.write(struct.pack("B", card))
    for card in game.p1_hand:
        f.write(struct.pack("B", card))
    f.write(struct.pack("B", game.open_card))
    f.write(struct.pack("B", game.wildcard_card))

    f.write(struct.pack("<H", len(game.actions)))
    for action in game.actions:
        f.write(_encode_action(action))


def _encode_action(action: Action) -> bytes:
    type_bits = {
        "draw_open": 0b00,
        "draw_closed": 0b01,
        "discard": 0b10,
        "declare": 0b11,
    }
    t = type_bits[action.type]
    c = action.card if action.card is not None else 0
    return bytes([(t << 6) | (c & 0x3F)])


def load_binary(path: str | Path, game_idx: int | None = None) -> list[GameHistory]:
    path = Path(path)
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != MAGIC_BYTES:
            raise ValueError(f"Invalid magic bytes: {magic}")

        version = struct.unpack("B", f.read(1))[0]
        if version != VERSION:
            raise ValueError(f"Unsupported version: {version}")

        num_games = struct.unpack("<I", f.read(4))[0]
        f.read(23)

        offsets = []
        for _ in range(num_games):
            offsets.append(struct.unpack("<Q", f.read(8))[0])

        if game_idx is not None:
            if not 0 <= game_idx < num_games:
                raise ValueError(f"Invalid game index: {game_idx} (total: {num_games})")
            f.seek(offsets[game_idx])
            return [_read_game_binary(f)]
        else:
            games = []
            for offset in offsets:
                f.seek(offset)
                games.append(_read_game_binary(f))
            return games


def _read_game_binary(f) -> GameHistory:
    seed = struct.unpack("<q", f.read(8))[0]
    wildcard_rank = struct.unpack("B", f.read(1))[0]
    result = struct.unpack("<f", f.read(4))[0]

    p0_hand = [struct.unpack("B", f.read(1))[0] for _ in range(13)]
    p1_hand = [struct.unpack("B", f.read(1))[0] for _ in range(13)]
    open_card = struct.unpack("B", f.read(1))[0]
    wildcard_card = struct.unpack("B", f.read(1))[0]

    num_actions = struct.unpack("<H", f.read(2))[0]
    actions = []
    for _ in range(num_actions):
        actions.append(_decode_action(f.read(1)))

    return GameHistory(
        seed=seed,
        wildcard_rank=wildcard_rank,
        result=result,
        p0_hand=p0_hand,
        p1_hand=p1_hand,
        open_card=open_card,
        wildcard_card=wildcard_card,
        actions=actions,
    )


def _decode_action(byte: bytes) -> Action:
    b = byte[0]
    type_bits = (b >> 6) & 0b11
    card_idx = b & 0x3F

    type_map = {
        0b00: "draw_open",
        0b01: "draw_closed",
        0b10: "discard",
        0b11: "declare",
    }
    action_type = type_map[type_bits]

    if action_type in ("draw_closed", "discard"):
        return Action(action_type, card_idx)
    else:
        return Action(action_type, None)


def save_text(games: list[GameHistory], path: str | Path) -> None:
    path = Path(path)
    with path.open("w") as f:
        for i, game in enumerate(games):
            if i > 0:
                f.write("\n")
            f.write(f"# Game {i + 1}\n")
            _write_game_text(f, game)


def _write_game_text(f, game: GameHistory) -> None:
    f.write(f'[Seed "{game.seed}"]\n')
    f.write(f'[Wildcard "{game.wildcard_rank}"]\n')

    if game.result == 1.0:
        result_str = "1-0"
    elif game.result == -1.0:
        result_str = "0-1"
    else:
        result_str = "1/2-1/2"
    f.write(f'[Result "{result_str}"]\n')

    if game.p0_name:
        f.write(f'[P0 "{game.p0_name}"]\n')
    if game.p1_name:
        f.write(f'[P1 "{game.p1_name}"]\n')
    if game.date:
        f.write(f'[Date "{game.date}"]\n')
    if game.event:
        f.write(f'[Event "{game.event}"]\n')

    p0_cards = " ".join(str(card_from_index(c)) for c in game.p0_hand)
    p1_cards = " ".join(str(card_from_index(c)) for c in game.p1_hand)
    f.write(f"Deal P0: {p0_cards}\n")
    f.write(f"Deal P1: {p1_cards}\n")
    f.write(f"Open: {card_from_index(game.open_card)}\n")
    f.write(f"Wildcard: {card_from_index(game.wildcard_card)}\n")

    turn = 1
    for i, action in enumerate(game.actions):
        if i % 2 == 0:
            f.write(f"{turn}.")
        f.write(str(action))
        f.write(" ")
        if i % 2 == 1:
            turn += 1
    f.write("\n")


def load_text(path: str | Path) -> list[GameHistory]:
    path = Path(path)
    text = path.read_text()

    games = []
    current_game_lines = []

    for line in text.split("\n"):
        if line.startswith("# Game ") and current_game_lines:
            games.append(_parse_game_text(current_game_lines))
            current_game_lines = []
        else:
            current_game_lines.append(line)

    if current_game_lines:
        games.append(_parse_game_text(current_game_lines))

    return games


def _parse_game_text(lines: list[str]) -> GameHistory:
    metadata = {}
    deal_lines = []
    action_line = ""

    for line in lines:
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        if line.startswith("["):
            tag_end = line.index("]")
            tag_content = line[1:tag_end]
            if " " in tag_content:
                key, value = tag_content.split(" ", 1)
                metadata[key] = value.strip('"')
        elif line.startswith("Deal ") or line.startswith("Open:") or line.startswith("Wildcard:"):
            deal_lines.append(line)
        elif line and line[0].isdigit():
            action_line = line

    seed = int(metadata["Seed"])
    wildcard_rank = int(metadata["Wildcard"])

    result_str = metadata["Result"]
    if result_str == "1-0":
        result = 1.0
    elif result_str == "0-1":
        result = -1.0
    else:
        result = 0.0

    p0_hand = []
    p1_hand = []
    open_card = 0
    wildcard_card = 0

    for line in deal_lines:
        if line.startswith("Deal P0:"):
            p0_hand = _parse_card_list(line.split(":", 1)[1].strip())
        elif line.startswith("Deal P1:"):
            p1_hand = _parse_card_list(line.split(":", 1)[1].strip())
        elif line.startswith("Open:"):
            open_card = _parse_card(line.split(":", 1)[1].strip())
        elif line.startswith("Wildcard:"):
            wildcard_card = _parse_card(line.split(":", 1)[1].strip())

    actions = _parse_actions(action_line)

    return GameHistory(
        seed=seed,
        wildcard_rank=wildcard_rank,
        result=result,
        p0_hand=p0_hand,
        p1_hand=p1_hand,
        open_card=open_card,
        wildcard_card=wildcard_card,
        actions=actions,
        p0_name=metadata.get("P0"),
        p1_name=metadata.get("P1"),
        date=metadata.get("Date"),
        event=metadata.get("Event"),
    )


def _parse_card(s: str) -> int:
    s = s.strip()
    rank_char = s[0]
    suit_char = s[1]

    rank_map = {"A": 0, "2": 1, "3": 2, "4": 3, "5": 4, "6": 5, "7": 6, "8": 7, "9": 8, "T": 9, "J": 10, "Q": 11, "K": 12}
    suit_map = {"S": 0, "H": 1, "D": 2, "C": 3}

    rank = rank_map[rank_char]
    suit = suit_map[suit_char]

    return suit * 13 + rank


def _parse_card_list(s: str) -> list[int]:
    return [_parse_card(card) for card in s.split()]


def _parse_actions(line: str) -> list[Action]:
    actions = []
    parts = line.split()

    for part in parts:
        if not part or part == "...":
            continue

        if "." in part:
            part = part.split(".", 1)[1]

        if "(" in part:
            action_type, card_str = part.split("(", 1)
            card_str = card_str.rstrip(")")
            card_idx = _parse_card(card_str)
            actions.append(Action(action_type, card_idx))
        else:
            actions.append(Action(part, None))

    return actions


def save_games(
    games: list[GameHistory],
    path: str | Path,
    format: Literal["binary", "text", "both"] = "binary",
) -> None:
    path = Path(path)

    if format == "binary":
        if path.suffix != ".rummyb":
            path = path.with_suffix(".rummyb")
        save_binary(games, path)
    elif format == "text":
        if path.suffix != ".rummy":
            path = path.with_suffix(".rummy")
        save_text(games, path)
    elif format == "both":
        base_path = path.with_suffix("")
        save_binary(games, base_path.with_suffix(".rummyb"))
        save_text(games, base_path.with_suffix(".rummy"))
    else:
        raise ValueError(f"Invalid format: {format}")


def load_games(path: str | Path, game_idx: int | None = None) -> list[GameHistory]:
    path = Path(path)

    if path.suffix == ".rummyb":
        return load_binary(path, game_idx)
    elif path.suffix == ".rummy":
        if game_idx is not None:
            raise ValueError("game_idx not supported for text format")
        return load_text(path)
    else:
        raise ValueError(f"Unknown file extension: {path.suffix}")
