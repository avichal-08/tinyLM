import json
import re
from collections.abc import Collection, Iterable, Iterator
from functools import lru_cache, partial
from itertools import pairwise
from pathlib import Path

from .pair_merge import merge_pair
from .trainer import BYTE_VOCAB_SIZE, Pair, train_merges

EOD_TOKEN = "<|endofdocument|>"
DEFAULT_VOCAB_SIZE = 8192
FORMAT_VERSION = 1

# an optional leading space travels with a word, number, or punctuation run.
_PIECES = re.compile(r" ?(?:[^\W\d_]+|\d+|[^\w\s]+|_+)|\s+")


def _split(text: str) -> Iterator[str]:
    for match in _PIECES.finditer(text):
        yield match.group()


def _encode_piece(piece: str, *, ranks: dict[Pair, int]) -> tuple[int, ...]:
    token_ids = list(piece.encode("utf-8"))
    while len(token_ids) > 1:
        candidates = ((ranks[pair], pair) for pair in pairwise(token_ids) if pair in ranks)
        best = min(candidates, default=None)
        if best is None:
            break
        merged_id, pair = best
        token_ids = merge_pair(token_ids, pair, merged_id)
    return tuple(token_ids)


class ByteBPETokenizer:
    def __init__(
        self, merges: Iterable[Pair] = (), special_tokens: Iterable[str] = (EOD_TOKEN,)
    ) -> None:
        self._merges = tuple(merges)
        ranks: dict[Pair, int] = {}
        vocabulary = [bytes([token_id]) for token_id in range(BYTE_VOCAB_SIZE)]

        for left, right in self._merges:
            pair = (left, right)
            token_id = len(vocabulary)
            if any(type(part) is not int or not 0 <= part < token_id for part in pair):
                raise ValueError(f"invalid merge pair: {pair}")
            if pair in ranks:
                raise ValueError(f"duplicate merge pair: {pair}")
            ranks[pair] = token_id
            vocabulary.append(vocabulary[left] + vocabulary[right])

        self._special_ids: dict[str, int] = {}
        for token in special_tokens:
            if not isinstance(token, str) or not token or token in self._special_ids:
                raise ValueError(f"invalid or duplicate special token: {token!r}")
            self._special_ids[token] = len(vocabulary)
            vocabulary.append(token.encode("utf-8"))

        self._vocabulary = tuple(vocabulary)
        self._encode_piece = lru_cache(maxsize=4096)(partial(_encode_piece, ranks=ranks))

    @property
    def vocab_size(self) -> int:
        return len(self._vocabulary)

    @property
    def special_tokens(self) -> dict[str, int]:
        return self._special_ids.copy()

    @property
    def merges(self) -> tuple[Pair, ...]:
        return self._merges

    @classmethod
    def train(
        cls,
        texts: Iterable[str],
        vocab_size: int = DEFAULT_VOCAB_SIZE,
        *,
        special_tokens: Iterable[str] = (EOD_TOKEN,),
    ) -> "ByteBPETokenizer":
        """train up to `vocab_size`, including the reserved special tokens."""
        if isinstance(texts, str):
            raise TypeError("pass an iterable of documents, such as [text]")
        if type(vocab_size) is not int:
            raise TypeError("vocab_size must be an integer")
        specials = tuple(special_tokens)
        merge_limit = vocab_size - BYTE_VOCAB_SIZE - len(specials)
        if merge_limit < 0:
            raise ValueError("vocab_size must fit the byte tokens and special tokens")
        pieces = (piece.encode("utf-8") for text in texts for piece in _split(text))
        merges = train_merges(pieces, merge_limit) if merge_limit else []
        return cls(merges, specials)

    def _encode_text(self, text: str, output: list[int]) -> None:
        for piece in _split(text):
            output.extend(self._encode_piece(piece))

    def encode(self, text: str, *, allowed_special: Collection[str] = ()) -> list[int]:
        """encode reserved markers as special ids only when explicitly allowed."""
        output: list[int] = []
        if not allowed_special:
            self._encode_text(text, output)
            return output

        unknown = set(allowed_special) - self._special_ids.keys()
        if unknown:
            raise ValueError(f"unknown special tokens: {sorted(unknown)}")

        markers = sorted(allowed_special, key=lambda marker: (-len(marker), marker))
        pattern = re.compile("|".join(re.escape(marker) for marker in markers))
        start = 0
        for match in pattern.finditer(text):
            self._encode_text(text[start:match.start()], output)
            output.append(self._special_ids[match.group()])
            start = match.end()
        self._encode_text(text[start:], output)
        return output

    def decode(self, token_ids: Iterable[int], *, errors: str = "strict") -> str:
        data = bytearray()
        for token_id in token_ids:
            if not 0 <= token_id < self.vocab_size:
                raise ValueError(f"unknown token id: {token_id}")
            data.extend(self._vocabulary[token_id])
        return data.decode("utf-8", errors=errors)

    def save(self, path: str | Path) -> None:
        payload = {
            "version": FORMAT_VERSION,
            "merges": self._merges,
            "special_tokens": list(self._special_ids),
        }
        Path(path).write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPETokenizer":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("version") != FORMAT_VERSION:
            raise ValueError("unsupported tokenizer format")
        merges = ((left, right) for left, right in payload["merges"])
        return cls(merges, payload["special_tokens"])
