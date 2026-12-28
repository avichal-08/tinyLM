from collections import Counter, defaultdict
from collections.abc import Iterable
from heapq import heapify, heappop, heappush

from .pair_counts import count_pairs
from .pair_merge import merge_pair

BYTE_VOCAB_SIZE = 256
Pair = tuple[int, int]


def train_merges(pieces: Iterable[bytes], merge_limit: int) -> list[Pair]:
    frequencies = Counter(piece for piece in pieces if len(piece) > 1)
    sequences = {piece: list(piece) for piece in frequencies}
    pair_pieces: dict[Pair, set[bytes]] = defaultdict(set)
    totals: Counter[Pair] = Counter()

    for piece, token_ids in sequences.items():
        for pair, count in count_pairs([token_ids]).items():
            pair_pieces[pair].add(piece)
            totals[pair] += count * frequencies[piece]

    candidates = [(-count, pair) for pair, count in totals.items()]
    heapify(candidates)
    merges: list[Pair] = []

    while candidates and len(merges) < merge_limit:
        negative_count, pair = heappop(candidates)
        # the heap can contain earlier counts for the same pair.
        if -negative_count != totals[pair]:
            continue

        merged_id = BYTE_VOCAB_SIZE + len(merges)
        merges.append(pair)
        changes: Counter[Pair] = Counter()

        for piece in tuple(pair_pieces[pair]):
            token_ids = sequences[piece]
            merged = merge_pair(token_ids, pair, merged_id)
            sequences[piece] = merged
            before = count_pairs([token_ids])
            after = count_pairs([merged])

            for removed in before.keys() - after.keys():
                pair_pieces[removed].remove(piece)
            for added in after.keys() - before.keys():
                pair_pieces[added].add(piece)

            after.subtract(before)
            for neighbor, difference in after.items():
                changes[neighbor] += difference * frequencies[piece]

        for neighbor, difference in changes.items():
            if difference == 0:
                continue
            totals[neighbor] += difference
            if totals[neighbor]:
                heappush(candidates, (-totals[neighbor], neighbor))
            else:
                del totals[neighbor]
                del pair_pieces[neighbor]

        if len(candidates) > 2 * len(totals):
            candidates = [(-count, pair) for pair, count in totals.items()]
            heapify(candidates)

    return merges
