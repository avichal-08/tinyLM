from collections import Counter
from collections.abc import Iterable
from itertools import pairwise


def count_pairs(sequences: Iterable[Iterable[int]]) -> Counter[tuple[int, int]]:
    counts: Counter[tuple[int, int]] = Counter()
    for token_ids in sequences:
        counts.update(pairwise(token_ids))
    return counts
