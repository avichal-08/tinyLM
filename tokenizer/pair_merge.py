from collections.abc import Sequence


def merge_pair(
    token_ids: Sequence[int], pair: tuple[int, int], merged_id: int
) -> list[int]:
    merged: list[int] = []
    left, right = pair
    index = 0
    length = len(token_ids)

    while index < length:
        token_id = token_ids[index]
        if token_id == left and index + 1 < length and token_ids[index + 1] == right:
            merged.append(merged_id)
            index += 2
        else:
            merged.append(token_id)
            index += 1

    return merged
