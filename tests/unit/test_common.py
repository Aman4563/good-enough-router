"""The rule for near duplicates among contracts."""

import pytest

from goodenough.data.common import RUN_WORDS, near_duplicates


@pytest.mark.parametrize(("share", "dropped"), [(0.5, True), (0.6, True), (0.45, False)])
def test_texts_with_half_of_their_runs_in_common_are_duplicates(
    share: float, dropped: bool
) -> None:
    runs = 100
    words = [f"word{i}" for i in range(runs + RUN_WORDS - 1)]
    same = round(share * runs) + RUN_WORDS - 1
    other = [*words[:same], *(f"other{i}" for i in range(len(words) - same))]
    assert near_duplicates([" ".join(words), " ".join(other)]) == ({1} if dropped else set())
