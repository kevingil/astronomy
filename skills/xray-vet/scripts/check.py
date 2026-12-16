"""Offline smoke tests. Run python scripts/check.py from this skill."""

from visit_test import test_visits

# Four trials on two equally sensitive visits. Either extreme has probability 1/16.
a = test_visits([0, 4], [1, 1], [0, 0])
assert a["single_lower_tail"][0] == 1 / 16
assert abs(a["p_any_dip"] - 1 / 8) < 0.005
assert a["p_any_change"] == a["p_any_dip"]
assert test_visits([1, 4], [1, 4], [0, 0])["p_any_change"] == 1
assert test_visits([1, 4], [1, 4], [0.1, 0.4])["p_any_change"] == 1
for bad in [
    ([1, 0], [1, 0], [0, 0]),
    ([0, 0], [1, 1], [0, 0]),
    ([2, 0.2], [1, 1], [0, 0]),
    ([1, 1], [1, 1], [0, -1]),
]:
    try:
        test_visits(*bad)
    except ValueError:
        continue
    raise AssertionError(bad)
print("visit checks passed")
