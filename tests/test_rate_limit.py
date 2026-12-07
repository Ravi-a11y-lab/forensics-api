from app.services.rate_limit import check_rate_limit
from tests.fakes import InMemoryCounterStore

NOW = 1_000_000.0


def test_blocks_after_limit():
    store = InMemoryCounterStore()
    results = [check_rate_limit(store, "a", 3, now=NOW) for _ in range(4)]
    assert [r.allowed for r in results] == [True, True, True, False]


def test_remaining_counts_down():
    store = InMemoryCounterStore()
    results = [check_rate_limit(store, "a", 3, now=NOW) for _ in range(4)]
    assert [r.remaining for r in results] == [2, 1, 0, 0]


def test_clients_are_independent():
    store = InMemoryCounterStore()
    check_rate_limit(store, "a", 1, now=NOW)
    assert not check_rate_limit(store, "a", 1, now=NOW).allowed
    assert check_rate_limit(store, "b", 1, now=NOW).allowed


def test_new_window_resets():
    store = InMemoryCounterStore()
    check_rate_limit(store, "a", 1, now=NOW)
    assert not check_rate_limit(store, "a", 1, now=NOW).allowed
    assert check_rate_limit(store, "a", 1, now=NOW + 60).allowed


def test_retry_after_within_window():
    store = InMemoryCounterStore()
    r = check_rate_limit(store, "a", 1, window_seconds=60, now=1010.0)
    assert 1 <= r.retry_after <= 60