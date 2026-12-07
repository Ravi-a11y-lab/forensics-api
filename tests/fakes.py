class InMemoryCounterStore:
    def __init__(self):
        self.counts: dict[str, int] = {}

    def incr(self, key: str, ttl_seconds: int) -> int:
        self.counts[key] = self.counts.get(key, 0) + 1
        return self.counts[key]