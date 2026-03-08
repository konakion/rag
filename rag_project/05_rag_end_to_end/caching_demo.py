from __future__ import annotations

import time
import hashlib

_cache: dict[str, tuple[float, str]] = {}


def make_key(query: str, context: str) -> str:
    raw = (query + "\n" + context).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def cache_get(key: str) -> str | None:
    item = _cache.get(key)
    if not item:
        return None
    expiry, val = item
    if time.time() > expiry:
        _cache.pop(key, None)
        return None
    return val


def cache_set(key: str, value: str, ttl_seconds: int = 3600) -> None:
    _cache[key] = (time.time() + ttl_seconds, value)


def main() -> None:
    query = "remote work policy"
    context = "Remote work may be full-time or hybrid depending on the team."
    key = make_key(query, context)

    hit = cache_get(key)
    if hit:
        print("CACHE HIT:", hit)
        return

    # expensive operation placeholder
    answer = "Remote work is supported; details depend on eligibility and manager approval."
    cache_set(key, answer, ttl_seconds=10)
    print("CACHE MISS -> computed & stored:", answer)


if __name__ == "__main__":
    main()
