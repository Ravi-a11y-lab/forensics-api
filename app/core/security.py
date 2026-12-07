import hashlib
import hmac


def hash_api_key(key: str) -> str:
    return hashlib.sha256(key.encode()).hexdigest()


def is_valid_key(presented: str, allowed_hashes: set[str]) -> bool:
    digest = hash_api_key(presented)
    ok = False
    for stored in allowed_hashes:
        # check every stored hash, no early exit, constant-time compare
        ok |= hmac.compare_digest(digest, stored)
    return ok