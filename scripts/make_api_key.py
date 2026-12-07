import secrets

from app.core.security import hash_api_key

key = "dfk_" + secrets.token_urlsafe(32)
print("API key (give to the client, shown only once):")
print(key)
print("Hash (store this in API_KEY_HASHES):")
print(hash_api_key(key))