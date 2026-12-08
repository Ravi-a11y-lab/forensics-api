import secrets
import sys
from pathlib import Path

from app.core.security import hash_api_key

# The key is written to a file and never printed, so it cannot be copied
# out of a terminal, a screenshot or a pasted log by accident.
key = "dfk_" + secrets.token_urlsafe(32)
out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path.home() / ".dfk_key"
out.write_text(key)

print("Key written to:", out)
print("Hash (store this in API_KEY_HASHES):")
print(hash_api_key(key))