import sys

from PIL import Image

out = sys.argv[1] if len(sys.argv) > 1 else "test.png"
Image.new("RGB", (64, 64), (10, 20, 30)).save(out)
print("wrote", out)