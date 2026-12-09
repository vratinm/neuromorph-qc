"""Build app icons from the approved black/purple Urneuro logo master."""
import sys
from pathlib import Path
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
BRAND = ROOT / "static" / "brand"

def logo(px):
    with Image.open(BRAND / "urneuro_logo_master.png") as source:
        return source.convert("RGBA").resize((px, px), Image.Resampling.LANCZOS)

if __name__ == "__main__":
    logo(512).save(BRAND / "urneuro_icon_v2.png")
    logo(64).save(BRAND / "urneuro_favicon_v2.png")
    iconset = Path(sys.argv[1]) if len(sys.argv) > 1 else BRAND / "Urneuro.iconset"
    iconset.mkdir(parents=True, exist_ok=True)
    for size in (16, 32, 128, 256, 512):
        logo(size).save(iconset / f"icon_{size}x{size}.png")
        logo(2 * size).save(iconset / f"icon_{size}x{size}@2x.png")
    print(f"wrote {BRAND} and {iconset}")
