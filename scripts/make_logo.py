"""Urneuro logo: a white brain (side view) with a connectome on a navy tile, and a small yellow bolt in the corner."""
import sys
from PIL import Image, ImageDraw

NAVY, WHITE, GREEN = (30, 58, 95, 255), (255, 255, 255, 255), (143, 209, 173, 255)
YELLOW = (242, 201, 76, 255)

def logo(px):
    S = 4096; k = S / 1024
    P = lambda pts: [(x * k, y * k) for x, y in pts]
    im = Image.new("RGBA", (S, S), (0, 0, 0, 0)); d = ImageDraw.Draw(im)
    d.rounded_rectangle([0, 0, S - 1, S - 1], radius=int(224 * k), fill=NAVY)
    E = lambda cx, cy, rx, ry, c: d.ellipse([(cx - rx) * k, (cy - ry) * k, (cx + rx) * k, (cy + ry) * k], fill=c)
    # brain, side view (front to the left): cerebrum, temporal lobe, cerebellum, short stem
    d.rounded_rectangle(P([(575, 640), (650, 800)]), radius=int(34 * k), fill=WHITE)   # brainstem
    E(735, 655, 125, 88, WHITE)                                                         # cerebellum
    E(505, 450, 345, 255, WHITE)                                                        # cerebrum
    E(440, 590, 250, 135, WHITE)                                                        # temporal lobe
    sw = int(24 * k)
    L = lambda pts: d.line(P(pts), fill=NAVY, width=sw, joint="curve")
    L([(648, 652), (730, 602), (860, 625)])                       # cerebrum / cerebellum
    # connectome: regions as nodes, connections as edges
    N = {"fp": (225, 470), "sf": (330, 310), "mf": (450, 230), "if": (360, 470), "tp": (300, 610),
         "it": (470, 630), "pc": (600, 330), "sp": (760, 300), "ip": (830, 450), "oc": (690, 500),
         "mt": (560, 560), "cb": (760, 665)}
    edges = [("fp", "sf"), ("sf", "mf"), ("fp", "if"), ("sf", "if"), ("if", "tp"), ("tp", "it"), ("if", "it"),
             ("mf", "pc"), ("pc", "sp"), ("sp", "ip"), ("ip", "oc"), ("pc", "oc"), ("oc", "mt"), ("mt", "it"),
             ("if", "mt"), ("pc", "mt"), ("oc", "cb"), ("sf", "pc")]
    for a, b in edges:
        d.line(P([N[a], N[b]]), fill=NAVY, width=int(14 * k))
    for x, y in N.values():
        E(x, y, 36, 36, NAVY)
    # mini bolt in the bottom-right corner: navy outline, then yellow fill
    big = [(610, 150), (400, 520), (520, 520), (420, 860), (700, 430), (575, 430), (690, 150)]
    bolt = [(800 + (x - 400) * 0.36, 715 + (y - 150) * 0.34) for x, y in big]
    d.line(P(bolt + bolt[:2]), fill=NAVY, width=int(30 * k), joint="curve")
    d.polygon(P(bolt), fill=YELLOW)
    return im.resize((px, px), Image.LANCZOS)

if __name__ == "__main__":
    # .venv/bin/python scripts/make_logo.py  -> static/brand/ (favicon, app icon) + an .iconset for the launcher
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    brand = root / "static" / "brand"; brand.mkdir(parents=True, exist_ok=True)
    logo(512).save(brand / "urneuro_icon.png")
    logo(64).save(brand / "urneuro_favicon.png")
    iconset = Path(sys.argv[1]) if len(sys.argv) > 1 else brand / "Urneuro.iconset"
    iconset.mkdir(parents=True, exist_ok=True)
    for s in (16, 32, 128, 256, 512):
        logo(s).save(iconset / f"icon_{s}x{s}.png")
        logo(2 * s).save(iconset / f"icon_{s}x{s}@2x.png")
    print(f"wrote {brand} and {iconset} (make the .icns with: iconutil -c icns {iconset})")
