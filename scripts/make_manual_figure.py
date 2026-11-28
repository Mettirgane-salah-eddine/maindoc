"""Génère la figure du panneau de commande utilisée dans le manuel PDF."""

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "data" / "raw" / "ressources" / "panneau.png"
OUTPUT.parent.mkdir(parents=True, exist_ok=True)

WIDTH, HEIGHT = 1000, 460
image = Image.new("RGB", (WIDTH, HEIGHT), "#e8edf2")
draw = ImageDraw.Draw(image)

try:
    title_font = ImageFont.truetype("arial.ttf", 30)
    label_font = ImageFont.truetype("arial.ttf", 20)
    small_font = ImageFont.truetype("arial.ttf", 16)
except OSError:
    title_font = label_font = small_font = ImageFont.load_default()

draw.rectangle((40, 40, 960, 420), fill="#263238", outline="#0f172a", width=4)
draw.text((80, 65), "PANNEAU DE COMMANDE - CONVOYEUR C3", font=title_font, fill="#ffffff")

draw.rectangle((80, 130, 390, 360), fill="#0b1a22", outline="#78909c", width=3)
draw.text((105, 150), "ECRAN", font=small_font, fill="#90a4ae")
draw.text((105, 195), "ALERTE : NETTOYAGE", font=label_font, fill="#ffb300")
draw.text((105, 235), "DETECTEUR PRESENCE", font=small_font, fill="#cfd8dc")
draw.text((105, 270), "REINIT. APRES NETTOYAGE", font=small_font, fill="#cfd8dc")

indicators = [
    ("MARCHE", "#43a047", 500),
    ("ARRET", "#e53935", 640),
    ("ALERTE", "#ff9800", 780),
    ("MAINT.", "#ffee58", 920),
]
for label, color, x in indicators:
    draw.ellipse((x - 34, 190, x + 34, 258), fill=color, outline="#ffffff", width=3)
    draw.text((x - 42, 285), label, font=small_font, fill="#ffffff")

draw.text((500, 350), "Figure 1 - Voyant ORANGE 'ALERTE' allume", font=label_font, fill="#ffb300")

image.save(OUTPUT)
print(f"Figure ecrite : {OUTPUT} ({OUTPUT.stat().st_size} octets)")
