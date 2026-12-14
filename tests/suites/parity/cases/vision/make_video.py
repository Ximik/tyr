"""Write the frames of the video case: the shapes of the image cases on a light
background, the circle moving from left to right and the square growing. Needs
Pillow:

    python tests/suites/parity/cases/vision/make_video.py"""

from pathlib import Path

from PIL import Image, ImageDraw

FRAMES = 8
WIDTH, HEIGHT = 320, 240
out = Path(__file__).resolve().parent / "motion"
out.mkdir(exist_ok=True)

for i in range(FRAMES):
    image = Image.new("RGB", (WIDTH, HEIGHT), (235, 232, 222))
    draw = ImageDraw.Draw(image)
    side = 40 + 8 * i
    draw.rectangle([(20, 140), (20 + side, 140 + side * 0.8)], fill=(200, 40, 40))
    x = 30 + 30 * i
    draw.ellipse([(x, 30), (x + 70, 100)], fill=(40, 90, 200))
    draw.line([(10, 225), (310, 190)], fill=(30, 30, 30), width=4)
    image.save(out / f"{i:03d}.png")
