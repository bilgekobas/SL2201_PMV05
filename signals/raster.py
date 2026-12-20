import xml.etree.ElementTree as ET
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

S = 3
for file in (Path(__file__).parent / "paper/figures").glob("*.svg"):
    root = ET.parse(file).getroot()
    im = Image.new(
        "RGB", tuple(int(root.get(k)) * S for k in ("width", "height")), "white"
    )
    d = ImageDraw.Draw(im)
    for el in root.iter():
        t = el.tag.split("}")[-1]
        c = el.get("stroke")
        w = round(S * float(el.get("stroke-width", 1)))

        def a(key):
            return round(float(el.get(key)) * S)

        if t == "rect" and el.get("x"):
            d.rectangle(
                (a("x"), a("y"), a("x") + a("width"), a("y") + a("height")),
                el.get("fill"),
            )
        if t == "line":
            x, y, b, h = map(a, ["x1", "y1", "x2", "y2"])
            if el.get("stroke-dasharray") == "none":
                d.line((x, y, b, h), c, w)
            else:
                for j in range(x, b, 9 * S):
                    d.line((j, y, j + 5 * S, h), c, w)
        if t == "circle":
            x, y, r = map(a, ["cx", "cy", "r"])
            d.ellipse((x - r, y - r, x + r, y + r), el.get("fill"), c, w)
        if t == "text" and el.text:
            font = ImageFont.truetype(
                "arialbd.ttf" if el.get("font-weight") == "700" else "arial.ttf",
                a("font-size"),
            )
            d.text(
                (a("x"), a("y")),
                el.text,
                el.get("fill"),
                font,
                anchor=el.get("text-anchor")
                .replace("start", "l")
                .replace("middle", "m")
                .replace("end", "r")
                + "s",
            )
    im.save(file.with_suffix(".png"), dpi=(600, 600))
    im.thumbnail((810, 860))
    im.save("new" + file.stem + "sm.png")
