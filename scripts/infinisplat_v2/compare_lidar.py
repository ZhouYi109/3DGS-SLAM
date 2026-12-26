"""Generate a synchronized 2x2 validation stream for ffmpeg, in test order."""
import csv
import sys
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


def choices(root, ids):
    return {i: {r["image"]: float(r["PSNR"]) for r in csv.DictReader(
        (root/f"E{i:03}/metrics.csv").open())} for i in ids}


def frames(data, root, surface=False):
    choices_to_show = ([(0, "Reference"), (63, "E063  Temporal blend"),
                        (69, "E069  Static map"), (71, "E071  Occlusion aware")]
                       if surface else [(0, "Reference"), (57, "Nearest"),
                                        (60, "LiDAR + global"), (63, "LiDAR + temporal blend")])
    scores = choices(root, [i for i, _ in choices_to_show if i])
    try:
        font = ImageFont.load_default(size=17)
    except TypeError:
        font = ImageFont.load_default()
    names = sorted(next(iter(scores.values())))
    assert len(names) == 992 and all(sorted(s) == names for s in scores.values())
    for n in names:
        canvas = Image.new("RGB", (1036, 708), "#14262c")
        draw = ImageDraw.Draw(canvas)
        for j, (i, label) in enumerate(choices_to_show):
            x, y = (j%2)*518, (j//2)*354
            if i:
                image = Image.open(root/f"E{i:03}/render"/n).convert("RGB")
                suffix = f"{scores[i][n]:.2f} dB"
            else:
                raw = Image.open(data/"images"/n).convert("RGB")
                assert raw.size == (640, 400)
                top = (400-322*640/518)/2
                image = raw.resize((518, 322), Image.Resampling.BICUBIC, box=(0, top, 640, 400-top))
                suffix = n
            canvas.paste(image, (x, y+32))
            draw.text((x+12, y+6), label+"   "+suffix, fill="white", font=font)
        if n in ("000100.png", "000414.png", "000924.png", "000961.png", "001112.png"):
            canvas.save(root/("E071" if surface else "E063")/n.replace(".png", ".jpg"), quality=96)
        sys.stdout.buffer.write(canvas.tobytes())


if __name__ == "__main__":
    frames(*map(Path, sys.argv[1:3]), surface="--surface" in sys.argv[3:])
