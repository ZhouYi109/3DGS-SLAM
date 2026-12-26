"""Join scores by original frame index and make a matched-view contact sheet."""
import csv
import json
import sys
from pathlib import Path

from PIL import Image, ImageDraw

root = Path(sys.argv[1])
run_id = sys.argv[2]
data = root / "datasets/mid360/E038"
labels = ["Lightning-LM", "Gaussian-LIC2", "InstantGS", "FastGS"]
projects = ["lightning-lm", "Gaussian-LIC2", "InstantGS-repro", "FastGS"]
steps = [0, 0, 1000, 30000]
runs = [root / p / "runs" / run_id for p in projects]
names = (data / "test.txt").read_text().splitlines()
values = []
for run in runs:
    with (run / "psnr.csv").open(newline="") as stream:
        entries = list(csv.DictReader(stream))
    assert [e["source_image"] for e in entries] == names
    values.append(entries)
report = data / "report"
report.mkdir(exist_ok=True)
with (report / "comparison.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("image", *labels))
    writer.writerows([name, *(v[i]["psnr_db"] for v in values)] for i, name in enumerate(names))
scores = {label: json.loads((run / "scores.json").read_text())["mean_psnr_db"]
          for label, run in zip(labels, runs)}
(report / "summary.json").write_text(json.dumps({
    "train_frames": len((data / "train.txt").read_text().splitlines()),
    "test_frames": len(names),
    "mean_psnr_db": scores,
}, indent=2) + "\n")
w, h, top, left = 320, 200, 32, 116
indices = [len(names)*k//8 for k in (1, 4, 7)]
canvas = Image.new("RGB", (left + len(indices)*w, top + 5*h), "#f1f4f8")
draw = ImageDraw.Draw(canvas)
for j, label in enumerate(["Reference", *labels]):
    draw.text((8, top + j*h + h//2 - 6), label, fill="#152030")
for k, i in enumerate(indices):
    draw.text((left + k*w + 8, 9), names[i], fill="#152030")
    images = [data/"images"/names[i]]
    images.extend(run/"test"/f"ours_{step}"/"renders"/v[i]["render_image"]
                  for run, step, v in zip(runs, steps, values))
    for j, path in enumerate(images):
        with Image.open(path) as im:
            canvas.paste(im.convert("RGB").resize((w,h), Image.Resampling.LANCZOS),
                         (left+k*w,top+j*h))
canvas.save(report / "renders.jpg", quality=92)
print(scores)
