"""Score FastGS PNG renders against the E036 held-out reference images."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

data, run, step = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
manifest = data / "test.txt"
views = manifest.read_text().splitlines() if manifest.is_file() else (data / "frames.txt").read_text().splitlines()[::8]
test = run / "test" / f"ours_{step}"
renders = sorted((test / "renders").glob("*.png"))
assert len(views) == len(renders) > 0

def rgb(path):
    with Image.open(path) as image:
        return np.array(image.convert("RGB"), dtype=np.float32)

scores = []
for frame, render in zip(views, renders):
    reference = rgb(data / "images" / frame)
    saved_gt = rgb(test / "gt" / render.name)
    assert reference.shape == saved_gt.shape
    assert np.max(np.abs(reference - saved_gt)) <= 1, frame
    prediction = rgb(render)
    assert prediction.shape == reference.shape
    psnr = float(10 * np.log10(255**2 / np.mean((prediction - reference)**2)))
    scores.append((frame, render.name, psnr))
with (run / "psnr.csv").open("w", newline="") as stream:
    writer = csv.writer(stream)
    writer.writerow(("source_image", "render_image", "psnr_db"))
    writer.writerows(scores)
result = {"frames": len(scores), "mean_psnr_db": float(np.mean([r[2] for r in scores]))}
(run / "scores.json").write_text(json.dumps(result, indent=2) + "\n")
print(result)
