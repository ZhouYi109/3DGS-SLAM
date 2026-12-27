"""Render representative held-out E085 samples after the maps have been fixed."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from exposure_test import read, render


@torch.no_grad()
def main(root, out):
    torch.set_num_threads(2)
    scene, ids, views, k, *_ = read(root)
    offsets = torch.load(out.parent/'E081/plans.pt', weights_only=True, map_location='cuda')['offsets']
    masks = torch.load(out/'masks.pt', weights_only=True, map_location='cuda')
    states = json.loads((out/'summary.json').read_text())['states']
    with (out/'metrics.csv').open() as f:
        errors = {(int(r['run']), r['image'], r['method']): float(r['sse'])
                  for r in csv.DictReader(f) if float(r['noise']) == 0 and float(r['ratio']) == .5
                  and int(r['pixels']) >= 4096}
    pairs = sorted((10*np.log10(v / errors[j, name, 'arrival_cap']), j, name)
                   for (j, name, m), v in errors.items() if m == 'multi_cap')
    selected = []
    for tag, q in [('low', .05), ('median', .50), ('high', .95)]:
        gain, j, name = pairs[round((len(pairs)-1)*q)]
        z = torch.tensor(states[j], device=ids.device)
        posed = dict(scene, means=scene['means'] + offsets[ids, z[ids]])
        ref = render(posed, views[name], k)[0]
        orig = render(scene, views[name], k)[0]
        roi = (orig.float() - ref).abs().amax(2) >= 15
        images = {'before': orig, 'full': ref, 'mask': roi.byte()*255}
        for method in ('multi_cap', 'arrival_cap', 'frozen_move'):
            rgb = render(posed, views[name], k, masks[.5, method])[0]
            diff = (rgb.float()-ref).abs()
            check = float((diff/255).square().mean(2)[roi].sum())
            assert abs(check - errors[j, name, method]) < .001
            images[method] = rgb
            images['err_'+method] = (diff*6).clamp_max(255).byte()
        for key, image in images.items():
            Image.fromarray(image.cpu().numpy()).save(out/f'{tag}_{key}.png')
        selected.append(dict(tag=tag, gain=gain, run=j, image=name, eligible=len(pairs)))
    (out/'examples.json').write_text(json.dumps(selected, indent=2))
    print(selected)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
