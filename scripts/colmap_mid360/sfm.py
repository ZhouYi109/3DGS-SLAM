"""Calibrated incremental SfM. No external poses or depth are supplied."""
import json
from pathlib import Path
import pycolmap as c

root = Path('E035')
images = root/'images'
db = root/'database.db'
names = sorted(p.name for p in images.glob('*.png'))
assert len(names) == 332
intr = json.JSONDecoder().raw_decode(Path('../datasets/mid360/calib.json').read_text())[0]['camera']
params = intr['intrinsics'] + intr['distortion_coeffs'][:4]
assert intr['distortion_coeffs'][4] == 0
reader = c.ImageReaderOptions(camera_model='OPENCV', camera_params=','.join(map(str, params)))
options = c.FeatureExtractionOptions(num_threads=8)
options.sift.max_num_features = 4096
if not db.exists():
    c.extract_features(db, images, camera_mode=c.CameraMode.SINGLE,
                       reader_options=reader, extraction_options=options)
pairs = [(x, y) for i, x in enumerate(names) for j, y in enumerate(names) if i < j
         and (j-i <= 6 or j-i in (9, 14) or (i < 16 and j >= len(names)-16))]
pairfile = root/'pairs.txt'
pairfile.write_text(''.join(f'{x} {y}\n' for x, y in pairs))
c.match_image_pairs(db, matching_options=c.FeatureMatchingOptions(num_threads=8),
                    pairing_options=c.ImportedPairingOptions(match_list_path=pairfile))
opt = c.IncrementalPipelineOptions(num_threads=8, ba_refine_focal_length=False,
    ba_refine_principal_point=False, ba_refine_extra_params=False, random_seed=42,
    ba_global_frames_ratio=1.25, ba_global_points_ratio=1.25,
    ba_global_max_num_iterations=35, ba_global_max_refinements=2)
sparse = root/'sparse'
sparse.mkdir(exist_ok=True)
models = c.incremental_mapping(db, images, sparse, options=opt)
for i, m in models.items():
    print(i, m.summary(), flush=True)
