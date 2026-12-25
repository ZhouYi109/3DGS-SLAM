"""Joint global camera registration on the same verified COLMAP matches."""
import pycolmap as c
from pathlib import Path

p = Path("E035")
out = p / "global"
out.mkdir(exist_ok=True)
opt = c.GlobalPipelineOptions(num_threads=8, random_seed=42)
ba = opt.mapper.bundle_adjustment
ba.refine_focal_length = False
ba.refine_principal_point = False
ba.refine_extra_params = False
opt.mapper.min_tri_angle_deg = 1.0
models = c.global_mapping(p/'database.db', p/'images', out, options=opt)
for idx, m in models.items():
    print(idx, m.summary(), m.camera(1), flush=True)
