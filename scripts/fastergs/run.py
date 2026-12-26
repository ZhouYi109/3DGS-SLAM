"""Run native Faster-GS and score the same PNGs as the E039 FastGS baseline."""
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import Framework
from Datasets.utils import save_ply_dict
from Implementations import Datasets, Methods
from plyfile import PlyData
import yaml


def main():
    root, data, out = (Path(arg).resolve() for arg in sys.argv[1:])
    template = root / "faster-gaussian-splatting-main/fastergs_garden.yaml"
    cfg = yaml.safe_load(template.read_text())
    cfg["DATASET"].update(PATH=str(data), IMAGE_SCALE_FACTOR=None, APPLY_PCA=False,
                          APPLY_PCA_RESCALE=False, NEAR_PLANE=0.01, FAR_PLANE=100.0)
    cfg["TRAINING"]["GUI"].update(ACTIVATE=False, SKIP_GUI_SETUP=True)
    cfg["TRAINING"]["BACKUP"]["RENDER_TESTSET"] = False
    config = out / "config.yaml"
    config.write_text(yaml.safe_dump(cfg))
    wall = perf_counter()
    Framework.setup(config_path=str(config), require_custom_config=True)
    method = cfg["GLOBAL"]["METHOD_TYPE"]
    Framework.Directories.OUTPUT_DIR = out / "native"
    trainer = Methods.get_training_instance(method=method, checkpoint=None)
    model_dir = trainer.output_directory
    dataset = Datasets.get_dataset(dataset_type=cfg["GLOBAL"]["DATASET_TYPE"], path=str(data))
    trainer.run(dataset)
    save_ply_dict(out / "final.ply", trainer.model.get_ply_dict(), False)
    train = perf_counter() - wall
    model = Methods.get_model(method=method, checkpoint=str(model_dir / "checkpoints/final.pt")).eval()
    renderer = Methods.get_renderer(method=method, model=model)
    renderer.render_subset(out, dataset.test(), calculate_metrics=False, verbose=True,
                           image_extension="png", save_gt=True)
    rendered = out / f"test_{model.num_iterations_trained}"
    common = out / "test/ours_30000"
    common.mkdir(parents=True)
    for alias, folder in (("renders", "rgb"), ("gt", "rgb_gt")):
        (common / alias).symlink_to(rendered / folder, target_is_directory=True)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root.parent / "InstantGS-repro/src") + ":" + env["PYTHONPATH"]
    subprocess.run([sys.executable, str(root / "render_metrics.py"),
                    str(data), str(out), "30000"], env=env, check=True)
    end = perf_counter()
    count = PlyData.read(out / "final.ply", mmap="r")["vertex"].count
    summary = {"train_wall_s": train, "test_wall_s": end - wall - train,
               "total_wall_s": end - wall, "gaussians": count}
    (out / "timing.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(summary, flush=True)
    Framework.teardown()


if __name__ == "__main__":
    main()
