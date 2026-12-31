"""Fit LangSplat's language field using the shared frozen TUM FastGS cameras."""

import argparse
import importlib.util
import json
from pathlib import Path
import sys
from time import perf_counter

import cv2
import numpy as np
import torch
from torch.nn.functional import cosine_similarity, interpolate, normalize
from torchvision.transforms.functional import normalize as normalize_image

from tum_semantic_demo import elapsed, open_rgb, raster


LEVELS = ("s", "m", "l")
TEXT_PROMPTS = ["laptop", "object", "things", "stuff", "texture"]
CLIP_MEAN = (.48145466, .4578275, .40821073)
CLIP_STD = (.26862954, .26130258, .27577711)


def import_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def suppress_masks(masks, scores, iou_thr=.7, score_thr=.1, inner_thr=.2):
    """Apply the upstream overlap tests to all SAM mask pairs on the GPU."""
    scores, order = scores.flatten().sort(descending=True)
    if not len(order):
        return order
    pixels = masks[order].flatten(1).cuda().float()
    area = pixels.sum(dim=1).clamp_min(1)
    intersection = pixels @ pixels.T
    iou = intersection / (area[:, None] + area[None, :] - intersection)
    overlap = intersection / area[:, None]
    containment = torch.where((overlap < .5) & (overlap.T >= .85), 1 - overlap * overlap.T, 0.)
    passed = iou.triu(1).amax(0) <= iou_thr
    confidence = scores.cuda() > score_thr
    upper = containment.triu(1).amax(0) <= 1 - inner_thr
    lower = containment.tril(-1).amax(0) <= 1 - inner_thr
    for selection in (confidence, upper, lower):
        if not selection.any():
            selection[:3] = True
    return order[(passed & confidence & upper & lower).cpu()]


def mask_tiles(pipeline, generator, rgb):
    _, *raw_levels = generator.generate(rgb)
    for level, candidates in zip(LEVELS, raw_levels, strict=True):
        if not candidates:
            continue
        masks = torch.from_numpy(np.stack([mask["segmentation"] for mask in candidates]))
        scores = torch.tensor([mask["predicted_iou"] * mask["stability_score"] for mask in candidates])
        selected = suppress_masks(masks, scores, iou_thr=.8, score_thr=.7, inner_thr=.5)
        if not len(selected):
            continue
        segmap = np.full(rgb.shape[:2], -1, dtype="int16")
        tiles = []
        for idx, indicator in enumerate(selected.tolist()):
            mask = candidates[indicator]
            tile = pipeline.pad_img(pipeline.get_seg_img(mask, rgb))
            tiles.append(cv2.resize(tile, (224, 224)))
            segmap[mask["segmentation"]] = idx
        images = torch.from_numpy(np.stack(tiles)).permute(0, 3, 1, 2).cuda().float() / 255.
        yield level, images, segmap


@torch.no_grad()
def describe_frames(projects, data, names, output):
    app = projects / "LangSplat"
    sys.path.insert(0, str(app / "sam-fork"))
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry
    import open_clip

    pipeline = import_source("langsplat_preprocess", app / "upstream/preprocess.py")
    clip = open_clip.create_model(
        "ViT-B-16", pretrained=str(app / "weights/clip-vit-b16.bin"), device="cuda",
    ).eval()
    tokenize = open_clip.get_tokenizer("ViT-B-16")
    text = normalize(clip.encode_text(tokenize(TEXT_PROMPTS).cuda()), dim=-1)
    sam = sam_model_registry["vit_l"](
        checkpoint=str(projects / "FlashSplat/sam_vit_l_complete.pth"),
    ).cuda().eval()
    generator = SamAutomaticMaskGenerator(
        model=sam, points_per_side=16, pred_iou_thresh=.7, box_nms_thresh=.7,
        stability_score_thresh=.85, crop_n_layers=1, crop_n_points_downscale_factor=2,
        min_mask_region_area=50,
    )
    descriptions = []
    features = []
    for i, name in enumerate(names):
        rgb = open_rgb(data / "images" / name)
        per_view = {}
        for level, tiles, mask in mask_tiles(pipeline, generator, rgb):
            with torch.autocast("cuda", dtype=torch.float16):
                embedded = torch.cat([
                    clip.encode_image(normalize_image(batch, CLIP_MEAN, CLIP_STD))
                    for batch in tiles.split(40)
                ])
            feature = normalize(embedded.float(), dim=-1).cpu()
            features.append(feature)
            per_view[level] = (feature, mask[::2, ::2])
        descriptions.append(per_view)
        if (i + 1) % 8 == 0:
            print(f"LangSplat preprocessing {i + 1}/{len(names)} views", flush=True)
    torch.save(descriptions, output / "training_descriptors.pt")
    return text, descriptions, torch.cat(features).cuda()


def make_codec(app):
    source = import_source("langsplat_autoencoder", app / "upstream/autoencoder/model.py")
    return source.Autoencoder([256, 128, 64, 32, 3], [16, 32, 64, 128, 256, 256, 512]).cuda()


def train_codec(app, embeddings, output):
    codec = make_codec(app)
    optim = torch.optim.Adam(codec.parameters(), lr=.0007)
    for _ in range(100):
        order = torch.randperm(len(embeddings), device="cuda")
        for ids in order.split(128):
            if len(ids) < 2:
                continue
            batch = embeddings[ids]
            reconstructed = codec(batch)
            loss = (reconstructed - batch).square().mean() + .001 * (
                1 - cosine_similarity(reconstructed, batch, dim=0).mean()
            )
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
    codec.eval()
    torch.save(codec.state_dict(), output / "autoencoder.pth")
    return codec


def train_field(cloud, codec, descriptions, k, views, names, width, height, steps):
    latent = torch.nn.Parameter(.01 * torch.randn(len(cloud["means"]), 9, device="cuda"))
    optimizer = torch.optim.Adam([latent], lr=.0025)
    with torch.no_grad():
        per_view = []
        for entry in descriptions:
            target = torch.zeros(height, width, 9, device="cuda")
            mask = torch.zeros_like(target, dtype=torch.bool)
            for i, level in enumerate(LEVELS):
                if level not in entry:
                    continue
                embeddings, ids = entry[level]
                ids = torch.as_tensor(ids, device="cuda", dtype=torch.long)
                code = codec.encode(embeddings.cuda())
                channels = slice(3 * i, 3 * i + 3)
                target[..., channels] = code[ids.clamp_min(0)]
                mask[..., channels] = (ids >= 0)[..., None]
            per_view.append((target, mask))
    order = np.random.default_rng(318).choice(len(names), size=steps)
    for step, idx in enumerate(order, start=1):
        gt, valid = per_view[idx]
        pred, _, _ = raster(cloud, views[names[idx]], k, width, height, None, latent)
        loss = ((pred - gt).abs() * valid).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 500 == 0:
            print(f"LangSplat feature steps {step}/{steps}, L1={loss.item():.5f}", flush=True)
    return latent.detach()


def relevance_scores(sims):
    return (10 * (sims[..., 0] - sims[..., 1:].amax(-1))).sigmoid()


def fit_language(projects, data, cloud, k, views, train, width, height, steps, output):
    before = perf_counter()
    app = projects / "LangSplat"
    # Cover the complete camera path and keep the existing training-only benchmark views.
    anchors = json.loads((projects / "FlashSplat/tum_desk_prompts.json").read_text())["frames"]
    planned = set(anchors) | {train[i] for i in np.linspace(0, len(train) - 1, 40, dtype=int)}
    names = [name for name in train if name in planned]
    if len(names) != len(planned):
        raise ValueError("Language training must never see a holdout frame")
    text, descriptions, embeddings = describe_frames(projects, data, names, output)
    preparation_s = elapsed(before)
    before = perf_counter()
    codec = train_codec(app, embeddings, output)
    codec_s = elapsed(before)
    before = perf_counter()
    half_k = k.clone()
    half_k[:, :2] /= 2
    latent = train_field(cloud, codec, descriptions, half_k, views, names, width // 2, height // 2, steps)
    torch.save(latent.cpu().reshape(-1, 3, 3), output / "gaussian_language.pt")
    field_s = elapsed(before)

    @torch.no_grad()
    def segment(frame):
        rendered, alpha, _ = raster(cloud, views[frame], half_k, width // 2, height // 2, None, latent)
        scores = []
        for channels in rendered.split(3, dim=-1):
            pixels = codec.decode(channels.reshape(-1, 3))
            sims = (pixels @ text.T).reshape(height // 2, width // 2, -1)
            relevance = relevance_scores(sims)
            relevance = torch.where(alpha[..., 0] >= .5, relevance, torch.zeros_like(relevance))
            smoothed = cv2.blur(relevance.cpu().numpy(), (15, 15))
            scores.append((relevance + torch.as_tensor(smoothed, device="cuda")) / 2)
        best = max(scores, key=lambda level: float(level.max()))
        scaled = (best - best.min()) / (best.max() - best.min()).clamp_min(1e-6)
        mask = (scaled * 2 - 1 > .4).float()
        return interpolate(mask[None, None], (height, width), mode="nearest")[0, 0].bool()

    return segment, names, dict(query="laptop", clip="ViT-B-16/laion2b_s34b_b88k",
                                sam="ViT-L", embedding_count=len(embeddings), preparation_s=preparation_s,
                                autoencoder_s=codec_s, field_s=field_s, semantic_levels=LEVELS)


@torch.no_grad()
def export_membership(projects, checkpoint, output, threshold):
    """Query the frozen language codes in PLY row order for rigid editing."""
    import open_clip

    start = perf_counter()
    app = projects / "LangSplat"
    codec = make_codec(app).eval()
    codec.load_state_dict(torch.load(checkpoint / "autoencoder.pth", weights_only=True))
    clip = open_clip.create_model(
        "ViT-B-16", pretrained=str(app / "weights/clip-vit-b16.bin"), device="cuda",
    ).eval()
    tokenize = open_clip.get_tokenizer("ViT-B-16")
    texts = normalize(clip.encode_text(tokenize(TEXT_PROMPTS).cuda()), dim=-1)
    latent = torch.load(checkpoint / "gaussian_language.pt", map_location="cpu", weights_only=True)
    if latent.ndim != 3 or latent.shape[1:] != (len(LEVELS), 3):
        raise ValueError("Expected three LangSplat codes per source Gaussian")
    relevance = []
    for batch in latent.split(4096):
        decoded = codec.decode(batch.flatten(0, 1).cuda())
        relevance.append(relevance_scores(decoded @ texts.T).reshape(len(batch), len(LEVELS)).cpu())
    scores = torch.cat(relevance).numpy()
    best = scores.max(axis=1)
    # Unlike the E319 view masks, this threshold is applied once to the 3D
    # Gaussian scores and is fixed as the user changes camera views.
    membership = best >= threshold
    output.mkdir(parents=True, exist_ok=False)
    np.save(output / "relevance.npy", scores)
    np.save(output / "labels.npy", membership)
    result = dict(method="LangSplat", query="laptop", threshold=threshold,
                  levels=list(LEVELS), candidates=int(membership.sum()), source=len(membership),
                  seconds=elapsed(start))
    (output / "membership.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export per-Gaussian LangSplat laptop labels.")
    for argument in ("projects", "checkpoint", "output"):
        parser.add_argument(argument, type=Path)
    parser.add_argument("--threshold", type=float, default=.5)
    export_membership(**vars(parser.parse_args()))
