"""Evaluate the parking demo and write its local interactive report."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import binary_erosion, distance_transform_edt


def measure(prediction, reference):
    intersection = np.count_nonzero(prediction & reference)
    union = np.count_nonzero(prediction | reference)
    pred_edge = prediction & ~binary_erosion(prediction)
    ref_edge = reference & ~binary_erosion(reference)
    if not (pred_edge.any() and ref_edge.any()):
        return {"iou": intersection / union, "boundary_f1": 0.0}
    precision = (distance_transform_edt(~ref_edge)[pred_edge] <= 3).mean()
    recall = (distance_transform_edt(~pred_edge)[ref_edge] <= 3).mean()
    return {
        "iou": intersection / union,
        "boundary_f1": float(2 * precision * recall / (precision + recall)) if precision + recall else 0.0,
    }


def evaluate(out, annotations, test, image_refine, compare_previous):
    if not annotations or set(annotations) - set(test):
        raise ValueError("Reference polygons must belong to held-out frames")
    scores = {"baseline": {}, "result": {}}
    if image_refine:
        scores["refined"] = {}
    if compare_previous:
        scores.update(prev3d={}, prevrefined={})
    interface = {stage: {"swapped": 0, "wrong_or_missing": 0, "pixels": 0} for stage in scores}
    for frame, polygons in annotations.items():
        with Image.open(out / f"rgb_{frame}") as raw:
            reference = Image.new("L", raw.size)
        draw = ImageDraw.Draw(reference)
        for instance, polygon in enumerate(polygons, start=1):
            draw.polygon([tuple(point) for point in polygon], fill=instance)
        reference.save(out / f"reference_id_{frame}")
        labels = np.asarray(reference)
        near_contact = ((labels == 1) & (distance_transform_edt(labels != 2) <= 8)) | (
            (labels == 2) & (distance_transform_edt(labels != 1) <= 8))
        if compare_previous:
            with Image.open(out / f"rgb_{frame}") as image:
                colors = Image.new("RGBA", image.size)
                draw = ImageDraw.Draw(colors)
                for polygon, color in zip(polygons, ("#2adcbe", "#ff9d2e")):
                    path = [tuple(point) for point in polygon]
                    draw.line(path + path[:1], fill=color, width=2, joint="curve")
                Image.alpha_composite(image.convert("RGBA"), colors).convert("RGB").save(
                    out / f"reference_{frame}")
        for stage, frames in scores.items():
            with Image.open(out / f"{stage}_id_{frame}") as image:
                prediction = np.asarray(image)
            frames[frame] = [measure(prediction == i, labels == i) for i in (1, 2)]
            wrong = near_contact & (prediction != labels)
            interface[stage]["pixels"] += int(near_contact.sum())
            interface[stage]["swapped"] += int((wrong & (prediction > 0)).sum())
            interface[stage]["wrong_or_missing"] += int(wrong.sum())
    means = {
        stage: {metric: float(np.mean([obj[metric] for frame in values.values() for obj in frame]))
                for metric in ("iou", "boundary_f1")}
        for stage, values in scores.items()
    }
    return {"boundary_tolerance_px": 3, "interface_distance_px": 8,
            "per_frame": scores, "mean": means, "interface": interface}


PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MID360 · FastGS 车辆实例分割</title>
<style>
:root{color-scheme:dark;background:#101719;color:#ecf3ef;font:16px/1.5 system-ui,sans-serif}
body{max-width:1320px;margin:0 auto;padding:25px clamp(14px,3vw,38px) 42px}
h1{font-size:clamp(26px,4vw,42px);margin:0;line-height:1.2}
header p,p.note{color:#adc2be;margin:8px 0 18px}
button,select{color:inherit;background:#213032;border:1px solid #4e6460;border-radius:7px;
 padding:7px 11px;font:inherit;cursor:pointer}
button:hover,select:hover{border-color:#78cbb8}
button[aria-pressed=true]{background:#a5e7d6;color:#122421;border-color:#a5e7d6}
.controls,.legend{display:flex;flex-wrap:wrap;gap:8px 14px;align-items:center;margin:16px 0}
.controls input{accent-color:#70d7bc;min-width:120px;max-width:260px;flex:1}
output{font:600 14px ui-monospace,monospace}
.panes{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:12px}
figure{margin:0;background:#192224;border:1px solid #304340;border-radius:9px;overflow:hidden}
figcaption{display:flex;justify-content:space-between;align-items:center;padding:7px 11px}
img{width:100%;height:auto;display:block;aspect-ratio:8/5;background:#080d0e}
table{border-collapse:collapse;max-width:100%;margin:10px 0}
th,td{border-bottom:1px solid #3b504b;padding:7px 18px;text-align:left}
td:not(:first-child){font-variant-numeric:tabular-nums}
label b{display:inline-block;width:11px;height:11px;border-radius:50%;margin-right:6px}
@media(max-width:760px){.panes{grid-template-columns:1fr} th,td{padding:6px 10px}}
</style>
<header>
 <h1>FastGS 车辆实例分割</h1>
 <p>MID360 实采停车场 · __TRAIN_VIEWS__ 张拟合帧 · 6 张留出视角</p>
</header>
<div class="controls">
 <button id="play" type="button" aria-pressed="false">播放</button>
 <label for="frame">留出帧</label><input id="frame" type="range" min="0" step="1" value="1">
 <output id="name" for="frame"></output>
</div>
<div class="panes">
 <figure><figcaption><label for="left">左侧</label><select id="left"></select></figcaption>
 <img id="leftImage" width="640" height="400" alt="左侧对比图"></figure>
 <figure><figcaption><label for="right">右侧</label><select id="right"></select></figcaption>
 <img id="rightImage" width="640" height="400" alt="右侧对比图"></figure>
</div>
<div class="legend">
 <label><b style="background:#2adcbe"></b>后方灰色 SUV</label>
 <label><b style="background:#ff9d2e"></b>前方深色 SUV</label>
</div>
<table>
 <thead><tr><th scope="col">留出轮廓</th><th scope="col">实例 mIoU</th><th scope="col">边界 F1</th></tr></thead>
 <tbody id="measures"></tbody>
</table>
<p class="note">__REFERENCE_VIEWS__ 张留出帧、每张 2 辆车，参照为逐帧人工多边形。边界容差为 3 像素。
三维标签由同一份 205,635 高斯的 FastGS E038 地图按位姿投影。
图像细化视图使用当前帧 RGB，车辆提取视图显示当前视角下的可见部分。</p>
<script>
const report = __REPORT__;
const choices = {
 rgb:'原始画面', baseline:'旧版 E049', result:'新版三维标签',
 mask:'纯实例掩码', map:'FastGS 彩色渲染', map_labels:'FastGS 彩色渲染＋标签',
 isolated1:'只看后方灰色 SUV', isolated2:'只看前方深色 SUV'
};
if(report.mean.refined) choices.refined='新版图像边缘细化';
if(report.mean.prev3d){
 choices.prev3d=report.previous_id+' 三维标签';
 choices.prevrefined=report.previous_id+' 图像边缘细化';
}
if(report.reference_on_all_frames) choices.reference='人工参考轮廓';
const frame=document.getElementById('frame'), play=document.getElementById('play');
const name=document.getElementById('name');
const picks=['left','right'].map(id=>document.getElementById(id));
frame.max=report.frames.length-1;
frame.setAttribute('aria-label','留出帧');
for(const [index,pick] of picks.entries()){
 for(const [value,title] of Object.entries(choices)){
  pick.add(new Option(title,value));
 }
  pick.value=report.mean.prev3d?(index===0?'prev3d':'result'):
    (index===0?'baseline':(report.mean.refined?'refined':'result'));
 pick.addEventListener('change',draw);
}
function draw(){
 const file=report.frames[Number(frame.value)];
 name.value=file;
 for(const pick of picks){
  const img=document.getElementById(pick.id+'Image');
  img.src=pick.value+'_'+file;
  img.alt=choices[pick.value]+' '+file;
 }
}
frame.addEventListener('input',draw);
let timer=null;
play.addEventListener('click',()=>{
 if(timer!==null){clearInterval(timer);timer=null;}
 else{timer=setInterval(()=>{frame.value=(Number(frame.value)+1)%report.frames.length;draw();},720);}
 play.textContent=timer===null?'播放':'暂停';
 play.setAttribute('aria-pressed',timer!==null);
});
for(const [key,title] of [['baseline','E049'],['prev3d',report.previous_id+' 三维标签'],
 ['result',report.experiment_id+' 三维标签'],['prevrefined',report.previous_id+' 图像边缘细化'],
 ['refined',report.experiment_id+' 图像边缘细化']]){
 if(!report.mean[key]) continue;
 const row=document.getElementById('measures').insertRow();
 const result=report.mean[key];
 for(const value of [title,...['iou','boundary_f1'].map(metric=>(100*result[metric]).toFixed(1)+'%')]){
  row.insertCell().textContent=value;
 }
}
draw();
</script>
</html>
"""


def preview(out, image_refine, compare_previous, previous_id, experiment_id):
    frame = "000451.png"
    kinds = [("rgb", "Held-out photo"), ("baseline", "E049"), ("result", "FastGS instance labels")]
    if image_refine:
        kinds[-1] = ("refined", "FastGS + RGB edge refinement")
    if compare_previous:
        kinds[1:] = [("prev3d", f"{previous_id} map labels"), ("result", f"{experiment_id} map labels")]
    canvas = Image.new("RGB", (1260, 241), "#152023")
    draw = ImageDraw.Draw(canvas)
    for i, (kind, label) in enumerate(kinds):
        x = i * 420
        draw.text((x + 10, 7), label, fill="white")
        with Image.open(out / f"{kind}_{frame}") as im:
            canvas.paste(im.crop((0, 0, 640, 330)).resize((420, 216), Image.Resampling.LANCZOS),
                         (x, 25))
    canvas.save(out / "preview.jpg", quality=95)


def main(out, reference):
    run = json.loads((out / "run.json").read_text())
    image_refine = run.get("image_refine", False)
    compare_previous = (out / f"prev3d_id_{run['test'][0]}").is_file()
    annotations = json.loads(reference.read_text())
    scores = evaluate(out, annotations, run["test"], image_refine, compare_previous)
    (out / "metrics.json").write_text(json.dumps(scores, indent=2) + "\n")
    previous_id = run.get("previous_id", "E050")
    experiment_id = run.get("experiment_id", "E051" if compare_previous else "E050")
    data = {"frames": run["test"], "mean": scores["mean"], "previous_id": previous_id,
            "experiment_id": experiment_id,
            "reference_on_all_frames": compare_previous and set(annotations) == set(run["test"])}
    page = (PAGE.replace("__REPORT__", json.dumps(data))
            .replace("__TRAIN_VIEWS__", str(len(run["fit"])))
            .replace("__REFERENCE_VIEWS__", str(len(annotations))))
    (out / "index.html").write_text(page, encoding="utf-8")
    preview(out, image_refine, compare_previous, previous_id, experiment_id)
    print(json.dumps(scores["mean"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    main(args.output, args.reference)
