"""Encode and build the offline E053 sequence viewer."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess


FPS = 10


def encode(executable, frames, output):
    command = [str(executable), "-hide_banner", "-loglevel", "error", "-y",
               "-f", "image2pipe", "-framerate", str(FPS), "-vcodec", "mjpeg", "-i", "-",
               "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "21", "-pix_fmt", "yuv420p",
               "-movflags", "+faststart", str(output)]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        with process.stdin:
            for path in frames:
                with path.open("rb") as image:
                    shutil.copyfileobj(image, process.stdin)
        if process.wait():
            raise RuntimeError(f"Encoding failed: {output}")


PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MID360 全序列 · FastGS 实例分割</title>
<style>
:root{color-scheme:dark;background:#11191b;color:#edf5f2;font:16px/1.5 system-ui,sans-serif}
body{max-width:1280px;margin:auto;padding:24px clamp(14px,3vw,32px) 36px}
h1{margin:0;font-size:clamp(25px,4vw,40px);line-height:1.2}
p{color:#b7cac6;margin:8px 0 17px}
.controls{display:flex;align-items:center;gap:8px;flex-wrap:wrap;margin:14px 0}
button{font:inherit;color:inherit;background:#233537;border:1px solid #56716a;border-radius:7px;
 padding:7px 12px;cursor:pointer}
button[aria-pressed=true]{background:#a7e1d3;color:#122622}
video{display:block;width:100%;aspect-ratio:1280/430;background:#0b1112;border-radius:8px}
output{color:#b7cac6;font:500 14px ui-monospace,monospace;margin-left:auto}
a{color:#a7e1d3}
</style>
<h1>MID360 全序列实例分割</h1>
<p>左侧为原图，右侧为 FastGS 实例投影。相同颜色对应同一地图实例 ID。</p>
<div class="controls">
 <button id="full" aria-pressed="true" type="button">全序列 · 1,323 帧</button>
 <button id="held" aria-pressed="false" type="button">只看留出 · 166 帧</button>
 <output id="frame" aria-live="off"></output>
</div>
<video id="player" controls playsinline preload="metadata" poster="poster.jpg" src="sequence.mp4"></video>
<nav class="controls" aria-label="跳到代表帧" id="jumps"></nav>
<p>1,157 张训练帧用于实例融合，166 张留出帧仅做投影。停车场两辆 SUV
沿用 <a href="../E052/index.html">E052 精细标签</a>。分割结果叠加在原始画面，用于观察轮廓和实例 ID。</p>
<script>
const data=__DATA__;
const player=document.getElementById('player'), frame=document.getElementById('frame');
const full=document.getElementById('full'), held=document.getElementById('held');
let mode='full';
function visibleFrames(){return mode==='full'?data.full:data.held;}
function nearest(name){
 const frames=visibleFrames();
 let index=frames.findIndex(frame=>frame>=name);
 return index<0?frames.length-1:index;
}
function current(){return visibleFrames()[Math.min(visibleFrames().length-1,Math.floor(player.currentTime*data.fps))];}
function showFrame(){frame.value=current()||'';}
function changeMode(next){
 if(next===mode)return;
 const name=current(), playing=!player.paused;
 mode=next;
 full.setAttribute('aria-pressed',mode==='full'); held.setAttribute('aria-pressed',mode==='held');
 player.addEventListener('loadedmetadata',()=>{
  player.currentTime=nearest(name)/data.fps;
  if(playing)player.play().catch(()=>{});
  showFrame();
 },{once:true});
 player.src=mode==='full'?'sequence.mp4':'heldout.mp4';
 showFrame();
}
full.addEventListener('click',()=>changeMode('full'));
held.addEventListener('click',()=>changeMode('held'));
player.addEventListener('timeupdate',showFrame);
for(const [title,name] of data.chapters){
 const button=document.createElement('button');
 button.type='button'; button.textContent=title;
 button.addEventListener('click',()=>{
  player.currentTime=nearest(name)/data.fps;
  showFrame();
 });
 document.getElementById('jumps').append(button);
}
showFrame();
</script>
</html>
"""


def main(directory, ffmpeg):
    report = json.loads((directory / "run.json").read_text(encoding="utf-8"))
    records = report["views"]
    full = [record["name"] for record in records]
    selected = [i for i, record in enumerate(records) if record["heldout"]]
    paths = [directory / "frames" / f"{i:06}.jpg" for i in range(len(records))]
    if len(paths) != 1323 or len(selected) != 166 or not all(path.is_file() for path in paths):
        raise ValueError("Incomplete E053 render export")
    encode(ffmpeg, paths, directory / "sequence.mp4")
    encode(ffmpeg, [paths[i] for i in selected], directory / "heldout.mp4")
    parking = full.index("000443.png")
    shutil.copyfile(paths[parking], directory / "poster.jpg")
    chapter_indices = (0, len(full) // 4, parking, len(full) // 2, len(full) * 3 // 4, len(full) - 1)
    metrics = dict(fps=FPS, full=full, held=[full[i] for i in selected],
                   chapters=[("停车场 · " + full[i][:6] if i == parking else "帧 " + full[i][:6], full[i])
                             for i in chapter_indices])
    (directory / "index.html").write_text(PAGE.replace("__DATA__", json.dumps(metrics, ensure_ascii=False)),
                                         encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--ffmpeg", default="ffmpeg")
    args = parser.parse_args()
    main(args.directory, args.ffmpeg)
