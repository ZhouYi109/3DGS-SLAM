"""Extract RGB frames without changing the lens model or the original time stamps."""
from pathlib import Path
import csv
import rosbag
from PIL import Image

dest = Path('E035/images')
dest.mkdir(parents=True, exist_ok=True)
with rosbag.Bag('../datasets/mid360/mid360-outdoor-1.bag') as bag, (dest.parent/'frames.csv').open('w') as out:
    writer = csv.writer(out)
    writer.writerow(['file', 'index', 'seq', 'stamp_ns'])
    for i, (_, m, _) in enumerate(bag.read_messages(topics=['/left_camera/image'])):
        if i % 4:
            continue
        assert (m.encoding, m.width, m.height) == ('rgb8', 640, 512)
        name = f'{i:06d}.png'
        Image.frombytes('RGB', (640, 512), m.data, 'raw', 'RGB', m.step).save(dest/name, compress_level=1)
        writer.writerow([name, i, m.header.seq, m.header.stamp.to_nsec()])
print(i+1, 'source frames,', len(list(dest.glob('*.png'))), 'selected')
