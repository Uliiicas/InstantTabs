"""Convierte el dataset COCO de Roboflow (guitar-3, b101, CC BY 4.0) en imágenes 512×512 y
máscaras de 3 canales: diapasón, trastes y cejuela. Uso: python prep.py <carpeta_coco> <salida>"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

S = 512
CH = {2: 0, 1: 1, 3: 2}  # neck → 0, fret → 1, nut → 2


def convert(split_dir: Path, out: Path):
    d = json.loads((split_dir / "_annotations.coco.json").read_text())
    by_img = {}
    for a in d["annotations"]:
        by_img.setdefault(a["image_id"], []).append(a)
    imgs, masks = [], []
    for im in d["images"]:
        img = Image.open(split_dir / im["file_name"]).convert("RGB")
        sx, sy = S / im["width"], S / im["height"]
        chans = [Image.new("L", (S, S), 0) for _ in range(3)]
        for a in by_img.get(im["id"], []):
            c = CH.get(a["category_id"])
            if c is None:
                continue
            dr = ImageDraw.Draw(chans[c])
            for seg in a["segmentation"]:
                pts = [(seg[i] * sx, seg[i + 1] * sy) for i in range(0, len(seg) - 1, 2)]
                if len(pts) < 3:
                    continue
                dr.polygon(pts, fill=255)
                if c > 0:  # trastes y cejuela son finos: se engrosan para que no desaparezcan
                    dr.line(pts + [pts[0]], fill=255, width=3)
        imgs.append(np.asarray(img.resize((S, S), Image.BILINEAR)))
        masks.append(np.stack([np.asarray(ch) > 127 for ch in chans], -1))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, images=np.stack(imgs), masks=np.packbits(np.stack(masks), axis=-1))
    print(out, len(imgs))


if __name__ == "__main__":
    src, dst = Path(sys.argv[1]), Path(sys.argv[2])
    for split in ("train", "valid", "test"):
        convert(src / split, dst / f"{split}.npz")
