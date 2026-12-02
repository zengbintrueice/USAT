"""Turn the Zenodo Sentinel-1 pixel masks into compact crops for the simulator.

The archive holds 1201 binary 2048x2048 TIFF masks.  Only a subset is useful
for a 2 km domain: the slick has to occupy a few per cent of the patch, be
one connected body, and have an aspect ratio in the range reported by the
PANGAEA annotation table.  This script measures every mask, keeps the ones
that qualify, and stores a 256x256 crop per candidate so the simulator never
has to touch the 4.8 GB of TIFFs again.
"""
import glob
import json
import os
import sys

import numpy as np
from PIL import Image

Image.MAX_IMAGE_PIXELS = None
ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC = os.path.join(ROOT, "data", "real", "masks_oil", "Mask_oil")
OUT = os.path.join(ROOT, "data", "real", "mask_fields.npz")
STATS = os.path.join(ROOT, "data", "real", "mask_fields.json")


def describe(mask):
    """Return area fraction, bounding box and axis lengths of the largest body."""
    from scipy import ndimage
    lab, n = ndimage.label(mask)
    if n == 0:
        return None
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    body = lab == k
    ys, xs = np.where(body)
    h = ys.max() - ys.min() + 1
    w = xs.max() - xs.min() + 1
    frac = body.sum() / mask.size
    # orientation from second moments
    yy, xx = np.mgrid[0:mask.shape[0], 0:mask.shape[1]]
    cy, cx = ys.mean(), xs.mean()
    mxx = ((xx - cx) ** 2 * body).sum() / body.sum()
    myy = ((yy - cy) ** 2 * body).sum() / body.sum()
    mxy = ((xx - cx) * (yy - cy) * body).sum() / body.sum()
    cov = np.array([[mxx, mxy], [mxy, myy]])
    ev = np.linalg.eigvalsh(cov)
    major = 4 * np.sqrt(max(ev[1], 1e-9))
    minor = 4 * np.sqrt(max(ev[0], 1e-9))
    return dict(frac=float(frac), bbox=(int(xs.min()), int(ys.min()), int(w), int(h)),
                major=float(major), minor=float(minor),
                aspect=float(major / max(minor, 1e-9)), body=body)


def main():
    files = sorted(glob.glob(os.path.join(SRC, "*.tif")))
    rows, cands, crops = [], [], {}
    for f in files:
        name = os.path.basename(f)
        try:
            m = np.array(Image.open(f)) > 0
        except Exception as e:  # pragma: no cover
            print("skip", name, e)
            continue
        d = describe(m)
        if d is None:
            continue
        rows.append(dict(name=name, frac=d["frac"], major=d["major"],
                         minor=d["minor"], aspect=d["aspect"]))
        # Keep slicks that are big enough to be a target but small enough to
        # leave searchable water, with an elongation typical of the dataset.
        if 0.012 <= d["frac"] <= 0.09 and 1.15 <= d["aspect"] <= 2.6:
            x, y, w, h = d["bbox"]
            body = d["body"]
            # pad the crop so the slick sits inside water
            pad = int(0.35 * max(w, h))
            x0, y0 = max(0, x - pad), max(0, y - pad)
            x1, y1 = min(body.shape[1], x + w + pad), min(body.shape[0], y + h + pad)
            crop = body[y0:y1, x0:x1]
            im = Image.fromarray((crop * 255).astype(np.uint8)).resize((256, 256), Image.BILINEAR)
            arr = (np.array(im) > 127)
            key = os.path.splitext(name)[0]
            crops[key] = arr
            cands.append(dict(name=name, frac=d["frac"], major=d["major"],
                              minor=d["minor"], aspect=d["aspect"], key=key))
    np.savez_compressed(OUT, **crops)
    with open(STATS, "w") as fh:
        json.dump(dict(total=len(rows), kept=cands,
                       all_rows=rows), fh, indent=1)
    print(f"{len(rows)} masks measured, {len(cands)} kept -> {OUT}")


if __name__ == "__main__":
    main()
