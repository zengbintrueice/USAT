"""Build real-scale scene crops (Stage 1) from the Zenodo mask archive.

The archived masks are 2048 px wide at a documented 10 m per pixel, so each
one covers 20.48 km.  The 2 km work grid used for the controlled experiments
was produced by shrinking that patch to ~51 px, i.e. by compressing 20 km into
1 km.  This script keeps the real ground sample distance: it crops an 8 km
window (800 px) around the largest annotated body, keeps *every* connected body
inside that window instead of only the largest, and decimates the result by 2
to the 20 m work grid.

Output (read by src/env/real_field.py):
  data/real/mask_fields_scale.npz   bool arrays, 400 x 400, 20 m cells
  data/real/mask_fields_scale.json  per-scene meta: area, body count, bodies

Nothing here touches the old mask_fields.npz / mask_fields.json.
"""
import glob
import json
import os

import numpy as np
from PIL import Image
from scipy import ndimage

Image.MAX_IMAGE_PIXELS = None
ROOT = os.path.join(os.path.dirname(__file__), "..")
SRC = os.path.join(ROOT, "data", "real", "masks_oil", "Mask_oil")
OUT_NPZ = os.path.join(ROOT, "data", "real", "mask_fields_scale.npz")
OUT_JSON = os.path.join(ROOT, "data", "real", "mask_fields_scale.json")

SOURCE_GSD_M = 10.0          # documented by the dataset, not by the mask file
WORK_GSD_M = 20.0            # 2 x 2 decimation: same physics, half the cells
SCENE_PX = 800               # 800 px x 10 m = 8 km
CROP_CELLS = SCENE_PX // 2   # 400 cells at 20 m

# Real-scale scenes.  The controlled 2 km experiments used 00555 / 00423 /
# 00554 / 01224, whose footprints fill 41 % of an 8 km window (detection would
# be trivial: almost every sample is oil).  Stage 1 therefore reselects, one
# scene per regime of body multiplicity:
# Screening rule: 2-10 km2 of oil, bounding box <= 4 km in both directions,
# fill ratio >= 0.3.  Only 20 of the 1200 archived masks pass.  The rest are
# filament networks that span the whole window: translating them by several
# hundred metres barely changes the overlap, so the displacement is not
# identifiable from the shape at all.
#   00011  5.05 km2, 3.6 x 3.2 km, fill 0.43
#   00715  2.82 km2, 3.2 x 2.8 km, fill 0.57 -- DROPPED: near-circular,
#   only 5.0 km of rim for 5 km2 of oil (rim/area 1.0), so a 30 min mission
#   never crosses a boundary and collects no negative evidence.
#   00493  3.51 km2, 3.2 x 2.5 km, fill 0.44, rim 9.4 km, rim/area 2.7
#   00260  3.10 km2, 2.6 x 2.4 km, fill 0.49
#   00630  2.35 km2, 3.3 x 1.2 km, fill 0.61
KEYS = ["00011", "00493", "00260", "00630"]


def _largest_body_centre(mask):
    lab, n = ndimage.label(mask, structure=np.ones((3, 3)))
    if n == 0:
        return mask.shape[0] // 2, mask.shape[1] // 2
    sizes = ndimage.sum(mask, lab, range(1, n + 1))
    k = int(np.argmax(sizes)) + 1
    cy, cx = ndimage.center_of_mass(lab == k)
    return int(round(cy)), int(round(cx))


def _crop_window(cy, cx, size, h, w):
    """Crop window of `size` px centred on (cy, cx), pushed back inside."""
    y0 = min(max(0, cy - size // 2), h - size)
    x0 = min(max(0, cx - size // 2), w - size)
    return y0, y0 + size, x0, x0 + size


def _decimate(mask, factor=2):
    """Block-mean decimation: a cell is oil if at least half its pixels are."""
    h, w = mask.shape
    h2, w2 = h // factor, w // factor
    out = mask[:h2 * factor, :w2 * factor].astype(np.float32)
    out = out.reshape(h2, factor, w2, factor).mean(axis=(1, 3))
    return out >= 0.5


def describe(crop):
    lab, n = ndimage.label(crop, structure=np.ones((3, 3)))
    sizes = ndimage.sum(crop, lab, range(1, n + 1))
    areas_km2 = np.sort(sizes)[::-1] * (WORK_GSD_M ** 2) / 1e6
    keep = areas_km2[areas_km2 >= max(0.5, 0.05 * areas_km2[0])]
    return dict(n_bodies=int(len(keep)),
                body_areas_km2=[round(float(a), 3) for a in keep],
                total_km2=round(float(crop.sum() * (WORK_GSD_M ** 2) / 1e6), 3),
                second_over_largest=round(float(keep[1] / keep[0]), 4) if len(keep) > 1 else 0.0)


def main():
    scenes, meta = {}, {}
    for key in KEYS:
        path = os.path.join(SRC, f"{key}.tif")
        if not os.path.exists(path):
            path = glob.glob(os.path.join(SRC, f"*{key}*.tif"))[0]
        full = np.array(Image.open(path)) > 0
        cy, cx = _largest_body_centre(full)
        y0, y1, x0, x1 = _crop_window(cy, cx, SCENE_PX, *full.shape)
        crop_px = full[y0:y1, x0:x1]
        crop = _decimate(crop_px, int(WORK_GSD_M / SOURCE_GSD_M))
        scenes[key] = crop
        info = describe(crop)
        info.update(dict(key=key, crop_px=[int(x0), int(y0), int(x1), int(y1)],
                         source_gsd_m=SOURCE_GSD_M, work_gsd_m=WORK_GSD_M,
                         scene_km=SCENE_PX * SOURCE_GSD_M / 1000.0,
                         cells=int(crop.shape[0])))
        meta[key] = info
        print(f"{key}: total={info['total_km2']} km2 bodies={info['n_bodies']} "
              f"largest={info['body_areas_km2'][:4]} second/largest="
              f"{info['second_over_largest']}")
    np.savez_compressed(OUT_NPZ, **scenes)
    with open(OUT_JSON, "w") as f:
        json.dump(meta, f, indent=1)
    print("wrote", OUT_NPZ, OUT_JSON)


if __name__ == "__main__":
    main()
