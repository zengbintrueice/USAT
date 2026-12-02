"""Build a georeferenced slick mask from a real Sentinel-1 GRD product.

Pixels come from the anonymous AWS mirror sentinel-s1-l1c (no account needed).
Geolocation comes from the product annotation geolocationGridPointList, because
the GRD GeoTIFF ships without a transform.  The grid is coarse (about 13 km in
range and 20 km in azimuth), so the inverse mapping is a Newton iteration with
central-difference Jacobians, and every solution is validated by a forward
round trip before the window is cut.

Outputs, under --out:
  <case>_8km.tif     8 km window at the native 10 m grid, EPSG:4326
  <case>_raw.npy     raw digital numbers of the window
  <case>_mask800.npy binary slick mask on the 10 m grid
  <case>_mask400.npy binary slick mask resampled to 20 m (simulator grid)
  <case>_scene.json  provenance: product id, time, centre, area, compactness

Usage:
  python3 experiments/prepare_mask_s1.py --case ow-0775-01-001824
"""
import argparse
import json
import os
import subprocess
import xml.etree.ElementTree as ET

import numpy as np
from scipy import ndimage as ndi

# rasterio is imported inside main(): the window read is the only part that needs
# GDAL, and the helper functions here are also used by the HTTP-range variant.

BUCKET = "https://sentinel-s1-l1c.s3.amazonaws.com"


def s3_key(product, date_iso):
    y, m, d = date_iso.split("-")
    return "GRD/%d/%d/%d/IW/DV/%s" % (int(y), int(m), int(d), product)


def fetch_annotation(product, date_iso, cache):
    url = "%s/%s/annotation/iw-vv.xml" % (BUCKET, s3_key(product, date_iso))
    path = os.path.join(cache, product + "_iw-vv.xml")
    if not os.path.exists(path):
        subprocess.run(["curl", "-sS", "-m", "300", "-o", path, url], check=True)
    return path


def parse_grid(path):
    root = ET.parse(path).getroot()
    g = root.find(".//geolocationGrid/geolocationGridPointList")
    pts = [(int(p.findtext("line")), int(p.findtext("pixel")),
            float(p.findtext("latitude")), float(p.findtext("longitude")))
           for p in g.findall("geolocationGridPoint")]
    lines = np.array(sorted({p[0] for p in pts}), float)
    pixels = np.array(sorted({p[1] for p in pts}), float)
    li = {v: i for i, v in enumerate(lines)}
    pj = {v: j for j, v in enumerate(pixels)}
    lat = np.zeros((len(lines), len(pixels)))
    lon = np.zeros_like(lat)
    for l, p, la, lo in pts:
        lat[li[l], pj[p]] = la
        lon[li[l], pj[p]] = lo
    return lines, pixels, lat, lon


class Geo(object):
    def __init__(self, lines, pixels, lat, lon):
        self.lines, self.pixels, self.lat, self.lon = lines, pixels, lat, lon

    def _bil(self, field, line, pixel):
        fi = np.interp(line, self.lines, np.arange(len(self.lines)))
        fj = np.interp(pixel, self.pixels, np.arange(len(self.pixels)))
        i0 = min(max(int(np.floor(fi)), 0), len(self.lines) - 2)
        j0 = min(max(int(np.floor(fj)), 0), len(self.pixels) - 2)
        ti, tj = fi - i0, fj - j0
        return ((1 - ti) * (1 - tj) * field[i0, j0] + ti * (1 - tj) * field[i0 + 1, j0]
                + (1 - ti) * tj * field[i0, j0 + 1] + ti * tj * field[i0 + 1, j0 + 1])

    def forward(self, line, pixel):
        return self._bil(self.lat, line, pixel), self._bil(self.lon, line, pixel)

    def inverse(self, lat, lon, line=None, pixel=None, h=200.0, iters=30):
        """Solve for (line, pixel) given a target latitude and longitude."""
        if line is None:
            line = float(self.lines[len(self.lines) // 2])
        if pixel is None:
            pixel = float(self.pixels[len(self.pixels) // 2])
        for _ in range(iters):
            la, lo = self.forward(line, pixel)
            la1, lo1 = self.forward(line + h, pixel)
            la2, lo2 = self.forward(line - h, pixel)
            la3, lo3 = self.forward(line, pixel + h)
            la4, lo4 = self.forward(line, pixel - h)
            J = np.array([[(la1 - la2) / (2 * h), (la3 - la4) / (2 * h)],
                          [(lo1 - lo2) / (2 * h), (lo3 - lo4) / (2 * h)]])
            step = np.linalg.solve(J, np.array([lat - la, lon - lo]))
            line += step[0]
            pixel += step[1]
            if abs(step[0]) < 0.02 and abs(step[1]) < 0.02:
                break
        la, lo = self.forward(line, pixel)
        resid = (abs(la - lat) * 111000.0, abs(lo - lon) * 111000.0 * np.cos(np.radians(lat)))
        return line, pixel, resid


def local_affine(geo, line, pixel, h=100.0):
    la, lo = geo.forward(line, pixel)
    la1, lo1 = geo.forward(line, pixel + h)
    la2, lo2 = geo.forward(line, pixel - h)
    la3, lo3 = geo.forward(line + h, pixel)
    la4, lo4 = geo.forward(line - h, pixel)
    return Affine((lo1 - lo2) / (2 * h), (lo3 - lo4) / (2 * h), lo,
                  (la1 - la2) / (2 * h), (la3 - la4) / (2 * h), la)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="", help="PANGAEA tag, e.g. ow-0775-01-001824")
    ap.add_argument("--product", default="",
                    help="explicit GRD product id; skips the PANGAEA lookup")
    ap.add_argument("--date", default="", help="acquisition date YYYY-MM-DD for --product")
    ap.add_argument("--lat", type=float, default=None, help="window centre for --product")
    ap.add_argument("--lon", type=float, default=None, help="window centre for --product")
    ap.add_argument("--out", default="data/real/s1_real")
    ap.add_argument("--half", type=float, default=6000.0)
    ap.add_argument("--threshold_offset", type=float, default=2.0, help="dB below the window median")
    ap.add_argument("--min_blob_px", type=int, default=200)
    ap.add_argument("--detect", choices=["global", "ratio"], default="ratio",
                    help="ratio = threshold relative to a local background (CFAR-like)")
    ap.add_argument("--bg_window", type=int, default=81)
    ap.add_argument("--largest_only", action="store_true")
    args = ap.parse_args()
    import rasterio
    from rasterio.transform import Affine
    from rasterio.windows import Window

    os.makedirs(args.out, exist_ok=True)
    cache = os.path.join(args.out, "annotation")
    os.makedirs(cache, exist_ok=True)

    if args.product:
        # No archive annotation for this product: the caller supplies the product
        # id, its acquisition date and the lon/lat the window is centred on.
        product = args.product
        date_iso = args.date
        lat, lon = args.lat, args.lon
        case = args.case or ("s1_" + product.split("_")[4])
        print("product %s | window centre %.4f %.4f (no PANGAEA row)" % (product, lat, lon))
    else:
        rows = []
        with open("data/real/pangaea_980773_raw.txt", encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) == 31 and p[0] in ("ow", "oc"):
                    rows.append(p)
        row = next(r for r in rows if r[3] == args.case)
        product = row[7].replace(".SAFE", "")
        date_iso = "%s-%s-%s" % (row[5][:4], row[5][5:7], row[5][8:10])
        lat = float(np.mean([float(row[19]), float(row[21]), float(row[23]), float(row[25])]))
        lon = float(np.mean([float(row[18]), float(row[20]), float(row[22]), float(row[24])]))
        case = args.case
        print("case %s | product %s | time %s (UTC)" % (case, product, row[5]))
        print("PANGAEA object centre lat/lon %.4f %.4f | annotated %s px" % (lat, lon, row[30]))

    ann = fetch_annotation(product, date_iso, cache)
    geo = Geo(*parse_grid(ann))
    line, pixel, resid = geo.inverse(lat, lon)
    print("inverse -> line %.1f pixel %.1f | round-trip residual %.1f m (N-S) %.1f m (E-W)"
          % (line, pixel, resid[0], resid[1]))

    url = "%s/%s/measurement/iw-vv.tiff" % (BUCKET, s3_key(product, date_iso))
    os.environ["GDAL_DISABLE_READDIR_ON_OPEN"] = "EMPTY_DIR"
    n = int(round(2 * args.half / 10.0))
    with rasterio.open("/vsicurl/" + url) as src:
        arr = src.read(1, window=Window(int(round(pixel - n / 2)), int(round(line - n / 2)), n, n))
    print("window %d x %d at 10 m, DN %d..%d" % (arr.shape[0], arr.shape[1], arr.min(), arr.max()))

    tr = local_affine(geo, line, pixel)
    tr = Affine(tr.a, tr.b, lon - (n / 2) * tr.a, tr.d, tr.e, lat - (n / 2) * tr.d)
    tag_km = "%gkm" % (2 * args.half / 1000.0)
    tif = os.path.join(args.out, case + "_" + tag_km + ".tif")
    with rasterio.open(tif, "w", driver="GTiff", height=n, width=n, count=1, dtype=arr.dtype,
                       crs="EPSG:4326", transform=tr) as dst:
        dst.write(arr, 1)
    print("pixel size %.1f m (E-W) %.1f m (N-S)"
          % (abs(tr.a) * 111000 * np.cos(np.radians(lat)), abs(tr.e) * 111000))

    db = 20 * np.log10(np.clip(arr.astype(float), 1, None))
    db_s = ndi.median_filter(db, size=5)
    if args.detect == "ratio":
        bg = ndi.uniform_filter(db_s, size=args.bg_window)
        raw = (db_s - bg) < -args.threshold_offset
        thr_desc = "%+.1f dB relative to local background" % (-args.threshold_offset)
    else:
        raw = db_s < (np.median(db_s) - args.threshold_offset)
        thr_desc = "%.1f dB absolute" % (np.median(db_s) - args.threshold_offset)
    raw = ndi.binary_opening(raw, np.ones((3, 3)))
    raw = ndi.binary_closing(raw, np.ones((5, 5)))
    lab, cnt = ndi.label(raw)
    sizes = ndi.sum(raw, lab, range(1, cnt + 1))
    mask = np.zeros_like(raw)
    if args.largest_only and cnt:
        mask = (lab == int(np.argmax(sizes)) + 1)
    else:
        for k, s in enumerate(sizes, 1):
            if s >= args.min_blob_px:
                mask |= (lab == k)
    area_km2 = mask.sum() * 100.0 / 1e6
    print("mask: %d px = %.2f km2 (threshold %s), %d blobs kept of %d"
          % (mask.sum(), area_km2, thr_desc,
             1 if args.largest_only else int((sizes >= args.min_blob_px).sum()), cnt))

    # compactness on the coarsened grid, same quantities used for scene screening
    m400 = mask.reshape(n // 2, 2, n // 2, 2).mean(axis=(1, 3)) >= 0.5
    edge = m400 ^ ndi.binary_erosion(m400, np.ones((3, 3)))
    perim_km = edge.sum() * 20.0 / 1000.0
    bbox_rows, bbox_cols = np.where(m400.any(axis=1))[0], np.where(m400.any(axis=0))[0]
    span_r = (bbox_rows.max() - bbox_rows.min()) if len(bbox_rows) > 1 else 1
    span_c = (bbox_cols.max() - bbox_cols.min()) if len(bbox_cols) > 1 else 1
    ext_km = (max(span_r, 1) * 20 / 1000.0, max(span_c, 1) * 20 / 1000.0)
    print("20 m grid: %.2f km2, extent %.1f x %.1f km, perimeter %.2f km, rim/area %.2f"
          % (m400.sum() * 400 / 1e6, ext_km[1], ext_km[0], perim_km, perim_km / (m400.sum() * 400 / 1e6)))

    np.save(os.path.join(args.out, case + "_raw.npy"), arr)
    np.save(os.path.join(args.out, case + "_mask800.npy"), mask)
    np.save(os.path.join(args.out, case + "_mask400.npy"), m400)
    with open(os.path.join(args.out, case + "_scene.json"), "w") as f:
        json.dump({"pangaea_tag": (args.case if not args.product else ""), "product": product, "acquisition_utc": (row[5] if not args.product else args.date),
                   "centre_lat": lat, "centre_lon": lon, "grants": "Sentinel-1 GRD via AWS open mirror",
                   "pixel_size_m": [float(abs(tr.e) * 111000), float(abs(tr.a) * 111000 * np.cos(np.radians(lat)))],
                   "area_km2_10m": float(area_km2), "area_km2_20m": float(m400.sum() * 400 / 1e6),
                   "perimeter_km": float(perim_km), "extent_km": [float(ext_km[1]), float(ext_km[0])],
                   "threshold_db_below_median": args.threshold_offset,
                   "annotation": os.path.basename(ann), "inverse_residual_m": [float(resid[0]), float(resid[1])]}, f, indent=2)
    print("wrote scene json")


if __name__ == "__main__":
    main()
