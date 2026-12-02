"""Fetch the hourly drifter fixes used as the truth in the Florida scene.

The scene scores the fleet against the displacement of a drifting buoy rather
than against the transport product, so this file is an input of the scene, not
a diagnostic: build_florida_scene.py reads the 12:00 and 13:00 UTC fixes of
2019-02-06 from it.

Source: NOAA OSMC ERDDAP, table drifter_hourly_qc (quality controlled, hourly).
The query below reproduces data/real/florida_2019/drifter_hourly_20190201_08.csv
byte for byte (sha256 in manifest.json); the box is the scene box grown by half
a degree of latitude at the southern edge so that the buoy track is followed
from where it enters the domain.
"""
import hashlib
import io
import json
import os

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, 'data', 'real', 'florida_2019')
OUT = os.path.join(BASE, 'drifter_hourly_20190201_08.csv')

BASE_URL = ('https://osmc.noaa.gov/erddap/tabledap/drifter_hourly_qc.csv?'
            'ID,time,latitude,longitude,ve,vn,err_lat,err_lon,drogue_lost_date')
QUERY = {
    'time>=': '2019-02-01T00:00:00Z',
    'time<': '2019-02-09T00:00:00Z',
    'latitude>=': '24.79',
    'latitude<=': '26.9',
    'longitude>=': '-80.6',
    'longitude<=': '-79.2',
}


def main():
    os.makedirs(BASE, exist_ok=True)
    url = BASE_URL + ''.join(f'&{k}{v}' for k, v in QUERY.items())
    r = requests.get(url, timeout=180)
    r.raise_for_status()
    text = r.text
    rows = len(text.splitlines()) - 2          # header + units row
    if rows < 150:
        raise SystemExit(f'only {rows} rows, expected about 169')
    io.open(OUT, 'w', encoding='utf-8', newline='').write(text)
    sha = hashlib.sha256(text.encode('utf-8')).hexdigest()
    print(f'wrote {OUT}: {rows} rows, sha256 {sha}')

    mp = os.path.join(BASE, 'manifest.json')
    if os.path.exists(mp):
        m = json.load(open(mp))
        m['drifter_hourly'] = {'file': os.path.basename(OUT), 'url': url,
                               'rows': rows, 'sha256': sha}
        json.dump(m, open(mp, 'w'), indent=1)
        print('manifest: drifter_hourly entry updated')


if __name__ == '__main__':
    main()
