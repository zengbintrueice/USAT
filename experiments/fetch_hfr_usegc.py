"""Download the USEGC 2 km RTV hourly product for one window from the NCEI archive.

The archive keeps one netCDF per hour per provider; this pulls the SIO files, which
are the UCSD product the paper's ERDDAP dataset (ucsdHfrE2) also served. Files are
written next to a manifest so a rerun can tell what came from where.
"""
import hashlib
import json
import os
import sys
import time
import urllib.request
from datetime import datetime, timedelta

ROOT = 'https://www.ncei.noaa.gov/data/oceans/ioos/hfradar/rtv'
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'data', 'real', 'florida_2019', 'hfr')
PROVIDER = 'SIO'


def main(start, end, provider=PROVIDER, res='2km'):
    os.makedirs(OUT, exist_ok=True)
    t = datetime.fromisoformat(start)
    stop = datetime.fromisoformat(end)
    done, skipped, failed = [], [], []
    while t <= stop:
        name = f'{t:%Y%m%d%H%M}_hfr_usegc_{res}_rtv_uwls_{provider}.nc'
        rel = f'{t:%Y/%Y%m}'
        url = f'{ROOT}/{rel}/USEGC/{name}'
        path = os.path.join(OUT, name)
        if os.path.exists(path) and os.path.getsize(path) > 50000:
            skipped.append(name)
        else:
            try:
                with urllib.request.urlopen(url, timeout=60) as r:
                    data = r.read()
                with open(path + '.part', 'wb') as f:
                    f.write(data)
                os.replace(path + '.part', path)
                done.append(name)
            except Exception as exc:  # keep going; the window may have holes
                failed.append((name, str(exc)))
        t += timedelta(hours=1)
        time.sleep(0.15)

    man = {}
    for name in sorted(os.listdir(OUT)):
        if not name.endswith('.nc'):
            continue
        p = os.path.join(OUT, name)
        man[name] = {'bytes': os.path.getsize(p),
                     'sha256': hashlib.sha256(open(p, 'rb').read()).hexdigest()}
    with open(os.path.join(OUT, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump({'source': ROOT, 'provider': provider, 'res': res, 'window': [start, end],
                   'files': man}, f, indent=2)
    print(f'downloaded {len(done)}, already present {len(skipped)}, failed {len(failed)}')
    for n, e in failed[:10]:
        print('  failed', n, e)
    print(f'{len(man)} files in {OUT} (resolution {res})')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else '2019-02-01T00:00',
         sys.argv[2] if len(sys.argv) > 2 else '2019-02-08T23:00',
         sys.argv[3] if len(sys.argv) > 3 else PROVIDER,
         sys.argv[4] if len(sys.argv) > 4 else '2km')
