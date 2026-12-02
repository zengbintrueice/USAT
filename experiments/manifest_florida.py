"""Write a manifest for the Florida scene inputs, resolving resolution and
provider from each file name so one directory can hold both grids."""
import hashlib
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE = os.path.join(ROOT, 'data', 'real', 'florida_2019')


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    man = {'hfr_archive': 'https://www.ncei.noaa.gov/data/oceans/ioos/hfradar/rtv',
           'hfr_product': 'hfr_usegc_<res>_rtv_uwls_<provider> (USEGC, RTV, UWLS)',
           'drifter_source': 'https://osmc.noaa.gov/erddap/tabledap/drifter_hourly_qc',
           'drifter_6h_source': 'https://osmc.noaa.gov/erddap/tabledap/drifter_6hour_qc',
           'files': {}}
    hf = os.path.join(BASE, 'hfr')
    for name in sorted(os.listdir(hf)):
        if not name.endswith('.nc'):
            continue
        m = re.match(r'(\d{12})_hfr_usegc_(\dk?m)_rtv_uwls_(\w+)\.nc', name)
        rec = {'bytes': os.path.getsize(os.path.join(hf, name)),
               'sha256': sha(os.path.join(hf, name))}
        if m:
            rec.update(res=m.group(2), provider=m.group(3))
        man['files'][f'hfr/{name}'] = rec
    for name in sorted(os.listdir(BASE)):
        if name.endswith(('.csv', '.json')):
            man['files'][name] = {'bytes': os.path.getsize(os.path.join(BASE, name)),
                                  'sha256': sha(os.path.join(BASE, name))}
    with open(os.path.join(BASE, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(man, f, indent=2)

    n2 = sum(1 for k, v in man['files'].items() if v.get('res') == '2km')
    n6 = sum(1 for k, v in man['files'].items() if v.get('res') == '6km')
    print(f'{n2} files at 2 km, {n6} at 6 km, {len(man["files"])} entries total')


if __name__ == '__main__':
    main()
