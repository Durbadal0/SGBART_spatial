#!/usr/bin/env python3
"""Build derived/pwsid_to_county_fips.csv : UCMR5 system -> county FIPS.
Requires sdwis/SDWA_GEOGRAPHIC_AREAS.csv (EPA SDWIS/ECHO national download)."""
import csv, collections, os
H = os.path.dirname(os.path.abspath(__file__))
st2fips = {}
for r in csv.DictReader(open(os.path.join(H, '..', '07_geography_adjacency', 'county_fips_names.csv'))):
    if ', ' in r['name']: st2fips.setdefault(r['name'].rsplit(', ', 1)[1].strip(), r['fips'][:2])
pws = set()
with open(os.path.join(H, 'raw', 'UCMR5_All.txt'), newline='', encoding='utf-8', errors='replace') as f:
    for row in csv.DictReader(f, delimiter='\t'): pws.add(row['PWSID'])
m = collections.defaultdict(set); names = {}
with open(os.path.join(H, 'sdwis', 'SDWA_GEOGRAPHIC_AREAS.csv'), newline='', encoding='utf-8', errors='replace') as f:
    for r in csv.DictReader(f):
        p = r['PWSID']
        if p not in pws or r['AREA_TYPE_CODE'] != 'CN': continue
        # STATE_SERVED is blank in this file; the state is the PWSID prefix (SDWIS convention)
        s = st2fips.get(p[:2].upper()); c = (r['ANSI_ENTITY_CODE'] or '').strip()
        if s and c and c.isdigit():
            fips = s + c.zfill(3); m[p].add(fips); names[fips] = r['COUNTY_SERVED']
prim = {p: sorted(v)[0] for p, v in m.items()}
cc = collections.Counter(prim.values()); v = sorted(cc.values()); L = len(cc)
print(f"systems {len(pws)} | matched {len(m)} ({len(m)/len(pws):.1%}) | single-county {sum(1 for x in m.values() if len(x)==1)}")
print(f"L={L}  n/L={len(prim)/L:.2f}  median={v[L//2]} max={max(v)}")
os.makedirs(os.path.join(H, 'derived'), exist_ok=True)
with open(os.path.join(H, 'derived', 'pwsid_to_county_fips.csv'), 'w', newline='') as f:
    w = csv.writer(f); w.writerow(['PWSID','county_fips_primary','county_name_primary','n_counties_served','all_county_fips'])
    for p in sorted(m): w.writerow([p, prim[p], names.get(prim[p], ''), len(m[p]), ';'.join(sorted(m[p]))])
