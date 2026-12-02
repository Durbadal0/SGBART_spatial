#!/usr/bin/env python3
"""Build the UCMR 5 analysis data set for SG-BART from the raw public files.

    python3 build_data.py            # rebuilds every output in this folder

Standard library + numpy.  Deterministic: no randomness, every ordering is a sort.
Inputs: raw public files under data/raw/ (or the directory in $UCMR5_RAW), see README.md:
EPA UCMR 5 results and additional data elements, SDWIS system / facility / geographic-area
exports, CDC PLACES 2025 county data, and a county adjacency edge list with county names.

Unit        : one public water system (PWSID) in the 50 states + DC with a county.
Outcomes    : Y_ik = 1 if ANY UCMR 5 result of contaminant k at ANY entry point of system i has
              AnalyticalResultsSign '=' (a value at or above the UCMR 5 MRL).  K = 9.
Areal unit  : primary county s_i (SDWIS geographic areas, AREA_TYPE_CODE = CN; the lowest FIPS
              when a system serves several counties).
Covariates  : four exposure groups (G1..G4) and a confounder block c, written group-contiguous with
              the confounders last (the column layout ../cpp/app_fit.cpp expects).

Outputs (this folder):
    X.csv  groups.csv  Y.csv  meta.csv  counties.csv  adjacency.csv  area.csv  L.csv
    column_dictionary.csv  X_excluded.csv  data_summary.txt (the build log)
"""
import csv
import collections
import datetime
import math
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.environ.get('UCMR5_RAW', os.path.join(HERE, 'raw'))   # raw public files, see README.md
D04 = os.path.join(RAW, '04_epa_ucmr5_pfas_drinking_water')
D05 = os.path.join(RAW, '05_cdc_places_ejscreen_county')
D07 = os.path.join(RAW, '07_geography_adjacency')
F_ALL = os.path.join(D04, 'raw', 'UCMR5_All.txt')
F_ADD = os.path.join(D04, 'raw', 'UCMR5_AddtlDataElem.txt')
F_PWS = os.path.join(D04, 'sdwis', 'SDWA_PUB_WATER_SYSTEMS.csv')
F_FAC = os.path.join(D04, 'sdwis', 'SDWA_FACILITIES.csv')
F_GEO = os.path.join(D04, 'sdwis', 'SDWA_GEOGRAPHIC_AREAS.csv')
F_CW_OLD = os.path.join(D04, 'derived', 'pwsid_to_county_fips.csv')
F_PLACES = os.path.join(D05, 'raw', 'places_2025_county_gis_wide.csv')
F_EDGES = os.path.join(D07, 'county_adjacency_edgelist.csv')
F_CNAMES = os.path.join(D07, 'county_fips_names.csv')

# Outcomes, in decreasing order of national system-level detection.
K9 = ['lithium', 'PFPeA', 'PFBA', 'PFHxA', 'PFBS', 'PFOS', 'PFOA', 'PFHxS', 'PFHpA']

STATES51 = set('AL AK AZ AR CA CO CT DE DC FL GA HI ID IL IN IA KS KY LA ME MD MA MI MN MS MO MT NE '
               'NV NH NJ NM NY NC ND OH OK OR PA RI SC SD TN TX UT VT VA WA WV WI WY'.split())

# UCMR 5 sampling rule: GW entry points are sampled twice (SE1, SE2); SW, GU and MX four times.
EXPECTED_EVENTS = {'GW': 2, 'SW': 4, 'GU': 4, 'MX': 4}

WINDOW_START = datetime.date(2023, 1, 1)     # first day of UCMR 5 monitoring

# PotentialPFASSourcesDetail codes (EPA UCMR 5 Data Summary, Table 9) -> analysis classes.
SRC_CLASS = {
    'MB': 'military',                                   # military base
    'AO': 'airport',                                    # airport operations
    'FT': 'fire', 'PS': 'fire',                         # firefighting training school; public safety
    'MF': 'industrial', 'FP': 'industrial', 'TA': 'industrial', 'PP': 'industrial',
    'CC': 'industrial', 'PR': 'industrial', 'MM': 'industrial', 'CE': 'industrial',
    'FM': 'industrial', 'PC': 'industrial', 'FF': 'industrial', 'OG': 'industrial',
    'CT': 'industrial', 'CW': 'industrial',             # manufacturing sectors, O&G, construction, car wash/laundries
    'WM': 'waste', 'HW': 'waste', 'UW': 'waste', 'SC': 'waste', 'UT': 'waste',  # waste mgmt, haz. waste, injection wells, solid waste, utilities (sewage)
    'OT': 'other',
}
TRT_PFAS_CAPABLE = {'GAC', 'PAC', 'IEX'}                         # TreatmentInformation codes that remove PFAS
TRT_FILTRATION = {'CON', 'SFN', 'DFL', 'INF', 'SSF', 'MFL', 'BIO', 'RBF'}
DISINF_CHLORAMINE = {'CAGC', 'CAOF', 'CAON'}

# ---- county vintage harmonisation ------------------------------------------------------------
# The county graph (07_geography_adjacency, Census 2010 vintage) and SDWIS ANSI codes share one
# vintage; PLACES 2025 uses the current one.  Map each graph/SDWIS county to the PLACES units whose
# values it takes (population-weighted when several).
PLACES_OF = {
    '46113': ['46102'],            # Shannon County SD -> renamed Oglala Lakota (2015)
    '02270': ['02158'],            # Wade Hampton AK -> renamed Kusilvak (2015)
    '02261': ['02063', '02066'],   # Valdez-Cordova AK -> split into Chugach + Copper River (2019)
    '51515': ['51019'],            # Bedford city VA -> merged into Bedford County (2013)
    # Connecticut: PLACES reports the 9 planning regions (2022); SDWIS and the graph use the 8
    # legacy counties.  Each legacy county takes the region(s) holding most of its population.
    '09001': ['09120', '09190'],   # Fairfield  -> Greater Bridgeport + Western Connecticut
    '09003': ['09110'],            # Hartford   -> Capitol
    '09005': ['09160'],            # Litchfield -> Northwest Hills
    '09007': ['09130'],            # Middlesex  -> Lower Connecticut River Valley
    '09009': ['09170', '09140'],   # New Haven  -> South Central + Naugatuck Valley
    '09011': ['09180'],            # New London -> Southeastern Connecticut
    '09013': ['09110'],            # Tolland    -> Capitol
    '09015': ['09150'],            # Windham    -> Northeastern Connecticut
}
# 2020 Census (P1) totals of the 8 legacy CT counties; they sum to the 2020 CT total 3,605,944.
# Used only for log county population, rescaled to the PLACES CT total so the vintage matches.
CT_POP2020 = {'09001': 957419, '09003': 899498, '09005': 185186, '09007': 164245,
              '09009': 864835, '09011': 268555, '09013': 149788, '09015': 116418}
# SDWIS ANSI code fixes (see data_summary.txt).
FIPS_RECODE = {'32025': '32510'}   # NV "025" = former Ormsby County, consolidated into Carson City (32510)
MANUAL_COUNTY = {'NY2902841': '36059'}   # Great Neck villages / Town of North Hempstead -> Nassau County NY

LOG = []


def log(msg=''):
    """Print a line and keep it for data_summary.txt."""
    LOG.append(msg)
    print(msg)


def read_tsv(path, enc):
    with open(path, newline='', encoding=enc) as f:
        yield from csv.DictReader(f, delimiter='\t')


def read_csv_rows(path, enc='utf-8'):
    with open(path, newline='', encoding=enc) as f:
        yield from csv.DictReader(f)


def parse_mdy(s):
    m, d, y = s.strip().split('/')
    return datetime.date(int(y), int(m), int(d))


def decimal_year(d):
    y0 = datetime.date(d.year, 1, 1)
    ndays = (datetime.date(d.year + 1, 1, 1) - y0).days
    return d.year + (d - y0).days / ndays


def fnum(s):
    """Float or None for blank / non-numeric fields."""
    s = (s or '').strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def fmt(v):
    """CSV formatting: integer values without decimals, NA for missing, else 10 significant digits."""
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return 'NA'
    if float(v).is_integer() and abs(v) < 1e15:
        return str(int(v))
    return format(float(v), '.10g')


def write_csv(name, header, rows):
    with open(os.path.join(HERE, name), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(header)
        for r in rows:
            w.writerow([fmt(x) if not isinstance(x, str) else x for x in r])


def ev_rank(code):
    """Sort key of a sample event code: SE1 < SE2 < ... < anything else."""
    return int(code[2:]) if code.startswith('SE') and code[2:].isdigit() else 99


# =================================================================================================
# 1. UCMR 5 analytical results -> outcomes, entry points, sampling design
# =================================================================================================
def load_results():
    """One pass over UCMR5_All.txt: per-system state/size, entry points and their water type,
    EPA 533 sample events per entry point, outcome contaminants tested / detected, the MRL and
    method values per outcome, and the first collection date per system."""
    sysinfo = {}                                  # PWSID -> dict
    ep_type = {}                                  # (PWSID, FacilityID, SamplePointID) -> water type
    ep_events = collections.defaultdict(set)      # EP -> {SE codes} with an EPA 533 result
    tested = collections.defaultdict(set)
    detect = collections.defaultdict(set)
    mrl_by = collections.defaultdict(set)
    meth_by = collections.defaultdict(set)
    first_date = {}
    nrow = 0
    for r in read_tsv(F_ALL, 'latin-1'):          # file is ISO-8859-1 ('\xb5g/L'), CRLF
        nrow += 1
        p = r['PWSID']
        if p not in sysinfo:
            sysinfo[p] = {'state': r['State'], 'size': r['Size']}
        ep = (p, r['FacilityID'], r['SamplePointID'])
        ep_type[ep] = r['FacilityWaterType']
        c = r['Contaminant']
        if r['MethodID'] == 'EPA 533':
            ep_events[ep].add(r['SampleEventCode'])
        if c in K9:
            tested[p].add(c)
            mrl_by[c].add(r['MRL'])
            meth_by[c].add(r['MethodID'])
            if r['AnalyticalResultsSign'] == '=':
                detect[p].add(c)
        d = parse_mdy(r['CollectionDate'])
        if p not in first_date or d < first_date[p]:
            first_date[p] = d
    return dict(nrow=nrow, sysinfo=sysinfo, ep_type=ep_type, ep_events=ep_events, tested=tested,
                detect=detect, mrl_by=mrl_by, meth_by=meth_by, first_date=first_date)


# =================================================================================================
# 2. Additional data elements (earliest sample event per entry point)
# =================================================================================================
def load_addtl(result_eps):
    """Additional data elements for the entry points that have results."""
    # element -> EP -> event -> set(responses)
    E = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(set)))
    for r in read_tsv(F_ADD, 'latin-1'):
        ep = (r['PWSID'], r['FacilityID'], r['SamplePointID'])
        if ep not in result_eps:
            continue
        E[r['AdditionalDataElement']][ep][r['SampleEventCode']].add(r['Response'].strip())
    return E


def earliest(evmap):
    """Responses at the earliest sample event (SE1 < SE2 < ...) that has any response."""
    ev = min(evmap, key=ev_rank)
    return ev, evmap[ev]


# =================================================================================================
# 3. County crosswalk (SDWIS CN rows -> county FIPS, then repairs of the remaining gaps)
# =================================================================================================
def build_crosswalk(pws_set, cnames):
    """Map each system to its counties and primary county (lowest FIPS).

    Repairs: Virginia independent cities matched through CITY_SERVED, recoded ANSI codes
    (FIPS_RECODE) and manual assignments (MANUAL_COUNTY).  Also returns how many systems agree
    with the archived crosswalk in raw/ (reported in data_summary.txt).
    """
    st2fips = {}
    for f, nm in cnames.items():
        if ', ' in nm:
            st2fips.setdefault(nm.rsplit(', ', 1)[1].strip(), f[:2])
    cn = collections.defaultdict(set)
    ct_rows = collections.defaultdict(list)
    for r in read_csv_rows(F_GEO, 'latin-1'):
        p = r['PWSID']
        if p not in pws_set:
            continue
        if r['AREA_TYPE_CODE'] == 'CN':
            s = st2fips.get(p[:2].upper())
            c = (r['ANSI_ENTITY_CODE'] or '').strip()
            if s and c and c.isdigit():
                cn[p].add(s + c.zfill(3))
        elif r['AREA_TYPE_CODE'] == 'CT':
            ct_rows[p].append((r['CITY_SERVED'] or '').strip())
    # agreement with the archived crosswalk (primary county and full county set)
    old = {r['PWSID']: r for r in read_csv_rows(F_CW_OLD)}
    same = sum(1 for p in cn if p in old and sorted(cn[p])[0] == old[p]['county_fips_primary']
               and ';'.join(sorted(cn[p])) == old[p]['all_county_fips'])
    repro = (len(cn), len(old), same)
    # repairs
    name2fips = {nm.lower(): f for f, nm in cnames.items()}
    recovered_city = {}
    for p in pws_set:
        if p in cn:
            continue
        st = p[:2]
        for city in ct_rows.get(p, []):
            if city.upper().endswith(' CITY'):
                key = (city[:-5].strip() + ' city, ' + st).lower()
                if key in name2fips:
                    recovered_city[p] = name2fips[key]
                    break
    recoded = {}
    allc = {}
    for p, s in cn.items():
        s2 = set(FIPS_RECODE.get(f, f) for f in s)
        if s2 != s:
            recoded[p] = (sorted(s), sorted(s2))
        allc[p] = s2
    for p, f in recovered_city.items():
        allc[p] = {f}
    manual = {}
    for p, f in MANUAL_COUNTY.items():
        if p in pws_set and p not in allc:
            allc[p] = {f}
            manual[p] = f
    prim = {p: sorted(v)[0] for p, v in allc.items()}
    return prim, allc, dict(repro=repro, recovered_city=recovered_city, recoded=recoded, manual=manual)


# =================================================================================================
# 4. PLACES county covariates (harmonised to the graph vintage, SDOH gaps imputed by regression)
# =================================================================================================
def parse_point(s):
    """(lon, lat) from a 'POINT (lon lat)' string."""
    s = s.strip()
    a = s[s.index('(') + 1:s.index(')')].split()
    return float(a[0]), float(a[1])


def load_places():
    """PLACES county rows keyed by county FIPS."""
    P = {}
    for r in read_csv_rows(F_PLACES, 'utf-8'):
        P[r['CountyFIPS']] = r
    return P


PLACES_VARS = {   # analysis name -> PLACES wide column (crude prevalence, % of adults)
    'snap': 'FOODSTAMP_CrudePrev',
    'housinsecu': 'HOUSINSECU_CrudePrev',
    'uninsured': 'ACCESS2_CrudePrev',
    'teethlost': 'TEETHLOST_CrudePrev',
}
IMPUTE_PREDICTORS = ['TEETHLOST_CrudePrev', 'DENTAL_CrudePrev', 'SLEEP_CrudePrev',
                     'COLON_SCREEN_CrudePrev', 'MAMMOUSE_CrudePrev']   # 2022 measures, complete


def places_table(P):
    """Per PLACES county: log pop, lon, lat, the G4 rates and imputation flags.

    A missing rate is imputed by OLS on [1, log pop, IMPUTE_PREDICTORS] fitted to the counties
    where it is observed, with predictions clipped to the observed range.
    """
    keys = sorted(P)
    logpop = np.array([math.log(float(P[k]['TotalPopulation'])) for k in keys])
    Z = np.array([[fnum(P[k][c]) for c in IMPUTE_PREDICTORS] for k in keys], dtype=float)
    if np.isnan(Z).any():
        raise SystemExit('imputation predictors are not complete in PLACES')
    Xd = np.column_stack([np.ones(len(keys)), logpop, Z])
    out = {k: {'logpop': logpop[i], 'pop': float(P[k]['TotalPopulation'])} for i, k in enumerate(keys)}
    for k in keys:
        out[k]['lon'], out[k]['lat'] = parse_point(P[k]['Geolocation'])
    fitinfo = {}
    for v, col in PLACES_VARS.items():
        y = np.array([np.nan if fnum(P[k][col]) is None else fnum(P[k][col]) for k in keys])
        obs = ~np.isnan(y)
        if obs.all():
            for i, k in enumerate(keys):
                out[k][v] = y[i]
                out[k][v + '_imp'] = 0
            fitinfo[v] = (int(obs.sum()), 0, None)
            continue
        beta, *_ = np.linalg.lstsq(Xd[obs], y[obs], rcond=None)
        # some BLAS builds emit spurious floating-point warnings in matmul; the result is
        # checked to be finite below
        with np.errstate(all='ignore'):
            fit = Xd @ beta
        assert np.isfinite(fit).all()
        r2 = 1.0 - np.sum((y[obs] - fit[obs]) ** 2) / np.sum((y[obs] - y[obs].mean()) ** 2)
        lo, hi = y[obs].min(), y[obs].max()
        for i, k in enumerate(keys):
            if obs[i]:
                out[k][v] = y[i]
                out[k][v + '_imp'] = 0
            else:
                out[k][v] = float(min(max(fit[i], lo), hi))
                out[k][v + '_imp'] = 1
        fitinfo[v] = (int(obs.sum()), int((~obs).sum()), float(r2))
    return out, fitinfo


def county_covariates(fips, PT):
    """G4 values + lon/lat for a graph-vintage county FIPS (None if not in PLACES).

    Values are population-weighted over the PLACES units in PLACES_OF; Connecticut's log
    population uses CT_POP2020 rescaled to the PLACES state total.
    """
    srcs = PLACES_OF.get(fips, [fips])
    if not all(s in PT for s in srcs):
        return None
    w = np.array([PT[s]['pop'] for s in srcs])
    w = w / w.sum()
    rec = {}
    for v in list(PLACES_VARS) + ['lon', 'lat']:
        rec[v] = float(sum(wi * PT[s][v] for wi, s in zip(w, srcs)))
    for v in PLACES_VARS:
        rec[v + '_imp'] = int(max(PT[s][v + '_imp'] for s in srcs))
    if fips in CT_POP2020:
        ct_total = sum(PT[s]['pop'] for s in PT if s.startswith('09'))
        rec['logpop'] = math.log(CT_POP2020[fips] * ct_total / sum(CT_POP2020.values()))
    else:
        rec['logpop'] = math.log(sum(PT[s]['pop'] for s in srcs))
    return rec


# =================================================================================================
# 5. Graph utilities
# =================================================================================================
def components(nodes, nbr):
    """Connected components (each a sorted list), found by BFS in FIPS order."""
    seen, comps = set(), []
    for s in sorted(nodes):
        if s in seen:
            continue
        comp, q = [], collections.deque([s])
        seen.add(s)
        while q:
            u = q.popleft()
            comp.append(u)
            for v in sorted(nbr[u]):
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        comps.append(sorted(comp))
    return comps


def bfs_order(comp, nbr):
    """Breadth-first order of a component; every node after the root has an earlier neighbour,
    which is the ordering property the DAGAR prior needs."""
    root = comp[0]                       # smallest FIPS in the component
    order, seen, q = [], {root}, collections.deque([root])
    while q:
        u = q.popleft()
        order.append(u)
        for v in sorted(nbr[u]):
            if v not in seen:
                seen.add(v)
                q.append(v)
    return order


def qstats(a):
    """Five-number summary and mean, as a log line."""
    a = np.asarray(a, dtype=float)
    q = np.percentile(a, [0, 25, 50, 75, 100])
    return 'min %s  q1 %s  median %s  q3 %s  max %s  mean %.3f' % tuple(
        [fmt(round(x, 4)) for x in q] + [a.mean()])


# =================================================================================================
def main():
    """Exclusions, covariates, imputation, outcomes, county graph, then write all outputs."""
    log('UCMR 5 analysis data set -- build log (build_data.py)')
    log('generated from raw public files; deterministic (no RNG)')
    log('')

    # ---------------------------------------------------------------- results
    R = load_results()
    sysinfo, ep_type, ep_events = R['sysinfo'], R['ep_type'], R['ep_events']
    all_pws = sorted(sysinfo)
    log('== 1. INPUT')
    log('UCMR5_All.txt analytical results           : %d' % R['nrow'])
    log('distinct PWSID                              : %d' % len(all_pws))
    log('entry points (PWSID x FacilityID x SamplePointID): %d' % len(ep_type))
    log('')
    log('MRL and method per outcome contaminant (all results of the 9 outcomes):')
    for c in K9:
        log('   %-8s MRL values %-10s methods %s' % (c, sorted(R['mrl_by'][c]), sorted(R['meth_by'][c])))
    log('=> one MRL and one method per contaminant: MRL / method mix has NO within-contaminant variation,')
    log('   so "median MRL" and "method mix" are constants and are NOT used as confounders.')
    log('')

    # ---------------------------------------------------------------- exclusions
    log('== 2. EXCLUSIONS (systems remaining after each step)')
    step = list(all_pws)
    log('%-70s %6d' % ('0. all UCMR 5 systems', len(step)))
    drop_state = [p for p in step if sysinfo[p]['state'] not in STATES51]
    cnt = collections.Counter(sysinfo[p]['state'] for p in drop_state)
    step = [p for p in step if sysinfo[p]['state'] in STATES51]
    log('%-70s %6d   (-%d: %s)' % ('1. PWSID/State is one of the 50 states + DC', len(step), len(drop_state),
                                  ', '.join('%s %d' % kv for kv in sorted(cnt.items()))))
    drop_k = [p for p in step if len(R['tested'][p]) < len(K9)]
    step = [p for p in step if len(R['tested'][p]) == len(K9)]
    log('%-70s %6d   (-%d: %s)' % ('2. all 9 outcome contaminants reported', len(step), len(drop_k),
                                  '; '.join('%s has only %s' % (p, sorted(R['tested'][p])) for p in drop_k)))

    cnames = {r['fips']: r['name'] for r in read_csv_rows(F_CNAMES)}
    prim, allc, cwinfo = build_crosswalk(set(all_pws), cnames)
    drop_c = [p for p in step if p not in prim]
    step = [p for p in step if p in prim]
    log('%-70s %6d   (-%d: %s)' % ('3. county found (SDWIS CN rows + repairs)', len(step), len(drop_c), ', '.join(drop_c) or 'none'))
    places = load_places()
    PT, fitinfo = places_table(places)
    ccache = {}
    for p in step:
        f = prim[p]
        if f not in ccache:
            ccache[f] = county_covariates(f, PT)
    drop_pl = [p for p in step if ccache[prim[p]] is None]
    step = [p for p in step if ccache[prim[p]] is not None]
    log('%-70s %6d   (-%d: %s)' % ('4. county has PLACES covariates', len(step), len(drop_pl), ', '.join(drop_pl) or 'none'))
    pws = sorted(step)
    n = len(pws)
    log('FINAL n = %d systems' % n)
    log('')
    log('county crosswalk details:')
    rc = cwinfo['repro']
    log('   re-implementation of build_county_crosswalk.py: %d systems with CN rows; archived derived file %d;'
        ' identical primary+all-county sets for %d' % rc)
    log('   repaired: %d Virginia independent-city systems via CITY_SERVED "<X> CITY" -> "<X> city, VA"'
        % len(cwinfo['recovered_city']))
    for p, f in sorted(cwinfo['recovered_city'].items()):
        log('      %s -> %s %s' % (p, f, cnames[f]))
    for p, (a, b) in sorted(cwinfo['recoded'].items()):
        log('   recoded: %s %s -> %s (NV ANSI 025 = former Ormsby County = Carson City 32510)' % (p, a, b))
    for p, f in sorted(cwinfo['manual'].items()):
        log('   manual : %s -> %s %s (CITY_SERVED lists Great Neck villages, Town of North Hempstead)'
            % (p, f, cnames[f]))
    multi = [p for p in pws if len(allc[p]) > 1]
    log('   systems serving >1 county: %d (primary = lowest FIPS; all counties kept in meta.csv)' % len(multi))
    log('')

    # ---------------------------------------------------------------- outcome matrix
    Y = np.array([[1 if c in R['detect'][p] else 0 for c in K9] for p in pws], dtype=int)

    # ---------------------------------------------------------------- entry points per system
    eps_of = collections.defaultdict(list)
    for ep in sorted(ep_type):
        eps_of[ep[0]].append(ep)
    result_eps = set(ep_type)

    # ---------------------------------------------------------------- additional data elements
    A = load_addtl(result_eps)

    # ---------------------------------------------------------------- SDWIS system + facilities
    pwsset = set(pws)
    sd = {}
    for r in read_csv_rows(F_PWS, 'latin-1'):
        if r['PWSID'] in pwsset:
            prev = sd.get(r['PWSID'])
            if prev is None or r['SUBMISSIONYEARQUARTER'] > prev['SUBMISSIONYEARQUARTER']:
                sd[r['PWSID']] = {k: r[k] for k in ('SUBMISSIONYEARQUARTER', 'POPULATION_SERVED_COUNT',
                                                    'SERVICE_CONNECTIONS_COUNT', 'OWNER_TYPE_CODE',
                                                    'PRIMARY_SOURCE_CODE', 'IS_WHOLESALER_IND', 'PWS_TYPE_CODE')}
    fac = collections.defaultdict(collections.Counter)
    fac_seen = set()
    for r in read_csv_rows(F_FAC, 'latin-1'):
        p = r['PWSID']
        if p not in pwsset:
            continue
        fac_seen.add(p)
        if r['IS_SOURCE_IND'] != 'Y' or r['AVAILABILITY_CODE'] == 'E':
            continue
        active = r['FACILITY_ACTIVITY_CODE'] == 'A'
        if not active:
            dd = (r['FACILITY_DEACTIVATION_DATE'] or '').strip()
            if dd:
                try:
                    active = parse_mdy(dd) >= WINDOW_START
                except ValueError:
                    active = False
        if active:
            fac[p][r['FACILITY_TYPE_CODE']] += 1

    # ---------------------------------------------------------------- build columns
    cols = collections.OrderedDict()      # name -> list (None = missing)
    meta_col = {}                         # name -> (group, label, definition)
    GL = {1: 'source_water_hydrogeology', 2: 'pfas_source_pressure', 3: 'system_treatment',
          4: 'county_sociodemographic', 5: 'confounder'}

    def add(name, g, values, definition):
        cols[name] = values
        meta_col[name] = (g, GL[g], definition)

    # ---- G1 source water / hydrogeology
    frac_gw, frac_sw = [], []
    for p in pws:
        t = [ep_type[e] for e in eps_of[p]]
        frac_gw.append(sum(x == 'GW' for x in t) / len(t))
        frac_sw.append(sum(x == 'SW' for x in t) / len(t))
    add('g1_frac_ep_gw', 1, frac_gw, 'fraction of the system\'s UCMR 5 entry points with FacilityWaterType GW (ground water)')
    add('g1_frac_ep_sw', 1, frac_sw, 'fraction of entry points with FacilityWaterType SW (surface water); GU+MX = 1 - gw - sw')
    add('g1_purchased', 1, [1 if sd[p]['PRIMARY_SOURCE_CODE'].strip().endswith('P') else 0 for p in pws],
        'SDWIS PRIMARY_SOURCE_CODE is purchased water (GWP, SWP or GUP)')
    fsp, nw, ni = [], [], []
    for p in pws:
        c = fac[p]
        gw_src = c['WL'] + c['SP']
        sw_src = c['IN'] + c['RS'] + c['IG']
        cc = c['CC']
        tot = gw_src + sw_src + cc
        fsp.append(cc / tot if tot > 0 else None)
        nw.append(math.log1p(gw_src))
        ni.append(math.log1p(sw_src))
    add('g1_frac_src_purchased', 1, fsp, 'SDWIS source facilities in use during 2023-2026 (active, or deactivated on/after 2023-01-01; '
        'non-emergency): consecutive connections CC / (CC + wells WL + springs SP + intakes IN + reservoirs RS + infiltration galleries IG)')
    add('g1_log1p_n_gw_sources', 1, nw, 'log(1 + number of SDWIS wells + springs in use during 2023-2026, non-emergency)')
    add('g1_log1p_n_sw_intakes', 1, ni, 'log(1 + number of SDWIS surface intakes + reservoirs + infiltration galleries in use during 2023-2026, non-emergency)')

    # ---- G2 PFAS source pressure (PotentialPFASSources at the earliest event per EP)
    src = A['PotentialPFASSources']
    det = A['PotentialPFASSourcesDetail']
    g2 = {k: [] for k in ['yes_any', 'dk_frac', 'military', 'airport', 'fire', 'industrial', 'waste']}
    switch = collections.Counter()
    for p in pws:
        resp_eps = [e for e in eps_of[p] if e in src]
        if not resp_eps:
            for k in g2:
                g2[k].append(None)
            continue
        yes = dk = 0
        cls = set()
        for e in resp_eps:
            ev, rs = earliest(src[e])
            allv = set().union(*src[e].values())
            if len(allv) > 1:
                first = 'Yes' if 'Yes' in rs else ('DK' if 'DK' in rs else 'No')
                later = set().union(*[v for k2, v in src[e].items() if ev_rank(k2) > ev_rank(ev)]) if len(src[e]) > 1 else set()
                if first != 'Yes' and 'Yes' in later:
                    switch['to_yes'] += 1
                elif first == 'Yes' and later and 'Yes' not in later:
                    switch['from_yes'] += 1
                else:
                    switch['other'] += 1
            if 'Yes' in rs:
                yes = 1
                if e in det:
                    _, codes = earliest(det[e])
                    for code in codes:
                        cls.add(SRC_CLASS.get(code, 'other'))
            elif 'DK' in rs:
                dk += 1
        g2['yes_any'].append(yes)
        g2['dk_frac'].append(dk / len(resp_eps))
        for k in ['military', 'airport', 'fire', 'industrial', 'waste']:
            g2[k].append(1 if k in cls else 0)
    add('g2_src_yes_any', 2, g2['yes_any'], 'any entry point answered YES to PotentialPFASSources ("aware of potential current/historical PFAS sources") at its earliest reported sample event')
    add('g2_src_dk_frac', 2, g2['dk_frac'], 'fraction of responding entry points answering DK (do not know) to PotentialPFASSources, earliest event')
    add('g2_src_military', 2, g2['military'], 'any YES entry point cites MB (military base)')
    add('g2_src_airport', 2, g2['airport'], 'any YES entry point cites AO (airport operations)')
    add('g2_src_firefighting', 2, g2['fire'], 'any YES entry point cites FT (firefighting training school) or PS (public safety / fire & rescue)')
    add('g2_src_industrial', 2, g2['industrial'], 'any YES entry point cites a manufacturing / industrial code (MF FP TA PP CC PR MM CE FM PC FF OG CT CW)')
    add('g2_src_waste', 2, g2['waste'], 'any YES entry point cites waste or wastewater (WM HW UW SC, or UT = utilities incl. sewage treatment)')

    # ---- G3 system characteristics and treatment
    lp, lppc = [], []
    for p in pws:
        pop = fnum(sd[p]['POPULATION_SERVED_COUNT'])
        con = fnum(sd[p]['SERVICE_CONNECTIONS_COUNT'])
        if pop is None or pop <= 0:
            lp.append(None)
            lppc.append(None)
        else:
            lp.append(math.log(pop))
            lppc.append(math.log(pop / con) if con and con > 0 else None)
    add('g3_log_pop_served', 3, lp, 'log SDWIS POPULATION_SERVED_COUNT (0 treated as missing)')
    add('g3_log_pop_per_conn', 3, lppc, 'log(POPULATION_SERVED_COUNT / SERVICE_CONNECTIONS_COUNT)')
    add('g3_owner_private', 3, [1 if sd[p]['OWNER_TYPE_CODE'] in ('P', 'M') else 0 for p in pws],
        'SDWIS OWNER_TYPE_CODE P (private) or M (public/private)')
    add('g3_wholesaler', 3, [1 if sd[p]['IS_WHOLESALER_IND'] == 'Y' else 0 for p in pws],
        'SDWIS IS_WHOLESALER_IND = Y (system sells water to other systems)')
    trt = A['TreatmentInformation']
    dis = A['DisinfectantType']
    tp, tf, dc = [], [], []
    for p in pws:
        te = []
        for e in eps_of[p]:
            if e in trt:
                _, codes = earliest(trt[e])
                if codes - {'DKN'}:
                    te.append(codes)
        if te:
            tp.append(sum(1 for c in te if c & TRT_PFAS_CAPABLE) / len(te))
            tf.append(sum(1 for c in te if c & TRT_FILTRATION) / len(te))
        else:
            tp.append(None)
            tf.append(None)
        de = [earliest(dis[e])[1] for e in eps_of[p] if e in dis]
        dc.append(sum(1 for c in de if c & DISINF_CHLORAMINE) / len(de) if de else None)
    add('g3_trt_pfas_capable_frac', 3, tp, 'fraction of entry points whose TreatmentInformation (earliest event, DKN-only excluded) includes GAC, PAC or IEX')
    add('g3_trt_filtration_frac', 3, tf, 'fraction of entry points with filtration treatment (CON SFN DFL INF SSF MFL BIO RBF)')
    add('g3_disinf_chloramine_frac', 3, dc, 'fraction of entry points whose DisinfectantType (earliest event) includes chloramine (CAGC CAOF CAON)')

    # ---- G4 county socio-demographic context (PLACES 2025)
    cv = [ccache[prim[p]] for p in pws]
    add('g4_log_county_pop', 4, [c['logpop'] for c in cv], 'log PLACES 2025 TotalPopulation of the primary county')
    add('g4_pct_snap', 4, [c['snap'] for c in cv], 'PLACES FOODSTAMP crude prevalence (% adults receiving SNAP), BRFSS 2023 SDOH module')
    add('g4_pct_housing_insecure', 4, [c['housinsecu'] for c in cv], 'PLACES HOUSINSECU crude prevalence (% adults with housing insecurity), BRFSS 2023')
    add('g4_pct_uninsured', 4, [c['uninsured'] for c in cv], 'PLACES ACCESS2 crude prevalence (% adults 18-64 without health insurance), BRFSS 2023')
    add('g4_pct_teeth_lost', 4, [c['teethlost'] for c in cv], 'PLACES TEETHLOST crude prevalence (% adults 65+ with all teeth lost), BRFSS 2022; SES proxy, complete')

    # ---- c confounders: sampling design / effort
    nep, comp, fyear = [], [], []
    for p in pws:
        eps = eps_of[p]
        nep.append(math.log(len(eps)))
        exp_ = sum(EXPECTED_EVENTS[ep_type[e]] for e in eps)
        got = sum(min(len(ep_events.get(e, ())), EXPECTED_EVENTS[ep_type[e]]) for e in eps)
        comp.append(got / exp_)
        fyear.append(decimal_year(R['first_date'][p]))
    add('c_log_n_ep', 5, nep, 'log number of UCMR 5 entry points sampled (sampling effort: more entry points = more chances of any detection)')
    add('c_sampling_completeness', 5, comp, 'sum over entry points of min(#PFAS sample events, expected) / sum of expected (expected 2 for GW, 4 for SW/GU/MX)')
    add('c_size_small', 5, [1 if sysinfo[p]['size'] == 'S' else 0 for p in pws], 'UCMR 5 Size = S (retail population <= 10,000 per SDWIS/FED on 2021-02-01)')
    add('c_first_sample_year', 5, fyear, 'decimal year of the system\'s first UCMR 5 sample collection (monitoring schedule)')

    # ---------------------------------------------------------------- missingness + imputation
    log('== 3. MISSINGNESS (analysis rows, before imputation) AND IMPUTATION')
    raw_missing = {k: sum(1 for v in vals if v is None) for k, vals in cols.items()}
    # G4 imputation is done at the county level by regression (below); record its footprint too
    g4_imp_sdoh = [c['snap_imp'] for c in cv]
    g4_imp_unins = [c['uninsured_imp'] for c in cv]
    final = collections.OrderedDict()
    fmeta = {}
    rule = {}
    order_by_group = collections.defaultdict(list)
    for k in cols:
        order_by_group[meta_col[k][0]].append(k)
    # Rule: median imputation; a missing indicator is added when > 2% of systems are missing,
    # and columns with the same missingness pattern share one indicator.
    for g in [1, 2, 3, 4, 5]:
        indicators = collections.OrderedDict()     # mask tuple -> list of columns
        for k in order_by_group[g]:
            vals = cols[k]
            m = raw_missing[k]
            if m == 0:
                final[k] = [float(v) for v in vals]
                fmeta[k] = meta_col[k]
                rule[k] = 'complete'
                continue
            obs = [v for v in vals if v is not None]
            med = float(np.median(obs))
            final[k] = [med if v is None else float(v) for v in vals]
            fmeta[k] = meta_col[k]
            if m / n > 0.02:
                mask = tuple(1 if v is None else 0 for v in vals)
                indicators.setdefault(mask, []).append(k)
                rule[k] = 'median (%s) + missing indicator' % fmt(round(med, 6))
            else:
                rule[k] = 'median (%s), no indicator (<=2%%)' % fmt(round(med, 6))
        if g == 4:
            # county-level regression imputation already applied; add indicators if >2% of systems
            for nm, flag, lab in [('g4_sdoh_imputed', g4_imp_sdoh, 'SNAP and housing insecurity (BRFSS 2023 SDOH module not fielded in the state)'),
                                  ('g4_brfss2023_imputed', g4_imp_unins, 'uninsured (no BRFSS 2023 county estimates in the state)')]:
                if sum(flag) / n > 0.02:
                    indicators[tuple(flag)] = [nm + '|' + lab]
        for mask, ks in indicators.items():
            if ks[0].startswith('g4_'):
                nm, lab = ks[0].split('|')
                final[nm] = [float(x) for x in mask]
                fmeta[nm] = (g, GL[g], '1 if the county value of ' + lab + ' was imputed by regression (see data_summary.txt)')
                rule[nm] = 'indicator'
                raw_missing[nm] = 0
            else:
                nm = ks[0] + '_missing' if len(ks) == 1 else 'g%d_missing' % g
                final[nm] = [float(x) for x in mask]
                fmeta[nm] = (g, GL[g], '1 if ' + ', '.join(ks) + ' was missing and median-imputed')
                rule[nm] = 'indicator'
                raw_missing[nm] = 0
    # regression imputation footprint for G4 rates
    for k, v in [('g4_pct_snap', 'snap'), ('g4_pct_housing_insecure', 'housinsecu'),
                 ('g4_pct_uninsured', 'uninsured'),
                 ('g4_pct_teeth_lost', 'teethlost')]:
        m = sum(c[v + '_imp'] for c in cv)
        raw_missing[k] = m
        nobs, nmis, r2 = fitinfo[v]
        rule[k] = ('county-level OLS imputation (R2 %.3f on %d observed PLACES counties; %d counties imputed)'
                   % (r2, nobs, nmis)) if m else 'complete'
    names = list(final)
    Xmat = np.array([final[k] for k in names]).T
    assert Xmat.shape == (n, len(names)) and not np.isnan(Xmat).any()
    groups = [fmeta[k][0] for k in names]
    assert groups == sorted(groups), 'columns must be group-contiguous with confounders last'

    log('G4 county imputation: OLS of each PLACES rate on [1, log county pop, TEETHLOST, DENTAL, SLEEP,')
    log('COLON_SCREEN, MAMMOUSE] (PLACES 2022 measures, complete for all 3,143 counties), fitted on the')
    log('PLACES counties with the rate observed; predictions clipped to the observed range.')
    for v, (nobs, nmis, r2) in fitinfo.items():
        log('   %-11s observed %4d  imputed %4d  %s' % (v, nobs, nmis, ('R2 %.3f' % r2) if r2 is not None else ''))
    st_imp = collections.Counter(places[f]['StateAbbr'] for f in places if PT[f]['snap_imp'])
    log('   SDOH module missing in: %s' % ', '.join('%s (%d)' % kv for kv in sorted(st_imp.items())))
    st_imp2 = collections.Counter(places[f]['StateAbbr'] for f in places if PT[f]['uninsured_imp'])
    log('   BRFSS 2023 core missing in: %s' % ', '.join('%s (%d)' % kv for kv in sorted(st_imp2.items())))
    log('')
    log('%-28s %3s %9s %9s %9s %9s %8s  %s' % ('column', 'grp', 'mean', 'sd', 'min', 'max', 'miss%', 'imputation'))
    for j, k in enumerate(names):
        x = Xmat[:, j]
        log('%-28s %3d %9.4g %9.4g %9.4g %9.4g %7.2f%%  %s' % (k, groups[j], x.mean(), x.std(ddof=1), x.min(), x.max(),
                                                             100.0 * raw_missing.get(k, 0) / n, rule[k]))
    log('')

    # ---------------------------------------------------------------- outcomes
    log('== 4. OUTCOMES Y (n x K, K = %d)' % len(K9))
    for k, c in enumerate(K9):
        log('   %-8s detections %5d  prevalence %6.2f%%' % (c, Y[:, k].sum(), 100 * Y[:, k].mean()))
    nk = Y.sum(1)
    log('   outcomes detected per system: ' + ', '.join('%d:%d' % (v, int((nk == v).sum())) for v in range(len(K9) + 1)))
    Cm = np.corrcoef(Y.T)
    log('   pairwise phi (Pearson on 0/1) correlation, min %.3f  median %.3f  max %.3f' % (
        Cm[np.triu_indices(len(K9), 1)].min(), np.median(Cm[np.triu_indices(len(K9), 1)]), Cm[np.triu_indices(len(K9), 1)].max()))
    log('   ' + ' '.join('%7s' % c for c in [''] + K9))
    for i, c in enumerate(K9):
        log('   %7s ' % c + ' '.join('%7.3f' % Cm[i, j] for j in range(len(K9))))
    log('')

    # ---------------------------------------------------------------- areas, graph
    log('== 5. AREAS AND GRAPH')
    fips_present = sorted(set(prim[p] for p in pws))
    L = len(fips_present)
    nbr = {f: set() for f in fips_present}
    graph_nodes = set(cnames)
    present = set(fips_present)
    n_edges_full = 0
    for r in read_csv_rows(F_EDGES):
        a, b = r['fips_i'], r['fips_j']
        n_edges_full += 1
        if a in present and b in present:
            nbr[a].add(b)
            nbr[b].add(a)
    comps = components(fips_present, nbr)
    comps.sort(key=lambda c: (-len(c), c[0]))
    order = []
    comp_of = {}
    for ci, c in enumerate(comps, 1):
        o = bfs_order(c, nbr)
        order += o
        for f in o:
            comp_of[f] = ci
    idx = {f: i + 1 for i, f in enumerate(order)}
    # DAGAR ordering property: each non-root area has at least one EARLIER neighbour
    nlt = {f: sum(1 for g in nbr[f] if idx[g] < idx[f]) for f in order}
    roots = [f for f in order if nlt[f] == 0]
    assert len(roots) == len(comps)
    edges = sorted((min(idx[a], idx[b]), max(idx[a], idx[b])) for a in order for b in nbr[a] if idx[a] < idx[b])
    not_in_graph = [f for f in fips_present if f not in graph_nodes]
    nsys = collections.Counter(prim[p] for p in pws)
    sizes = [len(c) for c in comps]
    iso = [c[0] for c in comps if len(c) == 1]
    log('L = %d areas (primary counties with >= 1 system); %d of them are absent from the prebuilt graph: %s'
        % (L, len(not_in_graph), ', '.join('%s (%d systems)' % (f, nsys[f]) for f in not_in_graph)))
    log('prebuilt county graph: %d counties, %d edges; restricted subgraph: %d edges, mean degree %.2f'
        % (len(graph_nodes), n_edges_full, len(edges), 2 * len(edges) / L))
    log('connected components: %d; sizes (desc): %s' % (len(comps), sizes[:15] + (['...'] if len(sizes) > 15 else [])))
    log('size distribution of components: ' + ', '.join('%d:%d' % kv for kv in sorted(collections.Counter(sizes).items())))
    log('largest component: %d areas, %d systems (%.1f%% of n)' % (
        sizes[0], sum(nsys[f] for f in comps[0]), 100.0 * sum(nsys[f] for f in comps[0]) / n))
    log('isolated areas (degree 0): %d, holding %d systems:' % (len(iso), sum(nsys[f] for f in iso)))
    for f in iso:
        nm = cnames.get(f) or ('%s County, %s' % (places[f]['CountyName'], places[f]['StateAbbr']) if f in places else f)
        log('   area %4d  %s  %-40s systems %d' % (idx[f], f, nm, nsys[f]))
    log('non-singleton minor components:')
    for ci, c in enumerate(comps, 1):
        if 1 < len(c) and ci > 1:
            log('   component %d (%d areas, %d systems): %s' % (ci, len(c), sum(nsys[f] for f in c),
                                                           ', '.join('%s %s' % (f, cnames.get(f, '')) for f in c)))
    log('area index order: components by decreasing size, breadth-first from the smallest FIPS in each')
    log('component, neighbours visited in FIPS order.  Under this order every area except the %d component'
        % len(comps))
    log('roots has >= 1 earlier neighbour (checked), i.e. DAGAR n_<l >= 1 off the roots.')
    cnt_sys = np.array([nsys[f] for f in order])
    log('systems per area: ' + qstats(cnt_sys))
    log('   areas with 1 system %d, 2: %d, 3-5: %d, 6-10: %d, 11-50: %d, >50: %d' % (
        (cnt_sys == 1).sum(), (cnt_sys == 2).sum(), ((cnt_sys >= 3) & (cnt_sys <= 5)).sum(),
        ((cnt_sys >= 6) & (cnt_sys <= 10)).sum(), ((cnt_sys >= 11) & (cnt_sys <= 50)).sum(), (cnt_sys > 50).sum()))
    top = sorted(order, key=lambda f: (-nsys[f], f))[:5]
    log('   largest: ' + '; '.join('%s %s (%d)' % (f, cnames.get(f, ''), nsys[f]) for f in top))
    log('n / L = %.3f' % (n / L))
    log('')

    # ---------------------------------------------------------------- leakage diagnostics (excluded vars)
    log('== 6. EXCLUDED / LEAKAGE-FLAGGED VARIABLES (written to X_excluded.csv, NOT in X.csv)')
    occ = A['PFASOccurrence']
    locc = A['LithiumOccurrence']
    ptrt = A['PFASTreatment']
    ex = collections.OrderedDict((k, []) for k in ['pfas_prior_testing_yes_frac', 'lithium_prior_testing_yes_frac',
                                                    'pfas_trt_modified_any', 'pfas_src_yes_ever'])
    for p in pws:
        for nm, el in [('pfas_prior_testing_yes_frac', occ), ('lithium_prior_testing_yes_frac', locc)]:
            es = [earliest(el[e])[1] for e in eps_of[p] if e in el]
            ex[nm].append(sum(1 for s in es if 'Yes' in s) / len(es) if es else None)
        mod = 0
        for e in eps_of[p]:
            if e in ptrt:
                if set().union(*ptrt[e].values()) - {'NMT'}:
                    mod = 1
        ex['pfas_trt_modified_any'].append(mod)
        ever = None
        for e in eps_of[p]:
            if e in src:
                ever = 1 if (ever == 1 or 'Yes' in set().union(*src[e].values())) else 0
        ex['pfas_src_yes_ever'].append(ever)

    def cond_prev(vals, k):
        a = [Y[i, k] for i, v in enumerate(vals) if v is not None and v > 0]
        b = [Y[i, k] for i, v in enumerate(vals) if v is not None and v == 0]
        return (100 * np.mean(a) if a else float('nan'), len(a), 100 * np.mean(b) if b else float('nan'), len(b))
    log('PFASOccurrence / LithiumOccurrence (Table 9 of the Data Summary) ask whether the system tested')
    log('for PFAS / lithium BEFORE UCMR 5; a YES routes to PFASTreatment / LithiumTreatment ("did you')
    log('modify your treatment").  Prior testing is typically triggered by known or suspected contamination,')
    log('and PFASTreatment is defined only for prior testers, so both encode prior outcome knowledge.')
    log('Detection prevalence (%) by the flagged variable (>0 vs =0):')
    log('   %-32s %s' % ('', ' '.join('%8s' % c for c in K9)))
    for nm in ex:
        row = [cond_prev(ex[nm], k) for k in range(len(K9))]
        log('   %-32s %s   (n>0 = %d)' % (nm + ' >0', ' '.join('%8.1f' % r[0] for r in row), row[0][1]))
        log('   %-32s %s   (n=0 = %d)' % (nm + ' =0', ' '.join('%8.1f' % r[2] for r in row), row[0][3]))
    log('PotentialPFASSources response changed across events for some entry points: %s' % dict(switch))
    log('(X uses the earliest-event answer, so a later switch to YES after UCMR 5 results were known is ignored.)')
    log('')

    # ---------------------------------------------------------------- considered and dropped
    log('== 7. CANDIDATES CONSIDERED AND NOT USED (non-leakage reasons)')
    hl = [(fnum(places[f]['HOUSINSECU_CrudePrev']), fnum(places[f]['LACKTRPT_CrudePrev'])) for f in sorted(places)]
    hl = np.array([h for h in hl if h[0] is not None and h[1] is not None])
    log('   LACKTRPT (lack of transport): Pearson r with HOUSINSECU = %.3f over %d observed PLACES counties;'
        % (np.corrcoef(hl.T)[0, 1], len(hl)))
    log('      redundant, and it would share the same regression imputation for the same 844 counties')
    nfed = sum(1 for p in pws if sd[p]['OWNER_TYPE_CODE'] == 'F')
    nnt = sum(1 for p in pws if sd[p]['PWS_TYPE_CODE'] == 'NTNCWS')
    log('   OWNER_TYPE_CODE F (federal): %d systems (%.1f%%); its PFAS pathway (military AFFF) is carried by g2_src_military;' % (nfed, 100.0 * nfed / n))
    log('      dropped to keep G3 at 8 columns')
    log('   PWS_TYPE_CODE NTNCWS: %d systems (%.1f%%); IS_SCHOOL_OR_DAYCARE_IND: rare -- not used' % (nnt, 100.0 * nnt / n))
    log('   SERVICE_CONNECTIONS_COUNT enters as log(pop / connections); log connections = log pop - that column')
    log('   EPA Region / State: purely spatial labels; left to the areal field phi (not a confounder column)')
    log('   MRL, MethodID mix, number of results: constant per contaminant (section 1) / collinear with effort')
    log('   GW_SW_CODE (SDWIS): 2026 snapshot, may reflect post-UCMR-5 source switches; UCMR 5 entry-point water type used instead')
    log('   SDWIS source facilities are counted if in use at any time from 2023-01-01, so wells taken off line')
    log('      after a UCMR 5 detection still count (avoids a post-outcome change in G1)')
    log('')
    log('== 8. ENGINE NOTES')
    log('   Columns are group-contiguous with confounders last, as study33.cpp:1950-1953 (colgrp) and')
    log('   ../cpp/app_fit.cpp load_data() require.  study33.cpp:1650-1656 dies if any area other than the first has')
    log('   no earlier neighbour; this graph has %d components, so %d roots.  For a root n_< = 0, dagar_coef' % (len(comps), len(roots)))
    log('   (study33.cpp:580-589) gives b = rho/(1-rho^2) (unused) and tau = 1: a proper N(0,1) conditional, so an')
    log('   application engine may allow one root per component; or restrict to meta.csv in_main_component == 1')
    log('   (n = %d, L = %d).' % (sum(nsys[f] for f in comps[0]), sizes[0]))
    log('')

    # ---------------------------------------------------------------- write files
    write_csv('X.csv', names, Xmat.tolist())
    write_csv('groups.csv', ['name', 'group', 'label', 'role'],
              [[k, str(fmeta[k][0]), fmeta[k][1], 'conf' if fmeta[k][0] == 5 else 'expo'] for k in names])
    write_csv('column_dictionary.csv', ['name', 'group', 'label', 'role', 'missing_pct', 'imputation', 'definition'],
              [[k, str(fmeta[k][0]), fmeta[k][1], 'conf' if fmeta[k][0] == 5 else 'expo',
                '%.2f' % (100.0 * raw_missing.get(k, 0) / n), rule[k], fmeta[k][2]] for k in names])
    write_csv('Y.csv', K9, Y.tolist())
    write_csv('area.csv', ['area'], [[idx[prim[p]]] for p in pws])
    write_csv('L.csv', ['L'], [[L]])
    write_csv('meta.csv', ['row', 'PWSID', 'state', 'county_fips', 'area', 'lon', 'lat', 'n_counties_served',
                           'all_county_fips', 'component', 'in_main_component'],
              [[i + 1, p, sysinfo[p]['state'], prim[p], idx[prim[p]], ccache[prim[p]]['lon'], ccache[prim[p]]['lat'],
                len(allc[p]), ';'.join(sorted(allc[p])), comp_of[prim[p]], 1 if comp_of[prim[p]] == 1 else 0]
               for i, p in enumerate(pws)])

    def cname(f):
        if cnames.get(f):          # the prebuilt names file has a blank entry for 27165
            return cnames[f]
        return '%s County, %s' % (places[f]['CountyName'], places[f]['StateAbbr'])
    write_csv('counties.csv', ['area', 'fips', 'name', 'state', 'lon', 'lat', 'n_systems', 'degree',
                               'component', 'component_size', 'dagar_root'],
              [[idx[f], f, cname(f), cname(f).rsplit(', ', 1)[-1], ccache[f]['lon'], ccache[f]['lat'], nsys[f],
                len(nbr[f]), comp_of[f], sizes[comp_of[f] - 1], 1 if nlt[f] == 0 else 0] for f in order])
    write_csv('adjacency.csv', ['a', 'b'], edges)
    write_csv('X_excluded.csv', list(ex), [[ex[k][i] for k in ex] for i in range(n)])
    log('== 9. FILES')
    log('X.csv %d x %d | Y.csv %d x %d | groups.csv | column_dictionary.csv | meta.csv | counties.csv (L = %d)'
        % (n, len(names), n, len(K9), L))
    log('adjacency.csv (%d edges, a < b, area indices) | area.csv, L.csv (../cpp/app_fit.cpp input contract)' % len(edges))
    log('X_excluded.csv (%d leakage-flagged columns, NA = no response; sensitivity analyses only)' % len(ex))
    log('group sizes: ' + ', '.join('G%d %s: %d' % (g, GL[g], groups.count(g)) for g in [1, 2, 3, 4, 5]))
    with open(os.path.join(HERE, 'data_summary.txt'), 'w') as f:
        f.write('\n'.join(LOG) + '\n')


if __name__ == '__main__':
    main()
