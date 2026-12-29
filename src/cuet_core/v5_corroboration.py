"""Independent public context, with explicit source scopes and no feeder validation.

Local inputs and previously downloaded source snapshots are opened read-only
and fingerprinted. References without snapshots never get invented digests.
Nothing here performs a network request.

Plain source keys are POSIX paths relative to the repository. The city-data:
prefix selects the read-only carrier at ZEUS_CITY_DATA or, by default,
paper3_hongkong_zeus/inputs/city-data in the repository. Relative overrides
also resolve from the repository root.
"""
import json
import os
from hashlib import sha256
from pathlib import Path, PurePosixPath
import numpy as np
import pandas as pd

from .v5_config import REPO, SITE, CITIES

CITY_DATA_PREFIX = 'city-data:'
CITY_DATA_DEFAULT = Path('paper3_hongkong_zeus/inputs/city-data')
ERA5_SOURCE_KEY = CITY_DATA_PREFIX + 'climate/ucdb_era5_2022_v1.csv'
CORROBORATION_CATALOG_KEY = (
    'paper3_hongkong_zeus/review/v5-precision/external-sources/download-manifest.json'
)
TIER = 'indirect_external_context_not_feeder_validation'


def resolve_corroboration_source(key, repo_root=None, data_root=None):
    """Resolve a nonempty source key without depending on the current directory.

    An explicit data_root takes precedence over ZEUS_CITY_DATA. The key
    remains stable even if the carrier directory is a local symlink.
    """
    key = str(key)
    external = key.startswith(CITY_DATA_PREFIX)
    relative = key.removeprefix(CITY_DATA_PREFIX) if external else key
    path = PurePosixPath(relative)
    if (not path.parts or path.is_absolute() or '..' in path.parts
            or ':' in relative or '\\' in relative):
        raise ValueError(f'Invalid corroboration source key: {key!r}')
    root = Path(repo_root if repo_root is not None else REPO).resolve()
    if external:
        configured = data_root if data_root is not None else os.environ.get('ZEUS_CITY_DATA')
        root = root / (Path(configured).expanduser() if configured else CITY_DATA_DEFAULT)
    return (root / path).resolve()


def _hash(path):
    h = sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def corroboration_source_receipts(checks, repo_root=None, data_root=None):
    """Return one verified fingerprint for each file cited in the checks.

    Empty keys denote web references without a local snapshot. These receipts
    describe cited sources separately from the physical-run input receipts.
    """
    pairs = checks[['source_path', 'source_sha256']].fillna('').drop_duplicates()
    receipts = []
    for key, digest in pairs.sort_values('source_path').itertuples(index=False, name=None):
        if not key:
            if digest:
                raise ValueError('Corroboration digest has no source key')
            continue
        path = resolve_corroboration_source(key, repo_root, data_root)
        if _hash(path) != digest:
            raise ValueError(f'Corroboration source hash mismatch: {key}')
        receipts.append(dict(path=key, sha256=digest, bytes=path.stat().st_size,
                             source_path_base='city-data' if key.startswith(CITY_DATA_PREFIX) else 'repo'))
    return receipts


def observed_solar_climate_factor(city, data_root=None):
    """Observed/reference horizontal irradiation divided by model clear sky.

    Hong Kong uses the HKO 1991–2020 daily normal and 365 days; London uses
    the 2022 ERA5 sample at the explicitly geocoded London GBR record. These
    have different time windows and are independent sensitivity references.
    """
    from .v5_coastal_data import solar_profile
    if city == 'hongkong':
        observed = 13.23 * 365 / 3.6
    elif city == 'london':
        data = pd.read_csv(resolve_corroboration_source(ERA5_SOURCE_KEY, data_root=data_root))
        row = data.loc[data.city.eq('London') & data.country_iso3.eq('GBR')]
        if len(row) != 1 or abs(float(row.iloc[0].latitude)-51.501941) >= .001 or abs(float(row.iloc[0].longitude)+.118668) >= .001:
            raise ValueError('Expected unique London GBR ERA5 row with verified coordinates')
        observed = float(row.iloc[0].ssrd_annual_kWh_per_m2)
    else:
        raise ValueError('Unknown city: ' + str(city))
    clear = float(solar_profile(city)[2]['annual_clear_sky_ghi_kwh_m2'])
    return observed / clear

def corroborative_checks(data_root=None):
    """Return source-linked observations and scenario diagnostics as a DataFrame.

    ``source_sha256`` fingerprints the file identified by ``source_path``; empty key and digest
    indicate a public web reference without a stored byte snapshot. Derived
    scenario rows carry their actual code and solar metadata file fingerprints.
    """
    from .v5_coastal_data import solar_profile
    from .v5_solver import economic_matrix

    rows = []
    source_hashes = {}

    def resolve(key):
        return resolve_corroboration_source(key, data_root=data_root)

    def digest(key):
        if key not in source_hashes:
            source_hashes[key] = _hash(resolve(key))
        return source_hashes[key]

    def add(city, topic, metric, value, unit, period, scope, source=None,
            selector='', url='', caveat='', source_kind='local_file'):
        rows.append(dict(city=city, topic=topic, metric=metric, value=value,
                         unit=unit, reporting_period=period, source_scope=scope,
                         source_path=source or '',
                         source_sha256=digest(source) if source else '',
                         source_row_selector=selector, source_url=url,
                         source_kind=source_kind, caveat=caveat,
                         corroboration_tier=TIER,
                         private_feeder_scada_validated=False))

    util = CITY_DATA_PREFIX + 'grid_reliability/HK_utilities/'
    for name, file in [('HKEI', 'HKEI_infrastructure_snapshot_2024.csv'),
                       ('CLP', 'CLP_HK_infrastructure_snapshot_2024.csv')]:
        source = util + file
        for r in pd.read_csv(resolve(source)).itertuples(index=False):
            add('hongkong', 'utility_infrastructure', f'{name}_{r.metric}', r.value,
                r.unit, str(r.year), f'{name} utility territory', source,
                f'metric={r.metric}', caveat='Utility territory, not feeder-level observations.')

    source = util + 'HKEI_unplanned_CML_2016_2024.csv'
    for r in pd.read_csv(resolve(source)).itertuples(index=False):
        add('hongkong', 'utility_reliability', 'HKEI_unplanned_cml',
            r.unplanned_customer_minutes_lost, 'min/customer', str(r.year),
            'HKEI annual unplanned customer minutes lost', source, f'year={r.year}',
            caveat=str(r.note) + '; annual; no direct comparison with CLP rolling periods.')
    source = util + 'CLP_reliability_3yr_rolling_2016_2024.csv'
    for r in pd.read_csv(resolve(source)).itertuples(index=False):
        end = int(r.end_year)
        add('hongkong', 'utility_reliability', 'CLP_unplanned_cml',
            r.unplanned_cml_min, 'min/customer', f'{end-2}-{end}',
            'CLP three-year rolling unplanned customer minutes lost', source,
            f'end_year={end}', caveat=f'{r.major_event_note}; rolling period; no direct comparison with HKEI annual values.')
        if end in (2018, 2024):
            note = str(r.major_event_note)
            import re
            match = re.search(r'excl:\s*([0-9.]+)\s*min', note)
            if match:
                add('hongkong', 'utility_reliability', 'CLP_unplanned_cml_excluding_major_event',
                    float(match.group(1)), 'min/customer', f'{end-2}-{end}',
                    'CLP three-year rolling unplanned customer minutes lost', source,
                    f'end_year={end}; major_event_note', caveat=note)

    era = pd.read_csv(resolve(ERA5_SOURCE_KEY))
    london = era.loc[era.city.eq('London') & era.country_iso3.eq('GBR')]
    if len(london) != 1:
        raise ValueError('Expected exactly one London, GBR ERA5 record')
    r = london.iloc[0]
    if not (abs(float(r.latitude)-51.501941) < .001 and abs(float(r.longitude)+.118668) < .001):
        raise ValueError('London GBR ERA5 coordinates failed provenance check')
    add('london', 'solar_irradiance', 'ERA5_annual_horizontal_irradiance',
        float(r.ssrd_annual_kWh_per_m2), 'kWh/m2/year', '2022',
        'London GBR reanalysis grid sample', ERA5_SOURCE_KEY, 'city=London; country_iso3=GBR',
        caveat=f'Coordinates {r.latitude}, {r.longitude}; single year, not a climate normal.')

    source = CITY_DATA_PREFIX + 'hazard/HK_seawall_design_codes/HK_design_extreme_sea_levels_DSD2022.csv'
    sea = pd.read_csv(resolve(source))
    for rp in (100, 200):
        selected = sea.loc[sea.return_period_years.eq(rp)]
        if len(selected) != 1: raise ValueError('Expected one DSD return-period row')
        r = selected.iloc[0]
        for col, name in [('north_point_quarry_bay_mPD', 'Quarry_Bay'), ('tai_po_kau_mPD', 'Tai_Po_Kau')]:
            add('hongkong', 'sea_level', f'{name}_RP{rp}', float(r[col]), 'mPD',
                f'RP{rp}', 'Design extreme sea level at named gauge', source,
                f'return_period_years={rp}; column={col}',
                caveat='Design sea level is not measured asset inundation depth; assess datums before comparing elevations.')
    source = CITY_DATA_PREFIX + 'hazard/HK_DTM_5m_LandsD/HK_energy_assets_elevation_5m_DTM.csv'
    elev = pd.read_csv(resolve(source))
    for r in elev.itertuples(index=False):
        if r.asset_name.startswith('Lamma Power Station'):
            for field in ('elev_min_m', 'elev_mean_m', 'elev_max_m'):
                add('hongkong', 'terrain_elevation', 'Lamma_'+field, float(getattr(r, field)), 'm',
                    '5 m DTM sampling', 'Area around Lamma Power Station', source,
                    f'asset_name={r.asset_name}; column={field}',
                    caveat='Sampled terrain statistics, not an elevation of electrical equipment or a flood-depth observation.')

    # Public web sources have no local snapshot: retain their URL, do not invent a digest.
    web = [
        ('hongkong','solar_irradiance','HKO_Kings_Park_daily_normal',13.23,'MJ/m2/day','1991-2020','King\'s Park station normal','https://www.hko.gov.hk/en/cis/normal/1991_2020/normals.htm','Convert to annual energy with the stated 365-day convention.'),
        ('hongkong','solar_yield','WSD_Shek_Pik_design_capacity',100.,'kW','2017 design','Shek Pik FPV pilot','https://www.wsd.gov.hk/en/media-corner/hot-topics-old/pfp_system/index.html','Design output, not independently metered annual yield.'),
        ('hongkong','solar_yield','WSD_Shek_Pik_design_annual_generation',120000.,'kWh/year','2017 design','Shek Pik FPV pilot','https://www.wsd.gov.hk/en/media-corner/hot-topics-old/pfp_system/index.html','Expected design generation, not independently metered annual yield.'),
        ('hongkong','storm_disruption','Mangkhut_tree_failure_reports',60800.,'reports','2018','Hong Kong territory','https://www.devb.gov.hk/en/sdev/press/index_id_10172.html','Over 60,800 reports; reports are not necessarily unique trees.'),
        ('london','storm_disruption','UKPN_Eunice_overhead_damage_locations',1800.,'locations','2022','UKPN regional network','https://annualreview2022.ukpowernetworks.co.uk/annualreview2022/assets/pages--network-reliability.f284e66c.pdf','Over 1,800 locations; regional event, not Greater London feeder telemetry.'),
        ('london','storm_disruption','UKPN_Eunice_Franklin_customers',600000.,'customers','2022','UKPN regional network','https://annualreview2022.ukpowernetworks.co.uk/annualreview2022/assets/pages--network-reliability.f284e66c.pdf','95% restored within 24 h; regional event, not a city-only estimate.'),
        ('london','storm_disruption','UKPN_Eunice_Franklin_restored_24h',95.,'%','2022','UKPN regional network','https://annualreview2022.ukpowernetworks.co.uk/annualreview2022/assets/pages--network-reliability.f284e66c.pdf','Utility reports 95%; rounded figure over its regional service territory.'),
        ('london','storm_disruption','Whipps_Cross_power_basement_flood',1.,'reported incident','2021-07-25','Waltham Forest flood investigation','https://www.walthamforest.gov.uk/sites/default/files/2022-04/Borough-wide%20Section%2019%20Report%20July_August%202021_Final.pdf','Basement housing a main power supply required pumping; not direct feeder observation.'),
        ('london','utility_infrastructure','EPN_HV_underground_km',21670.,'km','2025-2026 RIG submission','UKPN EPN licence area','https://ukpowernetworks.opendatasoft.com/explore/assets/visualisation-ukpn-network-statistics/view/','EPN is an east England licence area, not a citywide Greater London measure.'),
        ('london','utility_infrastructure','EPN_LV_underground_km',41842.,'km','2025-2026 RIG submission','UKPN EPN licence area','https://ukpowernetworks.opendatasoft.com/explore/assets/visualisation-ukpn-network-statistics/view/','EPN is an east England licence area, not a citywide Greater London measure.'),
        ('london','utility_infrastructure','EPN_HV_overhead_km',18580.,'km','2025-2026 RIG submission','UKPN EPN licence area','https://ukpowernetworks.opendatasoft.com/explore/assets/visualisation-ukpn-network-statistics/view/','EPN is an east England licence area, not a citywide Greater London measure.'),
        ('london','utility_infrastructure','EPN_LV_overhead_km',8879.,'km','2025-2026 RIG submission','UKPN EPN licence area','https://ukpowernetworks.opendatasoft.com/explore/assets/visualisation-ukpn-network-statistics/view/','EPN is an east England licence area, not a citywide Greater London measure.'),
        ('london','utility_infrastructure','LPN_HV_underground_km',12963.,'km','2025-2026 RIG submission','UKPN LPN licence area','https://ukpowernetworks.opendatasoft.com/explore/assets/visualisation-ukpn-network-statistics/view/','Network-dashboard snapshot; LPN is a licence area, not all Greater London.'),
        ('london','utility_infrastructure','LPN_LV_underground_km',23095.,'km','2025-2026 RIG submission','UKPN LPN licence area','https://ukpowernetworks.opendatasoft.com/explore/assets/visualisation-ukpn-network-statistics/view/','Network-dashboard snapshot; LPN is a licence area, not all Greater London.'),
        ('london','utility_infrastructure','LPN_LV_overhead_km',.22,'km','2025-2026 RIG submission','UKPN LPN licence area','https://ukpowernetworks.opendatasoft.com/explore/assets/visualisation-ukpn-network-statistics/view/','Network-dashboard snapshot; LPN is a licence area, not all Greater London.'),
    ]
    manifest = {entry['url']:entry for entry in json.loads(resolve(CORROBORATION_CATALOG_KEY).read_text())}
    network_api = 'https://ukpowernetworks.opendatasoft.com/api/explore/v2.1/catalog/datasets/ukpn-network-statistics/records?limit=10'
    network_entry = manifest.get(network_api, {})
    network_fields = {'HV_underground_km':'hv_cables_underground', 'LV_underground_km':'lv_cables_underground',
                      'HV_overhead_km':'hv_cables_overhead_lines', 'LV_overhead_km':'lv_cables_overhead_lines'}
    network_data = json.loads(resolve(network_entry['path']).read_text())['results'] if network_entry.get('status') == 'downloaded' else []
    for city,topic,metric,value,unit,period,scope,url,caveat in web:
        if metric.startswith(('EPN_', 'LPN_')) and network_data:
            license_code = metric[:3]
            item = next(item for item in network_data if '('+license_code+')' in item['licence_area'])
            value = float(item[network_fields[metric[4:]]])
            url = network_api
            caveat += ' Unrounded API value; dashboard displays rounded values.'
        entry = manifest.get(url, {})
        if entry.get('status', '').startswith('downloaded'):
            snapshot = entry['path']
            if digest(snapshot) != entry['sha256']:
                raise ValueError('External source snapshot hash mismatch: '+snapshot)
            if not entry.get('tls_certificate_verified', True):
                caveat += ' Snapshot downloaded after TLS certificate expiration; independently consulted public indexed copy.'
            add(city,topic,metric,value,unit,period,scope,source=snapshot,url=url,caveat=caveat,source_kind='official_web_snapshot')
        else:
            add(city,topic,metric,value,unit,period,scope,url=url,caveat=caveat+' Local snapshot unavailable; see download manifest.',source_kind='official_web_no_local_snapshot')

    site = SITE.relative_to(REPO)
    wsd_source = (site/'hongkong/solar/meta.json').as_posix()
    for record in json.loads(resolve(wsd_source).read_text()).get('wsd_floating_pv', []):
        add('hongkong','solar_yield','WSD_CSDI_'+str(record['RESERVOIR']).split('/')[0].strip().replace(' ','_'),
            float(record['RENEWABLE_ENERGY']),'kWh',record['FINANCIAL_YEAR'],
            'WSD reservoir financial-year reported generation',wsd_source,
            'wsd_floating_pv OBJECTID='+str(record['OBJECTID']),
            url='https://portal.csdi.gov.hk/csdi-webpage/dataset/wsd_rcd_1668136411916_32010',
            caveat='Stored WSD CSDI record; installed capacity and operation-period matching are not established.',source_kind='model_input_file')

    for city in CITIES:
        annual, _, meta = solar_profile(city)
        modelsource = (site / city / 'solar/meta.json').as_posix()
        clear = float(meta['annual_clear_sky_ghi_kwh_m2'])
        add(city,'solar_model','clear_sky_irradiance',clear,'kWh/m2/year','2025',
            'pvlib Ineichen model scenario',modelsource,'solar location and Linke turbidity',
            caveat='Modelled clear sky; not an observation.',source_kind='model_input_file')
        add(city,'solar_model','annual_yield',float(annual),'kWh/kWp/year','2025',
            'pvlib model scenario with cloud factor and performance ratio',modelsource,
            'solar location and Linke turbidity',caveat='Scenario assumption, not directly measured yield.',source_kind='model_input_file')
        A,w,_,_,_=economic_matrix(city)
        star=(A*w[None,:])/w[:,None]
        for name,matrix in [('technical_A',A),('normalized_Astar',star)]:
            rho=float(np.max(np.abs(np.linalg.eigvals(matrix))))
            multiplier=float(np.linalg.inv(np.eye(len(w))-matrix).sum(axis=0).mean())
            src='_sandbox/2026-10-31-sim-service/zs/city_nexus_engine.py'
            for metric,value in [('spectral_radius',rho),('mean_type_I_output_multiplier',multiplier)]:
                add(city,'io_scenario',name+'_'+metric,value,'ratio','scenario parameters',
                    'Assumed nine-sector scenario matrix',src,'CITY_IO_PROFILES; calculation in v5_solver.economic_matrix',
                    caveat='Scenario benchmark with inherited sector weights; not an empirical city IO survey.',source_kind='model_input_file')
    return pd.DataFrame(rows)
