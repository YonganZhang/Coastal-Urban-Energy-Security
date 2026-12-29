"""Read-only source/schema audit before V5 scientific acceptance is decided.

No macro observations, fragility coefficients or validated flags are invented.
This is a preflight utility, not the requested coupled solver.
"""
from __future__ import annotations
import gzip
import hashlib
import json
from pathlib import Path
import numpy as np

import os
ROOT = Path(os.environ.get("CUET_DATA_ROOT", Path(__file__).resolve().parents[2] / "upstream")) / "paper3_hongkong_zeus"
SITE=ROOT.parent/'_sandbox/2026-10-28-earth-dashboard/site/data'
SITES={
 'hongkong': [('HK_FPV_PloverCove',114.253,22.463),('HK_FPV_HighIsland',114.349,22.369),('HK_FPV_TaiLamChung',114.027,22.384),('HK_RTPV_KowloonUrban',114.170,22.315),('HK_RTPV_NewTerritoriesInd',114.015,22.445)],
 'london': [('LDN_FPV_QueenMary',-.4645,51.4148),('LDN_FPV_KingGeorgeV',-.0155,51.6488),('LDN_FPV_WilliamGirling',-.0205,51.6305),('LDN_RTPV_CityCanary',-.055,51.510),('LDN_RTPV_OuterResidential',-.280,51.535)]}


def fingerprint(path):
 p=Path(path)
 return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())


def sample_terrain(cdir,lon,lat):
 m=json.loads((cdir/'terrain.json').read_text());d=m['dom']
 if m['unit']!='dm' or m['row0']!='north' or not m['layout'].startswith('int16 z['):raise ValueError('Unsupported terrain schema')
 if not d['lon0']<=lon<=d['lon1'] or not d['lat0']<=lat<=d['lat1']:raise ValueError('Site outside terrain domain')
 raw=gzip.decompress((cdir/'terrain.bin.gz').read_bytes());n=m['nrow']*m['ncol']
 if len(raw)!=3*n:raise ValueError('Terrain payload length mismatch')
 i=int(np.rint((lon-d['lon0'])/(d['lon1']-d['lon0'])*(m['ncol']-1)));j=int(np.rint((d['lat1']-lat)/(d['lat1']-d['lat0'])*(m['nrow']-1)))
 z=np.frombuffer(raw,dtype='<i2',count=n).reshape(m['nrow'],m['ncol'])
 sea=np.frombuffer(raw,dtype='u1',count=n,offset=2*n).reshape(m['nrow'],m['ncol'])
 return dict(terrain_elevation_m=float(z[j,i])/10,terrain_row=j,terrain_col=i,sea_mask=int(sea[j,i]),sampling='Nearest stored terrain node; north-origin; decoded int16 decimetres. No engineered crest substitution.')


def resolve(cdir,sid):
 matches=[p for p in (cdir/'svc').glob(sid+'*') if p.is_dir()]
 if len(matches)!=1:raise ValueError('Missing or ambiguous pinned scenario: '+sid)
 return matches[0]


def run():
 frozen=sorted([*ROOT.glob('src/v4_*.py'),*ROOT.glob('tables/v4_*.csv'),*ROOT.glob('tests/test_v4_*.py'),ROOT/'manuscript/V4_HK_LONDON_MANUSCRIPT.md'])
 before=[fingerprint(p) for p in frozen];terrain=[];scenarios=[];sources={str(p):fingerprint(p) for p in [ROOT.parent/'_sandbox/2026-10-28-earth-dashboard/site/js/city.js',ROOT.parent/'_sandbox/2026-10-31-sim-service/zs/frames.py']}
 for city,sites in SITES.items():
  c=SITE/city;pins=json.loads((c/'level-pins.json').read_text())
  for path in ['terrain.json','terrain.bin.gz','level-pins.json','env/index.json','solar/meta.json','roadnet/road_edges.json']:
   sources[str(c/path)]=fingerprint(c/path)
  for name,lon,lat in sites:terrain.append(dict(city=city,site_id=name,lon=lon,lat=lat,**sample_terrain(c,lon,lat)))
  for hazard in ['typhoon_wind','pluvial_flood','storm_surge']:
   for level,sid in enumerate(pins['hazards'][hazard],1):
    s=resolve(c,sid);mp=s/'manifest.json';m=json.loads(mp.read_text());dash=m['dashboard'];dp=s/dash['meta'];bp=s/dash['bin'];dm=json.loads(dp.read_text());raw=gzip.decompress(bp.read_bytes())
    expected=dm['frames']*dm['nx']*dm['ny']*(4 if dash['kind']=='wind' else 1)
    if len(raw)!=expected:raise ValueError('Dashboard payload length mismatch: '+str(bp))
    for path in [mp,dp,bp]:sources[str(path)]=fingerprint(path)
    if dash['kind']=='wind':
     a=np.frombuffer(raw,'<i2').reshape(2,dm['frames'],dm['ny'],dm['nx'])/100
     values=np.hypot(a[0],a[1]).max(axis=0)
     if abs(values.max()-dm['max_speed_ms'])>.02:raise ValueError('Wind maximum disagrees with canonical planar schema')
    else:values=np.frombuffer(raw,'u1').reshape(dm['frames'],dm['ny'],dm['nx']).max(axis=0)/100
    scenarios.append(dict(city=city,hazard=hazard,level=level,scenario_key=sid,return_period_yr=m.get('probability',{}).get('return_period_yr'),source_manifest=str(mp),dashboard_meta=str(dp),dashboard_payload_sha256=sources[str(bp)]['sha256'],payload_shape=([2,dm['frames'],dm['ny'],dm['nx']] if dash['kind']=='wind' else [dm['frames'],dm['ny'],dm['nx']]),payload_bytes=len(raw),expected_bytes=expected,native_unit=dm.get('unit'),domain_p95_native=float(np.quantile(values,.95)),domain_max_native=float(values.max()),intensity=m.get('scenario',{}).get('intensity'),driving_model=dm.get('model') or dm.get('source'),macro_outage_calibrated=False,macro_loocv_validated=False,private_feeder_scada_validated=False,scope='Schema/forcing audit only; no new fragility or outage model executed'))
 if before!=[fingerprint(p) for p in frozen]:raise AssertionError('Frozen V4 evidence changed')
 out=dict(status='PREFLIGHT_ONLY_NOT_V5_SOLVER_COMPLETE',frozen_v4_files=before,frozen_v4_unchanged=True,site_coordinate_basis='Exact candidate coordinates from frozen v4_tri_port_hk_london.py; elevations independently sampled from terrain raster',sites=terrain,scenarios=scenarios,sources=list(sources.values()),scientific_acceptance_pending=True)
 dest=ROOT/'review/v5_preflight_audit.json'
 if dest.exists():raise FileExistsError('Preserve previous audit evidence: '+str(dest))
 dest.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
 print(json.dumps(dict(status=out['status'],sites=terrain,scenario_count=len(scenarios),frozen_v4_unchanged=True),indent=2))

if __name__=='__main__':run()
