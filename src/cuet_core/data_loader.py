"""Read-only physical assets. Nearest services/district seeds are scenario proxies."""
from pathlib import Path
import gzip,hashlib,json,os,sys
import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt,uniform_filter
from scipy.spatial import cKDTree
import os
ROOT = Path(os.environ.get("CUET_DATA_ROOT", Path(__file__).resolve().parents[2] / "upstream")) / "paper3_hongkong_zeus"
REPO=ROOT.parent
DATA=REPO/'_sandbox/2026-10-28-earth-dashboard/site/data/hongkong'
ORIGIN=(114.1645,22.2795); KX=103009.45279215202; KY=110574.
DISTRICTS=[('Central and Western',114.151,22.282),('Wan Chai',114.177,22.277),('Eastern',114.223,22.284),('Southern',114.207,22.245),('Yau Tsim Mong',114.171,22.313),('Sham Shui Po',114.158,22.331),('Kowloon City',114.190,22.329),('Wong Tai Sin',114.196,22.343),('Kwun Tong',114.224,22.313),('Kwai Tsing',114.119,22.355),('Tsuen Wan',114.095,22.373),('Tuen Mun',113.974,22.391),('Yuen Long',114.030,22.446),('North',114.145,22.500),('Tai Po',114.170,22.452),('Sha Tin',114.193,22.381),('Sai Kung',114.273,22.381),('Islands',113.951,22.252)]
def xy(lon,lat):return np.column_stack(((np.asarray(lon)-ORIGIN[0])*KX,(np.asarray(lat)-ORIGIN[1])*KY))
def fingerprint(p):
 p=Path(p);digest=hashlib.sha256()
 with p.open('rb') as handle:
  for block in iter(lambda:handle.read(8*1024*1024),b''):digest.update(block)
 return {'path':str(p),'bytes':p.stat().st_size,'sha256':digest.hexdigest()}
def source_paths():
 return sorted([DATA/'terrain.json',DATA/'terrain.bin.gz',DATA/'buildings.json',DATA/'lifelines/assets.json',DATA/'lifelines/lines.geojson',DATA/'conditional-benchmarks.json',REPO/'_sandbox/2026-10-29-citytwin/ct/hongkong_ports.py',REPO/'_outputs/zeus-v4-slice12/hong-kong-validation.md',*list((DATA/'bld').glob('*.bin.gz'))])
_GUARDED=False
def install_readonly_guard():
 global _GUARDED
 if _GUARDED:return
 def allowed(v):
  if isinstance(v,int):return
  p=Path(os.fsdecode(v)).resolve()
  if p!=ROOT and ROOT not in p.parents:raise PermissionError(f'Write outside owned module rejected: {p}')
 def hook(event,args):
  if event=='open':
   _,mode,flags=args
   if (isinstance(mode,str) and any(k in mode for k in 'wax+')) or (isinstance(flags,int) and flags & (os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):allowed(args[0])
  elif event in {'os.remove','os.rmdir','os.mkdir','os.chmod','os.utime','os.truncate','os.symlink','os.link'}:allowed(args[0]); (allowed(args[1]) if event in {'os.symlink','os.link'} else None)
  elif event in {'os.rename','os.replace'}:allowed(args[0]);allowed(args[1])
 sys.addaudithook(hook);_GUARDED=True

def decode_buildings():
 meta=json.loads((DATA/'buildings.json').read_text());assert meta['exposure']['costUSD'] is None and meta['exposure']['occupants'] is None
 blocks=[]
 for name in [f"t_{t['i']}_{t['j']}.bin.gz" for t in meta['tiles']]+['tall.bin.gz']:
  raw=gzip.decompress((DATA/'bld'/name).read_bytes());n,nv,nr,_=np.frombuffer(raw,'<u4',4);n=int(n);offset=16
  def take(dtype,count):
   nonlocal offset
   a=np.frombuffer(raw,dtype,count,offset).copy();offset+=a.nbytes;offset=(offset+3)//4*4;return a
  ids=take('<u4',n);rings=take('<u2',n);take('<u2',n)
  vals=[take('<f4',n) for _ in range(6)];attr=take('u1',n*24).reshape(n,24)
  coords=take('<f4',int(nv)*2).reshape(-1,2);areas=[];start=0
  for count in rings:
   c=coords[start:start+int(count)].astype(float);areas.append(abs(np.sum(c[:,0]*np.roll(c[:,1],-1)-c[:,1]*np.roll(c[:,0],-1)))/2);start+=int(count)
  # Costs/occupants have unavailable zero sentinels in binary; expose null only.
  assert np.all(vals[4]==0) and np.all(vals[5]==0)
  blocks.append(pd.DataFrame({'building_id':ids,'height_m':vals[1],'x':vals[2],'y':-vals[3],'footprint_m2':areas,'use':np.array(meta['useCodes'])[attr[:,0]],'costUSD':None,'occupants':None,'floor_area_m2':None}))
 b=pd.concat(blocks,ignore_index=True);assert len(b)==meta['count'] and b.building_id.nunique()==len(b)
 return b

def load_world():
 meta=json.loads((DATA/'terrain.json').read_text());nr,nc=meta['nrow'],meta['ncol'];raw=gzip.decompress((DATA/'terrain.bin.gz').read_bytes());n=nr*nc
 assert len(raw)==n*3
 z=np.frombuffer(raw,'<i2',n).reshape(nr,nc).astype(float)/10;sea=np.frombuffer(raw,'u1',n,n*2).reshape(nr,nc).astype(bool)
 dx=(meta['dom']['lon1']-meta['dom']['lon0'])*KX/(nc-1);dy=(meta['dom']['lat1']-meta['dom']['lat0'])*KY/(nr-1)
 gz=np.gradient(z,dy,dx);slope=np.hypot(*gz);depression=np.maximum(0,uniform_filter(z,17)-z);coast=distance_transform_edt(~sea,sampling=(dy,dx))
 def sample(lon,lat):
  j=np.clip(np.rint((np.asarray(lon)-meta['dom']['lon0'])*KX/dx).astype(int),0,nc-1);i=np.clip(np.rint((meta['dom']['lat1']-np.asarray(lat))*KY/dy).astype(int),0,nr-1)
  return {k:v[i,j] for k,v in {'z_m':z,'slope':slope,'depression_m':depression,'coast_m':coast,'sea':sea}.items()}
 b=decode_buildings();b['gx']=np.floor(b.x/500).astype(int);b['gy']=np.floor(b.y/500).astype(int)
 cells=b.groupby(['gx','gy']).agg(footprint_m2=('footprint_m2','sum'),building_count=('building_id','size')).reset_index();cells['x']=(cells.gx+.5)*500;cells['y']=(cells.gy+.5)*500
 for use in ['RES','COM','IND','OTHER']:
  g=b[b.use==use].groupby(['gx','gy']).footprint_m2.agg(['sum','size']);keys=pd.MultiIndex.from_frame(cells[['gx','gy']]);cells[f'{use}_m2']=g['sum'].reindex(keys,fill_value=0).values;cells[f'{use}_count']=g['size'].reindex(keys,fill_value=0).values
 def enrich(df):
  if 'lon' not in df:df['lon']=ORIGIN[0]+df.x/KX;df['lat']=ORIGIN[1]+df.y/KY
  df['x'],df['y']=xy(df.lon,df.lat).T
  for k,v in sample(df.lon,df.lat).items():df[k]=v
  seeds=xy([a[1] for a in DISTRICTS],[a[2] for a in DISTRICTS]);df['district_proxy']=cKDTree(seeds).query(df[['x','y']])[1]
 enrich(cells)
 assets=json.loads((DATA/'lifelines/assets.json').read_text())['assets'];features=json.loads((DATA/'lifelines/lines.geojson').read_text())['features'];lineids={f['properties']['id'] for f in features}
 facilities=pd.DataFrame([dict(id=a['id'],name=a.get('name',''),lon=a['lon'],lat=a['lat'],sector=a['sector_tags'][0]['sector'],subtype=a['sector_tags'][0]['subtype']) for a in assets if a['id'] not in lineids]);enrich(facilities)
 lines=[]
 for f in features:
  a=f['properties'];coords=np.asarray(f['geometry']['coordinates']);coords=coords[:,:2];pos=xy(coords[:,0],coords[:,1]);lines.append(dict(id=a['id'],sector=a['sector_tags'][0]['sector'],subtype=a['sector_tags'][0]['subtype'],lon=coords[:,0].mean(),lat=coords[:,1].mean(),length_m=np.linalg.norm(np.diff(pos,axis=0),axis=1).sum(),start=tuple(np.round(coords[0],6)),end=tuple(np.round(coords[-1],6))))
 lines=pd.DataFrame(lines);enrich(lines)
 import networkx as nx
 roads=lines[lines.subtype=='road'].copy();graph=nx.Graph();graph.add_edges_from(zip(roads.start,roads.end));bridges={frozenset(e) for e in nx.bridges(graph)};roads['bridge']=np.array([frozenset((a,b)) in bridges for a,b in zip(roads.start,roads.end)],float)
 tree=cKDTree(cells[['x','y']]);roadcell=tree.query(roads[['x','y']])[1];length=np.bincount(roadcell,weights=roads.length_m,minlength=len(cells));bl=np.bincount(roadcell,weights=roads.length_m*roads.bridge,minlength=len(cells));cells['road_length_m']=length;cells['chokepoint_proxy']=np.divide(bl,length,out=np.ones(len(cells)),where=length>0)
 # Local endpoint graph bridges are diagnostic proxies; missing cross-tile paths/OSM topology can inflate them.
 fcell=tree.query(facilities[['x','y']])[1];facilities['cell']=fcell
 catch={}
 for s in ['power','water','telecom','health','fire','portair','oilgas','transport','education']:
  idx=np.flatnonzero(facilities.sector.values==s)
  if s=='health':idx=idx[facilities.iloc[idx].subtype.values=='hospital']
  if s=='water':idx=idx[facilities.iloc[idx].subtype.isin(['净水厂','水塔与配水池','泵站']).values]
  if s=='power':idx=idx[facilities.iloc[idx].subtype.values=='变电站']
  if len(idx):catch[s]=idx[cKDTree(facilities.iloc[idx][['x','y']]).query(cells[['x','y']])[1]]
 assert len(facilities)==3565 and len(lines)==38874 and len(roads)==37427
 core=facilities.subtype.isin(['发电厂','变电站','油气工业与储罐','港区','净水厂','电信局与数据中心','hospital'])
 return dict(cells=cells,facilities=facilities,lines=lines,roads=roads,roadcell=roadcell,catch=catch,buildings=b,core=np.flatnonzero(core),terrain_meta=meta)
