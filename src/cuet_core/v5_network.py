"""Same-OD street routes and synthetic dual-source reliability, not real feeders."""
import gzip,json
from functools import lru_cache
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components,dijkstra
from shapely import covers, points as geometry_points
from shapely.geometry import Point
from .v5_config import ROOT,REPO,SITE,P
from .v5_coastal_data import meta,wards,physical_samples,lognormal_damage

@lru_cache(None)
def stations(city):
 if city=='london':
  # Undo the dashboard's125-anchor truncation using its actual OSM source.
  path=REPO/'_sandbox/2026-10-28-earth-dashboard/prep/work/london/osm_points.parquet'
  d=pd.read_parquet(path,columns=['osm_id','lon','lat','other_tags']);mask=d.other_tags.fillna('').str.contains('"power"=>"substation"',regex=False)
  q=d[mask].copy();return q[['lon','lat']].to_numpy(),str(path)
 m=json.loads((SITE/city/'lifelines/assets.json').read_text());q=[(a['lon'],a['lat']) for a in m['assets'] if any(t.get('sector')=='power' and t.get('subtype')=='变电站' for t in a.get('sector_tags',[]))]
 return np.array(q),str(SITE/city/'lifelines/assets.json')

BRIDGE_MODE = 'component_bridge_only'
LEGACY_WELD_MODE = 'shortcut_and_bridge'
WELD_MODES = (BRIDGE_MODE, LEGACY_WELD_MODE)
ENDPOINT_POLICY = (
 'OD endpoints were registered once on the largest component of the legacy '
 '75 m shortcut_and_bridge graph and held fixed across weld modes and radii. '
 'Explicit snap connectors are included. Unreachable routes have zero access.'
)
BRIDGE_ENDPOINT_POLICY = (
 'Sensitivity: OD endpoints were reselected on the largest component of the '
 '75 m component_bridge_only graph and held fixed across tested radii. '
 'Explicit snap connectors are included. Unreachable routes have zero access.'
)
ENDPOINT_POLICIES = {LEGACY_WELD_MODE: ENDPOINT_POLICY, BRIDGE_MODE: BRIDGE_ENDPOINT_POLICY}
ENDPOINT_REFERENCE_RADIUS_M = 75.


@lru_cache(None)
def _road_geometry(city):
 """Decode real OSM polylines once and retain their original road IDs."""
 c=SITE/city;j=json.loads((c/'roadnet/road_edges.json').read_text());raw=gzip.decompress((c/'roadnet/road_edges.bin.gz').read_bytes());ne=j['n_edges'];nv=j['n_vertices'];counts=np.frombuffer(raw,'<u2',count=ne).astype(int)
 if counts.sum()!=nv or len(raw)!=2*ne+4*nv:raise ValueError('Road payload size mismatch')
 xy=np.frombuffer(raw,'<u2',offset=ne*2).reshape(nv,2);ends=np.cumsum(counts);starts=np.r_[0,ends[:-1]];bb=j['bbox'];origin=meta(city)['origin'];scale=np.array([origin['kx'],origin['ky']]);geo=xy/65535*(np.array(bb[2:])-bb[:2])+bb[:2];proj=geo*scale
 keys=(xy[:,0].astype('u4')<<16)|xy[:,1].astype('u4');unique,inv=np.unique(np.r_[keys[starts],keys[ends-1]],return_inverse=True);u,v=inv[:ne],inv[ne:]
 node_geo=np.column_stack([unique>>16,unique&65535])/65535*(np.array(bb[2:])-bb[:2])+bb[:2];nodes=node_geo*scale
 segment=np.r_[np.linalg.norm(np.diff(proj,axis=0),axis=1),0.];segment[ends-1]=0.;length=np.add.reduceat(segment,starts);length=np.maximum(length,1e-6)
 original=(pd.DataFrame(dict(u=np.minimum(u,v),v=np.maximum(u,v),length=length,road=np.arange(ne)))
           .sort_values(['u','v','length','road']).drop_duplicates(['u','v']).reset_index(drop=True))
 return nodes,node_geo,scale,original,ne


def _adjacency(edges, n):
 """Store each real undirected edge once per direction."""
 reverse=edges[edges.u.ne(edges.v)]
 return csr_matrix((np.r_[edges.length,reverse.length],
                    (np.r_[edges.u,reverse.v],np.r_[edges.v,reverse.u])),shape=(n,n))


def _minimum_component_bridges(pairs, lengths, labels):
 """Kruskal forest over pre-weld components, with ties resolved by node ID."""
 roots=np.arange(labels.max()+1)
 sizes=np.ones(len(roots),dtype=int)
 def find(component):
  while roots[component]!=component:
   roots[component]=roots[roots[component]]
   component=roots[component]
  return component

 selected=[]
 for i in np.lexsort((pairs[:,1],pairs[:,0],lengths)):
  u,v=pairs[i]
  a,b=find(labels[u]),find(labels[v])
  if a==b:
   continue
  if sizes[a]<sizes[b]:
   a,b=b,a
  roots[b]=a
  sizes[a]+=sizes[b]
  selected.append(i)
 return np.asarray(selected,dtype=int)


@lru_cache(None)
def graph(city,weld_radius_m=P['weld_radius_m'],mode=BRIDGE_MODE):
 """Route on preserved OSM edges plus a minimum forest of gap bridges."""
 if mode not in WELD_MODES:
  raise ValueError(f'Unknown road weld mode: {mode}')
 if not np.isfinite(weld_radius_m) or weld_radius_m<0:
  raise ValueError('Road weld radius must be finite and nonnegative')

 nodes,node_geo,scale,original,ne=_road_geometry(city)
 before_count,before_labels=connected_components(_adjacency(original,len(nodes)),directed=False)
 pairs=cKDTree(nodes).query_pairs(weld_radius_m,output_type='ndarray')
 if mode==BRIDGE_MODE:
  # Nodes in different components cannot already share a real direct edge.
  pairs=pairs[before_labels[pairs[:,0]]!=before_labels[pairs[:,1]]]
 else:
  pairs=pairs[np.lexsort((pairs[:,1],pairs[:,0]))]
 lengths=np.linalg.norm(nodes[pairs[:,0]]-nodes[pairs[:,1]],axis=1)
 if mode==BRIDGE_MODE:
  chosen=_minimum_component_bridges(pairs,lengths,before_labels)
  pairs,lengths=pairs[chosen],lengths[chosen]
 weld=pd.DataFrame(dict(u=pairs[:,0],v=pairs[:,1],length=lengths,road=-1))
 edges=pd.concat([original,weld],ignore_index=True)
 replaced=0
 if mode==LEGACY_WELD_MODE:
  # Reproduce the original shortest-edge rule only for the comparison.
  edges=edges.sort_values('length').drop_duplicates(['u','v'])
  edges=edges[edges.u.ne(edges.v)].reset_index(drop=True)
  replaced=int(len(edges[edges.road.lt(0)].merge(original,on=['u','v'])))
 adjacency=_adjacency(edges,len(nodes))
 after_count,labels=connected_components(adjacency,directed=False)
 main=np.flatnonzero(labels==np.argmax(np.bincount(labels)))
 mid=(node_geo[edges.u.to_numpy()]+node_geo[edges.v.to_numpy()])/2
 edge_lookup={tuple(pair):i for i,pair in enumerate(edges[['u','v']].to_numpy())}
 synthetic=edges[edges.road.lt(0)]
 stats=dict(
  base_osm_edge_count=ne, unique_osm_edge_count=len(original),
  welded_graph_edge_count=len(edges), polyline_lengths_used=True, weld_mode=mode,
  before_component_count=before_count, after_component_count=after_count,
  synthetic_weld_edge_count=len(synthetic), replaced_osm_edge_count=replaced,
  intra_component_synthetic_edge_count=int(
   np.count_nonzero(before_labels[synthetic.u]==before_labels[synthetic.v])
  ),
 )
 return dict(nodes=nodes,node_geo=node_geo,scale=scale,edges=edges,g=adjacency,main=main,
             before_labels=before_labels,labels=labels,mid=mid,lookup=edge_lookup,**stats)


def route_edges(pred,source,target,lookup):
 out=[];node=int(target)
 for _ in range(len(pred)):
  if node==source:return np.array(out,dtype=int)
  parent=int(pred[node])
  if parent<0:raise ValueError('Unreachable same-OD route')
  out.append(lookup[(min(node,parent),max(node,parent))]);node=parent
 raise ValueError('Route predecessor cycle')

@lru_cache(None)
def topology(city,weld_radius_m=P['weld_radius_m'],mode=BRIDGE_MODE,
             endpoint_reference_mode=LEGACY_WELD_MODE):
 if weld_radius_m==ENDPOINT_REFERENCE_RADIUS_M and mode==endpoint_reference_mode:
  rows,paths,_,_ = _registered_endpoint_topology(city,endpoint_reference_mode)
  return rows,paths
 return _fixed_endpoint_topology(city,weld_radius_m,mode,endpoint_reference_mode)


@lru_cache(None)
def _registered_endpoint_topology(city,endpoint_reference_mode):
 """Choose and lock station IDs and snap targets on the stated 75 m graph."""
 data=graph(city,ENDPOINT_REFERENCE_RADIUS_M,endpoint_reference_mode)
 points,source=stations(city);tree=cKDTree(data['nodes'][data['main']]);power_nodes=data['main'][tree.query(points*data['scale'])[1]]
 legacy=pd.read_csv(ROOT/'tables/v4_exp3_resilience_capacities_decomposition.csv');legacy=legacy[legacy.city.eq('Hong Kong' if city=='hongkong' else 'London')].set_index('unit_code')
 rows=[];paths=[];connectors=[];base_edge_n=len(data['edges']);rng=np.random.default_rng(int(P['seed']));permutation=rng.permutation(len(points))
 for k,(code,poly) in enumerate(wards(city)):
  hub=poly.representative_point();hxy=np.array([hub.x,hub.y])*data['scale'];hubnode=int(data['main'][tree.query(hxy)[1]])
  dist,pred=dijkstra(data['g'],directed=False,indices=hubnode,return_predecessors=True)
  station_snap_m=np.linalg.norm(data['nodes'][power_nodes]-points*data['scale'],axis=1);order=np.argsort(dist[power_nodes]+station_snap_m);primary=int(order[0]);backup=next(int(i) for i in order if power_nodes[i]!=power_nodes[primary]);null=next(int(i) for i in np.roll(permutation,k) if power_nodes[i]!=power_nodes[primary])
  ids=[primary,backup,null];route=[route_edges(pred,hubnode,int(power_nodes[i]),data['lookup']) for i in ids]
  primary_graph_count=len(route[0]);primary_weld_fraction=float(data['edges'].iloc[route[0]].road.eq(-1).mean()) if len(route[0]) else 0.
  def connector_id(a,b):
   if np.linalg.norm((a-b)*data['scale'])<.001:return np.array([],dtype=int)
   index=base_edge_n+len(connectors);connectors.append((a+b)/2);return np.array([index],dtype=int)
  hub_edge=connector_id(np.array([hub.x,hub.y]),data['node_geo'][hubnode])
  for j,idx in enumerate(ids):route[j]=np.r_[route[j],hub_edge,connector_id(points[idx],data['node_geo'][power_nodes[idx]])].astype(int)
  in_ward=sum(poly.covers(Point(p)) for p in points);density=int(np.sum(np.linalg.norm(points*data['scale']-hxy,axis=1)<=P['density_radius_m']))
  euclid=np.linalg.norm(points[primary]*data['scale']-hxy)/1000;road=float(dist[power_nodes[primary]])/1000
  # Same snapped endpoints, plus explicit original-to-node connectors.
  connector=(np.linalg.norm(data['nodes'][hubnode]-hxy)+np.linalg.norm(data['nodes'][power_nodes[primary]]-points[primary]*data['scale']))/1000;road+=connector
  backup_connector=(np.linalg.norm(data['nodes'][hubnode]-hxy)+np.linalg.norm(data['nodes'][power_nodes[backup]]-points[backup]*data['scale']))/1000
  backup_road=float(dist[power_nodes[backup]])/1000+backup_connector
  before_connected=bool(data['before_labels'][hubnode]==data['before_labels'][power_nodes[primary]])
  old_n=int(legacy.loc[code,'n_power_nodes_in_unit']);rows.append(dict(city=city,unit_code=code,operator=legacy.loc[code,'operator'],night_pop=float(legacy.loc[code,'night_pop']),hub_lon=hub.x,hub_lat=hub.y,primary_lon=points[primary,0],primary_lat=points[primary,1],in_ward_nodes=in_ward,legacy_in_ward_nodes=old_n,nearest_fallback_used=bool(in_ward==0),legacy_nearest_fallback_used=bool(old_n==0),n_power_nodes_within_3p5km=density,d_euclid_km=euclid,d_road_km=road,same_od_detour_factor=road/max(euclid,P['routing_euclid_floor_km']),d_k1_km=road,d_k2_km=backup_road,k2_k1_detour_ratio=backup_road/max(road,.001),primary_graph_edge_count=primary_graph_count,primary_connector_count=int(len(route[0])-primary_graph_count),empty_osm_primary_path=primary_graph_count==0,primary_weld_edge_fraction=primary_weld_fraction,primary_route_includes_sampled_connectors=True,before_welding_disconnected=not before_connected,after_welding_disconnected=bool(data['labels'][hubnode]!=data['labels'][power_nodes[primary]]),source_inventory=source,inventory_is_complete=False,inventory_nodes=len(points),street_routes_are_actual_feeders=False,**{q:data[q] for q in ['base_osm_edge_count','welded_graph_edge_count','polyline_lengths_used']}))
  paths.append(dict(primary=route[0],backup=route[1],null=route[2],shared=np.intersect1d(route[0],route[1]),union=np.union1d(route[0],route[1]),null_union=np.union1d(route[0],route[2]),
   hub_node=hubnode,station_indices=ids,power_nodes=power_nodes[ids]))
 out=pd.DataFrame(rows)
 out['primary_unreachable']=out.after_welding_disconnected
 out['backup_unreachable']=out.d_k2_km.isna()
 out['weld_mode']=endpoint_reference_mode
 out['endpoint_policy']=ENDPOINT_POLICIES[endpoint_reference_mode]
 out['endpoint_reference_mode']=endpoint_reference_mode
 out['endpoint_reference_radius_m']=ENDPOINT_REFERENCE_RADIUS_M
 out['hub_snap_node']=[p['hub_node'] for p in paths]
 out['primary_snap_node']=[p['power_nodes'][0] for p in paths]
 out['backup_snap_node']=[p['power_nodes'][1] for p in paths]
 out['primary_station_index']=[p['station_indices'][0] for p in paths]
 out['backup_station_index']=[p['station_indices'][1] for p in paths]
 return out,paths,np.asarray(connectors).reshape(-1,2),power_nodes

def _fixed_endpoint_topology(city, weld_radius_m, mode, endpoint_reference_mode):
 """Re-route the registered OD pairs without snapping to a different component."""
 baseline = graph(city,ENDPOINT_REFERENCE_RADIUS_M,endpoint_reference_mode)
 rows,base_paths,_,_ = _registered_endpoint_topology(city,endpoint_reference_mode)
 rows = rows.copy()
 data = graph(city, weld_radius_m, mode)
 base_count = len(baseline['edges'])
 edge_count = len(data['edges'])
 paths = []
 for idx, path in enumerate(base_paths):
  hub = path['hub_node']
  distances, predecessors = dijkstra(data['g'], directed=False, indices=hub, return_predecessors=True)
  routes, graph_counts = {}, {}
  for name, node in zip(('primary', 'backup', 'null'), path['power_nodes']):
   if not np.isfinite(distances[node]):
    routes[name] = None
    graph_counts[name] = 0
    continue
   connectors = path[name][path[name] >= base_count] + edge_count - base_count
   edges = route_edges(predecessors, hub, node, data['lookup'])
   routes[name] = np.r_[edges, connectors]
   graph_counts[name] = len(edges)
  a, b, n = (routes[name] for name in ('primary', 'backup', 'null'))
  paths.append(dict(primary=a, backup=b, null=n, hub_node=hub,
                    station_indices=path['station_indices'], power_nodes=path['power_nodes'],
                    shared=np.intersect1d(a,b) if a is not None and b is not None else None,
                    union=np.union1d(a,b) if a is not None and b is not None else None,
                    null_union=np.union1d(a,n) if a is not None and n is not None else None))
  count = graph_counts['primary']
  rows.loc[idx, 'after_welding_disconnected'] = a is None
  rows.loc[idx, 'primary_graph_edge_count'] = count
  rows.loc[idx, 'primary_connector_count'] = len(a) - count if a is not None else 0
  rows.loc[idx, 'empty_osm_primary_path'] = a is not None and count == 0
  rows.loc[idx, 'primary_weld_edge_fraction'] = (
      float(data['edges'].iloc[a[:count]].road.eq(-1).mean()) if count
      else 0. if a is not None else np.nan)
  for name, column in [('primary','d_k1_km'), ('backup','d_k2_km')]:
   route = routes[name]
   if route is None:
    rows.loc[idx,column] = np.nan
   else:
    old_edges = path[name][path[name] < base_count]
    new_length = data['edges'].iloc[route[:graph_counts[name]]].length.sum()
    rows.loc[idx,column] += (new_length - baseline['edges'].iloc[old_edges].length.sum()) / 1000.
 rows['welded_graph_edge_count'] = edge_count
 rows['weld_mode'] = mode
 rows['primary_unreachable'] = rows.after_welding_disconnected
 rows['backup_unreachable'] = rows.d_k2_km.isna()
 rows['d_road_km'] = rows.d_k1_km
 rows['same_od_detour_factor'] = rows.d_road_km / rows.d_euclid_km.clip(lower=P['routing_euclid_floor_km'])
 rows['k2_k1_detour_ratio'] = rows.d_k2_km / rows.d_k1_km.clip(lower=.001)
 return rows, paths


@lru_cache(None)
def road_fields(city,level,weld_radius_m=P['weld_radius_m'],mode=BRIDGE_MODE,
                endpoint_reference_mode=LEGACY_WELD_MODE):
 data=graph(city,weld_radius_m,mode)
 _,_,connector_mid,_ = _registered_endpoint_topology(city,endpoint_reference_mode)
 mid=np.vstack([data['mid'],connector_mid]);p=physical_samples(city,level,mid[:,0],mid[:,1]);missing=~np.isfinite(np.column_stack([p['gust'],p['flood'],p['surge']])).all(axis=1)
 # Out-of-dashboard edges remain explicit missing; do not fabricate zero hazard.
 return dict(gust=p['gust'],depth=np.maximum(p['flood'],p['surge']),missing=missing)


def network_state(city,level,params=None):
 p={**P,**(params or {})};radius=p['weld_radius_m']
 mode=p.get('weld_mode',BRIDGE_MODE)
 endpoint_reference_mode=p.get('endpoint_reference_mode',LEGACY_WELD_MODE)
 data=road_fields(city,level,radius,mode,endpoint_reference_mode)
 rows,paths=topology(city,radius,mode,endpoint_reference_mode)
 wind=lognormal_damage(data['gust'],p['tree_wind_median'],p['tree_wind_beta'])*p['tree_exposure_share'];flood=data['depth']>=p['road_flood_threshold'];prob=np.where(data['missing'],np.nan,1-(1-wind)*(1-flood));valid=prob[np.isfinite(prob)]
 if not len(valid):raise ValueError('No known road hazards')
 # Unknown edges use a bounded domain-median scenario, separately flagged.
 prob=np.where(np.isfinite(prob),prob,np.median(valid));primary=[];secondary=[];null=[];hazard=[]
 for path in paths:
  def success(ids):
   if ids is None:return 0.
   return float(np.prod(1-prob[ids])) if len(ids) else 1.
  a=success(path['primary']);b=success(path['backup']);u=success(path['union']);n=success(path['null']);nu=success(path['null_union'])
  # Inclusion-exclusion handles shared road edges exactly under conditional
  # independent Bernoulli edge closures; not independent feeder telemetry.
  k2=np.clip(a+b-u,0,1);nk2=np.clip(a+n-nu,0,1);primary.append(a);secondary.append(k2);null.append(nk2)
  hazard.append(float(np.mean(prob[path['primary']])) if path['primary'] is not None and len(path['primary']) else 0.)
 # Synthetic backup reliability over the emergency horizon. Flood reopening
 # uses the maximum depth on each exact path; wind probabilities decay with
 # clearance. Shared-edge success is evaluated on the actual route union.
 h=np.arange(72,dtype=float);gain=[];ngain=[];route_access=[]
 wind0=np.where(np.isfinite(wind),wind,np.median(wind[np.isfinite(wind)]))
 depth=np.where(np.isfinite(data['depth']),data['depth'],np.nanmedian(data['depth']))
 for path in paths:
  def trace(ids):
   if ids is None:return np.zeros(72)
   if not len(ids):return np.ones(72)
   open_h=max(0.,p['tau_flood_drain_h']*np.log(max(float(depth[ids].max()),1e-12)/p['road_flood_threshold']))
   survival=np.exp(np.log1p(-np.clip(wind0[ids][None,:]*np.exp(-h[:,None]/p['tau_clear_h']),0,1-1e-12)).sum(axis=1))
   # Equality is closed initially (depth >= threshold), reopening after the crossing.
   flooded_initially=float(depth[ids].max())>=p['road_flood_threshold']
   return survival*((h>open_h) if flooded_initially else np.ones(len(h),dtype=bool))
  a=trace(path['primary']);b=trace(path['backup']);u=trace(path['union']);n=trace(path['null']);nu=trace(path['null_union'])
  gain.append(np.clip((b-u)/np.maximum(1-a,1e-12),0,1));ngain.append(np.clip((n-nu)/np.maximum(1-a,1e-12),0,1));route_access.append(a)
 if p.get('freeze_k2_road_clearance',False):
  gain=[np.full_like(trajectory,trajectory[0]) for trajectory in gain]
  ngain=[np.full_like(trajectory,trajectory[0]) for trajectory in ngain]
 out=rows.copy();out['primary_route_access_d0']=primary;out['dual_route_access_d0']=secondary;out['null_dual_route_access_d0']=null
 out['topology_backup_availability_gain_pp']=100*np.mean(gain,axis=1);out['null_backup_availability_gain_pp']=100*np.mean(ngain,axis=1)
 out['source_class']='OSM_geometry_conditional_route_reliability';out['hazard_missing_edge_share']=data['missing'].mean();out['unknown_edge_policy']='Domain-median closure-probability sensitivity, not zero-risk imputation';out['conditional_edge_independence_assumed']=True
 weights=out.night_pop.to_numpy(copy=True);weights/=weights.sum()
 reachable=~out.after_welding_disconnected.to_numpy()
 ceiling=1. if reachable.all() else float(weights[reachable].sum())
 return out,dict(road_access_d0=float(np.dot(weights,primary)),k2_route_gain=float(np.dot(weights,np.mean(gain,axis=1))),null_route_gain=float(np.dot(weights,np.mean(ngain,axis=1))),k2_gain_hourly=np.average(gain,axis=0,weights=weights),null_gain_hourly=np.average(ngain,axis=0,weights=weights),ward_k2_gain_hourly=np.asarray(gain),ward_null_gain_hourly=np.asarray(ngain),road_hourly=np.average(route_access,axis=0,weights=weights),road_access_ceiling=ceiling,edge_closed_share_d0=float(prob.mean()),tau_clear_h=p['tau_clear_h'])


def access_trajectory(state,hours,tau=None,static=False):
 t=np.arange(hours,dtype=float)
 if static:return np.full(hours,state['road_access_d0'])
 ceiling=state.get('road_access_ceiling',1.)
 access=ceiling-(ceiling-state['road_hourly'][-1])*np.exp(-np.maximum(t-71,0)/(tau or state['tau_clear_h']))
 access[:min(hours,72)]=state['road_hourly'][:min(hours,72)]
 return access


NULL_MODES = (
 'citywide_1000_null','same_operator_1000_null','local_proximity_1000_null',
 'distance_matched_same_operator_1000_null',
)
LOCAL_PROXIMITY_RADIUS_M = 5000.
LOCAL_PROXIMITY_MIN_CANDIDATES = 3
DISTANCE_MATCH_BAND = .25
DISTANCE_MATCH_SENSITIVITY_BAND = .50
DISTANCE_MATCH_MIN_CANDIDATES = 3
OPERATOR_SCOPE = ('OSM station coordinates over existing administrative polygons with inherited '
                  'V4 district/borough primary-operator labels; unassigned or conflicting '
                  'station overlays are excluded; labels are territory proxies')
NULL_SCOPE = {
 NULL_MODES[0]: 'Joint citywide station-inventory shuffle excluding the primary snapped node',
 NULL_MODES[1]: 'Joint shuffle restricted to the primary station operator proxy and excluding its snapped node',
 NULL_MODES[2]: ('Joint shuffle within 5 km straight-line distance from the district hub to the '
                 'station coordinate. At least 3 distinct reachable non-primary snapped nodes '
                 'must meet this hard radius. Zero fallback.'),
 NULL_MODES[3]: ('Joint shuffle within the primary station operator proxy and within ±25% of '
                 'the registered backup route length including snap connectors. At least 3 distinct '
                 'non-primary snapped nodes must meet the hard band. Zero fallback.'),
}


@lru_cache(None)
def station_operator_proxies(city):
 """Map station coordinates to inherited administrative operator proxies."""
 rows,_ = topology(city)
 labels = rows.set_index('unit_code').operator.to_dict()
 points,_ = stations(city)
 points = geometry_points(points)
 membership = [[] for _ in points]
 allowed = {'HKEI','CLP','UKPN-LPN','UKPN-EPN','UKPN-SPN','SSEN-SEPD'}
 for unit, polygon in wards(city):
  operator = labels.get(unit)
  if operator not in allowed:
   continue
  for i in np.flatnonzero(covers(polygon,points)):
   membership[i].append(operator)
 result = np.array([x[0] if x and len(set(x))==1 else '' for x in membership])
 result.setflags(write=False)
 return result


def _candidate_pool(mode, acceptable, power_nodes, distance_m, operators, primary,
                    target_distance_m=None, distance_band=DISTANCE_MATCH_BAND, observed_backup=None):
 """Return eligible station indices and whether matching used a fallback."""
 if mode == NULL_MODES[0]:
  return np.flatnonzero(acceptable), False
 if mode in (NULL_MODES[1],NULL_MODES[3]):
  operator = operators[primary]
  pool=np.flatnonzero(acceptable & (operators==operator)) if operator else np.array([],dtype=int)
  if mode == NULL_MODES[1]:
   return pool, False
  if target_distance_m is None or not np.isfinite(target_distance_m) or target_distance_m<=0:
   return np.array([],dtype=int), False
  if not np.isfinite(distance_band) or not 0<distance_band<1:
   raise ValueError('Distance-match band must be between zero and one')
  difference=np.abs(distance_m[pool]-target_distance_m)
  inside=difference <= distance_band*target_distance_m
  matched=pool[inside]
  # Select one inventory record per road node. Keep the observed backup
  # when it belongs to this pool, including exact-distance ties.
  ranked=matched[np.lexsort((matched,matched!=observed_backup,difference[inside]))]
  _,first=np.unique(power_nodes[ranked],return_index=True)
  distinct=ranked[np.sort(first)]
  return (np.sort(distinct) if len(distinct)>=DISTANCE_MATCH_MIN_CANDIDATES
          else np.array([],dtype=int)), False
 if mode != NULL_MODES[2]:
  raise ValueError(f'Unknown topology null mode: {mode}')
 ranked = np.argsort(distance_m,kind='stable')
 ranked = ranked[acceptable[ranked] & (distance_m[ranked]<=LOCAL_PROXIMITY_RADIUS_M)]
 # A snapped road node is one backup corridor endpoint, even if multiple
 # station inventory records share the node. Keep its closest station.
 _, first = np.unique(power_nodes[ranked],return_index=True)
 local = ranked[np.sort(first)]
 return (local if len(local)>=LOCAL_PROXIMITY_MIN_CANDIDATES else np.array([],dtype=int)), False


@lru_cache(maxsize=10)
def _permutation_paths(city,mode=NULL_MODES[0],distance_band=DISTANCE_MATCH_BAND):
 """Fixed Dijkstra paths and joint shuffled assignments, independent of hazard.

 Each draw uses a shared citywide random station order, rotated per hub.
 The first station in that hub's permitted candidate set is assigned.
 """
 data = graph(city,P['weld_radius_m'],BRIDGE_MODE)
 points,_ = stations(city)
 rows,paths = topology(city)
 _,_,_,power_nodes = _registered_endpoint_topology(city,LEGACY_WELD_MODE)
 n,nw = len(points),len(rows)
 rng = np.random.default_rng(int(P['seed']))
 permutations = np.array([rng.permutation(n) for _ in range(1000)],dtype=np.int32)
 station_geo = data['node_geo'][power_nodes]
 station_snap_m = np.linalg.norm((station_geo-points)*data['scale'],axis=1)
 station_needs = station_snap_m>=.001
 connector_mid = [*((station_geo+points)/2)]
 connector_mid.extend((np.array([row.hub_lon,row.hub_lat])+data['node_geo'][path['hub_node']])/2
                      for row,path in zip(rows.itertuples(),paths))
 primary_nodes = np.array([p['station_indices'][0] for p in paths])
 operators = station_operator_proxies(city) if mode in (NULL_MODES[1],NULL_MODES[3]) else None
 base = len(data['edges'])
 mats,assignments,selected_nodes,pool_sizes,pool_fallbacks,observed_in_pool = [],[],[],[],[],[]
 matched_distances_km=[]
 selected_distances_km=[]
 records_distances = mode in (NULL_MODES[2],NULL_MODES[3])
 for k,(row,baseline_path) in enumerate(zip(rows.itertuples(),paths)):
  hubnode = baseline_path['hub_node']
  primary = primary_nodes[k]
  distance,pred = dijkstra(data['g'],directed=False,indices=hubnode,return_predecessors=True)
  hub_geo = np.array([row.hub_lon,row.hub_lat])
  hub_snap_m=np.linalg.norm((data['node_geo'][hubnode]-hub_geo)*data['scale'])
  distance_m,target_m=None,None
  if mode==NULL_MODES[2]:
   distance_m=np.linalg.norm((points-hub_geo)*data['scale'],axis=1)
  elif mode==NULL_MODES[3]:
   distance_m=distance[power_nodes]+station_snap_m+hub_snap_m
   target_m=float(distance_m[baseline_path['station_indices'][1]])
  valid=np.isfinite(distance[power_nodes]) & (power_nodes!=power_nodes[primary])
  if not np.isfinite(distance[power_nodes[primary]]):
   valid[:]=False
  pool, fallback = _candidate_pool(mode,valid,power_nodes,distance_m,operators,primary,target_m,
                                   distance_band,baseline_path['station_indices'][1])
  pool_sizes.append(len(pool))
  pool_fallbacks.append(fallback)
  observed_in_pool.append(baseline_path['station_indices'][1] in pool)
  matched_distances_km.append(distance_m[pool]/1000 if records_distances else np.array([]))
  if not len(pool):
   mats.append(None)
   assignments.append(None)
   selected_nodes.append(np.full(len(permutations),-1,dtype=int))
   if records_distances:
    selected_distances_km.append(np.full(len(permutations),np.nan))
   continue
  shuffled = np.roll(permutations,-k,axis=1)
  allowed = np.zeros(n,dtype=bool)
  allowed[pool] = True
  acceptable = allowed[shuffled]
  chosen = shuffled[np.arange(len(shuffled)),np.argmax(acceptable,axis=1)]
  if np.any(power_nodes[chosen]==power_nodes[primary]):
   raise AssertionError('Primary power node selected as shuffled backup')
  selected_nodes.append(power_nodes[chosen])
  if records_distances:
   selected_distances_km.append(distance_m[chosen]/1000)
  candidates,inverse = np.unique(chosen,return_inverse=True)
  assignments.append(inverse)
  hub_needs=hub_snap_m>=.001
  hub_id=np.array([base+n+k],dtype=int) if hub_needs else np.array([],dtype=int)
  primary_station=np.array([base+primary],dtype=int) if station_needs[primary] else np.array([],dtype=int)
  primary_path=np.r_[route_edges(pred,hubnode,int(power_nodes[primary]),data['lookup']),hub_id,primary_station]
  rix=[];cix=[]
  # First row is the primary path, followed by candidate and union paths.
  def append_path(row_id,ids):
   rix.extend([row_id]*len(ids));cix.extend(ids.tolist())
  append_path(0,primary_path)
  for j,idx in enumerate(candidates):
   sid=np.array([base+idx],dtype=int) if station_needs[idx] else np.array([],dtype=int)
   path=np.r_[route_edges(pred,hubnode,int(power_nodes[idx]),data['lookup']),hub_id,sid]
   append_path(1+j,path);append_path(1+len(candidates)+j,np.union1d(primary_path,path))
  matrix=csr_matrix((np.ones(len(rix)),(rix,cix)),shape=(1+2*len(candidates),base+n+nw))
  mats.append(matrix)
 return dict(matrices=mats,assignments=assignments,connector_mid=np.asarray(connector_mid),primary_station_indices=primary_nodes,power_nodes=power_nodes,selected_power_nodes=np.asarray(selected_nodes),candidate_count=np.asarray(pool_sizes),
             local_fallback=np.asarray(pool_fallbacks),observed_backup_in_pool=np.asarray(observed_in_pool),
             matched_distances_km=matched_distances_km,
             selected_distances_km=np.asarray(selected_distances_km),
             primary_operator=None if operators is None else operators[primary_nodes],
             operator_inventory_count=None if operators is None else int(np.count_nonzero(operators)))


@lru_cache(maxsize=8)
def _permutation_null_cached(city,level,wind_median,wind_beta,exposure,flood_threshold,clear_h,drain_h,mode,distance_band):
 data=road_fields(city,level,P['weld_radius_m'],BRIDGE_MODE);route=_permutation_paths(city,mode,distance_band);base=len(graph(city,P['weld_radius_m'],BRIDGE_MODE)['edges'])
 # The original topology connectors are replaced with all station and hub
 # connector midpoints; their physical forcing is sampled once per level.
 mid=route['connector_mid'];extra=physical_samples(city,level,mid[:,0],mid[:,1])
 gust=np.r_[data['gust'][:base],extra['gust']];depth=np.r_[data['depth'][:base],np.maximum(extra['flood'],extra['surge'])]
 wind=lognormal_damage(gust,wind_median,wind_beta)*exposure
 # Match network_state's declared domain-median handling for unknown edges.
 native_wind=lognormal_damage(data['gust'],wind_median,wind_beta)*exposure
 wind=np.where(np.isfinite(wind),wind,np.nanmedian(native_wind));depth=np.where(np.isfinite(depth),depth,np.nanmedian(data['depth']))
 h=np.arange(72,dtype=float);log_survival=np.log1p(-np.clip(wind[:,None]*np.exp(-h[None,:]/clear_h),0,1-1e-12));out=[]
 for matrix,assignment in zip(route['matrices'],route['assignments']):
  if matrix is None:
   out.append(np.full((1000,72),np.nan))
   continue
  survival=np.exp(matrix@log_survival);maxdepth=np.zeros(matrix.shape[0])
  for j in range(matrix.shape[0]):
   ids=matrix.indices[matrix.indptr[j]:matrix.indptr[j+1]]
   if len(ids):maxdepth[j]=depth[ids].max()
  open_h=np.maximum(0.,drain_h*np.log(np.maximum(maxdepth,1e-12)/flood_threshold))
  survival*=np.where(maxdepth[:,None]>=flood_threshold,h[None,:]>open_h[:,None],True)
  n=(matrix.shape[0]-1)//2;a=survival[0];b=survival[1:1+n];u=survival[1+n:]
  gains=np.clip((b-u)/np.maximum(1-a,1e-12),0,1)
  out.append(gains[assignment])
 result=np.asarray(out);result.setflags(write=False)
 return result


def permutation_null(city,level,params=None,mode=NULL_MODES[0],distance_band=DISTANCE_MATCH_BAND):
 """Joint district × 1000 × hour shuffled backup gains (same 72 h as k2).

 Percent reductions require multiplying each trajectory by the caller's
 matching grid-deficit vector and dividing by that vector's sum. Aggregate
 the *joint draws* before taking confidence intervals or p-values.
 """
 p={**P,**(params or {})}
 return _permutation_null_cached(city,int(level),*[float(p[k]) for k in ('tree_wind_median','tree_wind_beta','tree_exposure_share','road_flood_threshold','tau_clear_h','tau_flood_drain_h')],mode,distance_band)
