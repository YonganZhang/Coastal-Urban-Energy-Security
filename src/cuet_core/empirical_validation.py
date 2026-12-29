"""Empirical-reference reconstruction scores, distinct from predictive validation."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from .data_loader import ROOT, fingerprint

CANONICAL_ZEUS = ROOT.parent
SLICE=CANONICAL_ZEUS/'_outputs/zeus-v4-slice12b'


def score_reconstruction(native, digitized):
    """Score chart reconstruction only at bracketed, non-missing chart samples.

    No interpolation across missing chart entries; gauge interpolation requires
    two native samples at most five minutes apart. Neither channel is a forecast.
    """
    n = pd.DataFrame(native)
    n['timestamp'] = pd.to_datetime(n.time_utc,utc=True).astype('int64')/1e9
    n = n.sort_values('timestamp').drop_duplicates('timestamp')
    t=n.timestamp.to_numpy();v=n.total_level_m.to_numpy();rows=[]
    for row in digitized:
        if row.get('missing',False) or row.get('value_m') is None:
            continue
        stamp=pd.Timestamp(row['time_hkt']).timestamp()
        j=np.searchsorted(t,stamp)
        if j<len(t) and t[j]==stamp:
            observed=v[j];gap=0.
        elif 0<j<len(t) and t[j]-t[j-1]<=300:
            observed=np.interp(stamp,t[j-1:j+1],v[j-1:j+1]);gap=t[j]-t[j-1]
        else:
            continue
        rows.append(dict(time_utc=pd.Timestamp(stamp,unit='s',tz='UTC').isoformat(),
            digitized_mcd=row['value_m'],gauge_mcd=observed,
            error_m=row['value_m']-observed,native_bracket_seconds=gap))
    return pd.DataFrame(rows)


def run_empirical_validation(w, registry):
    rows=[];receipts=[]
    def read(name):
        p=SLICE/name;receipts.append(fingerprint(p));return json.loads(p.read_text())
    def add(metric,value,unit,n,source,vintage,reason):
        rows.append(dict(tier='A',evidence_class='EMPIRICAL_REFERENCE',metric=metric,value=float(value),
            unit=unit,n=n,status='SCORED_EMPIRICAL_REFERENCE',source=source,
            source_vintage=vintage,holdout='No predictive holdout: empirical-reference check only',
            historical_validation=False,independent_historical_validation=False,
            independent_historical_predictive=False,reason=reason))
    observed=read('observed-quarry-bay-tide.json'); chart=read('digitized-forcing.json')
    replay=score_reconstruction(observed['native_observations'],chart['tide']['stations']['quarry_bay']['total'])
    if replay.empty:raise ValueError('No commensurate chart/gauge samples')
    source='HKO chart figure3512 + HKO/IOC Quarry Bay gauge; '+str(SLICE)
    reason='Digitization/reconstruction consistency; same observed event, not independent tide prediction'
    add('Quarry Bay chart-to-gauge MAE',replay.error_m.abs().mean(),'m',len(replay),source,'2018-09-15/17',reason)
    add('Quarry Bay chart-to-gauge RMSE',np.sqrt(np.mean(replay.error_m**2)),'m',len(replay),source,'2018-09-15/17',reason)
    replay['source']=source;replay['source_vintage']='2018-09-15/17';replay['holdout']='none; observed reconstruction';replay['historical_validation']=False
    replay.to_csv(ROOT/'tables/validation_station_replay.csv',index=False)
    morphology=read('csdi-building-crossval.json')
    for aoi,channels in morphology['aois'].items():
        for channel,data in channels.items():
            if not isinstance(data,dict) or 'pairs' not in data:continue
            valid=[p for p in data['pairs'] if p.get('height_pair_valid')]
            if not valid:continue
            delta=np.array([p['source_height_m']-p['official_height_m'] for p in valid])
            why=morphology['epoch_caveat']+'; '+morphology.get('low_height_classification_limit','')
            for label,val in [('MAE',np.mean(abs(delta))),('RMSE',np.sqrt(np.mean(delta**2))),('bias',np.mean(delta))]:
                add(f'CSDI {aoi} {channel} height {label}',val,'m',len(valid),str(SLICE/'csdi-building-crossval.json'),'2026 official comparator; GBA/OSM source vintages differ',why)
    if 'allocated_population' in w['cells']:
        import rasterio
        from pyproj import Transformer
        from scipy.stats import pearsonr,spearmanr
        from .exposure import CITY_DATA
        cells=w['cells']
        for filename in ['LandSCAN_2024.tif','WorldPop_2020_1km.tif']:
            path=CITY_DATA/'population'/filename
            with rasterio.open(path) as raster:
                transform=Transformer.from_crs(4326,raster.crs,always_xy=True)
                x,y=transform.transform(cells.lon.to_numpy(),cells.lat.to_numpy())
                rr,cc=rasterio.transform.rowcol(raster.transform,x,y)
                pixels=pd.DataFrame(dict(row=rr,col=cc,pop=cells.allocated_population.to_numpy()))
                grouped=pixels.groupby(['row','col']).pop.sum().reset_index()
                values=[]
                for row in grouped.itertuples():
                    if 0<=row.row<raster.height and 0<=row.col<raster.width:
                        value=raster.read(1,window=rasterio.windows.Window(row.col,row.row,1,1),masked=True)
                        values.append(float(value[0,0]) if not np.ma.is_masked(value[0,0]) else np.nan)
                    else:values.append(np.nan)
                grouped['reference_population']=values
                valid=grouped.dropna();valid=valid[valid.reference_population>=0]
                if len(valid)<3:raise ValueError('Insufficient common population raster support')
                why='Common native raster pixels containing modeled exposure cell centres; allocation and raster have different vintages/support; spatial agreement, not population truth'
                add(filename+' population Pearson r',pearsonr(valid['pop'],valid.reference_population).statistic,'correlation',len(valid),str(path),filename,why)
                add(filename+' population Spearman rho',spearmanr(valid['pop'],valid.reference_population).statistic,'correlation',len(valid),str(path),filename,why)
                grouped.to_csv(ROOT/('tables/population_check_'+filename.replace('.tif','.csv')),index=False)
            receipts.append(fingerprint(path))
    scored=pd.DataFrame(rows)
    # Fill row-level evidence fields on controlled/NOT_SCORED rows as well.
    base=registry.copy()
    for col,default in [('source','Round 1 controlled fixture / reference inventory'),('source_vintage','as documented in source_url/reference_date'),('holdout','none; controlled fixture or unavailable target'),('historical_validation',False),('independent_historical_predictive',False)]:
        base[col]=base[col].fillna(default) if col in base else default
    combined=pd.concat([base,scored],ignore_index=True)
    combined.to_csv(ROOT/'tables/validation_registry.csv',index=False)
    scored.to_csv(ROOT/'tables/validation_scored.csv',index=False)
    w['empirical_validation_sources']=receipts
    w['validation_counts']=dict(empirical_reference_metrics_scored=len(scored),independent_historical_predictive_metrics_scored=0,controlled_parity_metrics_scored=int((base.status=='SCORED_CONTROLLED_PARITY').sum()))
    return combined
