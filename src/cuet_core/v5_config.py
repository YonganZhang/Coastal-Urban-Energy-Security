"""Auditable V5 parameter scenarios; source class is parameter-specific."""
from pathlib import Path
import sys
import os
ROOT = Path(os.environ.get("CUET_DATA_ROOT", Path(__file__).resolve().parents[2] / "upstream")) / "paper3_hongkong_zeus"
REPO=ROOT.parent
SITE=REPO/'_sandbox/2026-10-28-earth-dashboard/site/data'
sys.path.insert(0,str(REPO/'_sandbox/2026-10-31-sim-service'))
# Optional isolated install; a normal pvlib installation takes precedence.
sys.path.append(str(ROOT/'review/v5-runtime/pylibs'))
CITIES=('hongkong','london')
NAMES={'hongkong':'Hong Kong','london':'Greater London'}
MORPH={'hongkong':'steep_harbour_vertical','london':'flat_tidal_estuarine_polycentric'}
PNNL='https://www.pnnl.gov/main/publications/external/technical_reports/PNNL-33587.pdf'
WMO='https://www.typhooncommittee.org/image/catalog/TCP-23EDITION2024.pdf'
DNV='https://www.dnv.com/energy/standards-guidelines/dnv-rp-0584-design-development-and-operation-of-floating-solar-photovoltaic-systems/'
ROWS=[]

def reg(module,name,value,unit,low=None,high=None,source='User-approved conditional engineering scenario',source_class='engineering_prior_scenario',notes='Not an empirical HK/London estimate'):
 ROWS.append(dict(module=module,parameter_name=name,symbol=name,value=value,unit=unit,uncertainty_distribution='uniform_sensitivity' if low is not None else 'fixed',uncertainty_low=value if low is None else low,uncertainty_high=value if high is None else high,source_or_citation=source,source_class=source_class,notes=notes))
 return value

P={}
def add(module,name,*args,**kwargs):P[name]=reg(module,name,*args,**kwargs)
add(1,'wind_median',58.,'m/s (3s gust)',46.4,69.6,source=PNNL,source_class='verified_literature',notes='Published generic PV structural-design curve; not locally fitted, not FPV validation')
add(1,'wind_beta',.30,'log dispersion',source=PNNL,source_class='verified_literature')
add(1,'fpv_wind_median',58.,'m/s (3s gust)',46.4,69.6,source=DNV,notes='Generic PV value used only as an FPV engineering prior; DNV supplies qualitative design guidance, not these coefficients')
add(1,'fpv_wind_beta',.35,'log dispersion',.28,.42,source=DNV)
add(1,'flood_median',.30,'m above inverter plinth',.18,.42,source='FEMA Hazus depth-dependent electrical equipment damage logic; numeric sensitivity prior',notes='Depth dependence is literature-motivated; lognormal median is NOT claimed as a published PV coefficient')
add(1,'flood_beta',.60,'log dispersion')
add(1,'inverter_plinth',.5,'m')
add(1,'freeboard',.5,'m')
add(1,'hk_chart_datum_offset',.146,'mCD minus mPD',source='Hong Kong Lands Department datum conversion; inherited verified project contract',source_class='verified_reference')
add(1,'gust_1min_to_3s',1.23,'ratio',source=WMO,source_class='verified_literature',notes='Off-sea coastal exposure conversion; NOT urbanwind multiplication. London native gust envelope is not reconverted')
add(1,'roof_wind_shear_exponent',1/7,'exponent',notes='Conventional power-law profile sensitivity; no claim of resolved roof turbulence')
add(1,'pv_pr',.80,'ratio',.72,.88,source='User-specified PV performance-ratio scenario')
add(1,'annual_cloud_factor',.65,'ratio',.5,.8,notes='Clear-sky to annual all-sky sensitivity, NOT observed climatological yield')
add(1,'storm_cloud',.35,'ratio',.15,.55)
add(1,'fpv_surface_coverage',.08,'water-area fraction')
add(1,'roof_coverage',.14,'roof-area fraction')
add(1,'module_density',145.,'MW/km2 covered')
add(1,'roof_gust_bin_ms',.25,'m/s',source_class='numerical_approximation',notes='Maximum rounding error0.125m/s; unbinned footprint-weighted comparison exported')
add(2,'critical_share',.15,'fraction of total demand')
add(2,'pv_budget_share',.20,'fraction of critical peak MW')
add(2,'bess_power_share',.20,'fraction of critical peak MW')
add(2,'bess_rt_eff',.90,'ratio',.84,.96)
add(2,'soc_min',.10,'ratio');add(2,'soc_max',.90,'ratio');add(2,'soc_init',.50,'ratio')
add(2,'diesel_power_share',.15,'fraction of critical peak MW');add(2,'diesel_fuel_hours',24.,'rated-output h')
add(2,'diesel_decay_per_hour',0.,'1/h',notes='No deterioration imposed during72h; zero scenario value is explicit')
add(2,'refuel_gate',.65,'road-access fraction')
add(3,'road_flood_threshold',.30,'m',.20,.40)
add(3,'tree_wind_median',35.,'m/s (3s gust)',28.,42.,notes='Road tree-blowdown prior; NOT the PV structural curve')
add(3,'tree_wind_beta',.35,'log dispersion');add(3,'tree_exposure_share',.15,'road-edge exposure fraction')
add(3,'tau_flood_drain_h',12.,'h',6.,24.,notes='Conditional recession time, not a calibrated hydraulic solver')
add(3,'tau_clear_h',72.,'h',36.,108.);add(3,'tau_repair_scale',1.,'multiplier',.7,1.3)
add(3,'repair_access_floor',.02,'fraction of unimpeded repair rate')
add(3,'weld_radius_m',75.,'m',source='Existing city_nexus_engine junction welding scenario')
add(3,'density_radius_m',3500.,'m');add(3,'routing_euclid_floor_km',.05,'km')
add(3,'restoration_horizon_h',2880,'h');add(3,'restoration_target',.95,'fraction of initially disrupted service restored')
add(4,'diim_amp',1.,'multiplier',.7,1.3);add(4,'diim_k_per_h',1/48,'1/h')
add(4,'io_outer_scale',.28,'coefficient',source='Inherited CNE assumed nine-sector matrix, not measured city IO')
add(4,'io_power_weight',.45,'coefficient');add(4,'io_road_weight',.35,'coefficient');add(4,'io_intercept',.20,'coefficient')
add(4,'io_special_row_floor',.045,'coefficient');add(4,'io_other_floor',.6,'coefficient');add(4,'io_diagonal_scale',.6,'coefficient')
add(4,'io_diagonal_min',.02,'coefficient');add(4,'io_diagonal_max',.14,'coefficient');add(4,'io_column_cap',.72,'coefficient')
add(4,'project_life',20.,'yr',source_class='reference_pricing_scenario');add(4,'discount_rate',.05,'real fraction',.03,.08,source_class='reference_pricing_scenario')
for name,value,unit in [('pv_capex_kw',1550.,'USD/kWdc'),('fpv_capex_kw',1938.,'USD/kWdc'),('bess_power_capex_kw',350.,'USD/kW'),('bess_energy_capex_kwh',320.,'USD/kWh'),('diesel_capex_kw',700.,'USD/kW'),('fixed_opex_fraction',.02,'1/yr'),('diesel_fuel_om_mwh',250.,'USD/MWh'),('feeder_cost_km',200000.,'USD/km'),('switchgear_cost',100000.,'USD/unit'),('clearance_cost_km',10000.,'USD/km'),('voll',12000.,'USD/MWh')]:
 add(4,name,value,unit,value*.7,value*1.3,source='Task-specified reference price scenario; NREL attribution not independently verified',source_class='reference_pricing_scenario')
add(4,'mc_n',500,'draws',source='User-specified LHS protocol',source_class='protocol');add(4,'seed',20261120,'integer',source='User-specified reproducibility seed',source_class='protocol')
add(0,'overhead_hk',.15,'regional circuit-share proxy',.08,.25);add(0,'overhead_london',.30,'regional circuit-share proxy',.15,.50)
add(0,'macro_prior_outage_scale',.1,'multiplier');add(0,'macro_prior_repair_h',12.,'h');add(0,'macro_prior_road_amp',2.,'multiplier');add(0,'macro_regularization',.05,'penalty weight')

# Track 1B mechanism parameters: scenario priors, not utility estimates.
add(0,'tau_fast_h',3.5,'h',2.5,6.,notes='Aggregate fast restoration tier, not seconds-scale FLISR device latency')
add(0,'tail_wind_slope',12.,'logit coefficient');add(0,'outage_wind_slope',6.,'logit coefficient')
add(0,'tail_rain_slope',1.5,'logit coefficient');add(0,'tail_road_slope',2.,'logit coefficient')
add(0,'tail_fit_relative_tolerance',.20,'fraction',notes='Engineering fitting deadband for approximate13500 count; NOT an official confidence interval');add(0,'gamma_road',8.,'multiplier',4.,12.);add(0,'macro_prior_tail_logit',-1.,'logit')
add(4,'hk_tariff_usd_kwh',.14,'USD/kWh',source_class='reference_pricing_scenario')
add(4,'london_tariff_usd_kwh',.18,'USD/kWh',source_class='reference_pricing_scenario')
add(4,'pv_repair_h',168.,'h',24.,720.,notes='Engineering outage-duration prior for annual PV availability, not measured downtime')
P['macro_prior_repair_h']=72.
for row in ROWS:
 if row['parameter_name']=='macro_prior_repair_h':row.update(value=72.,uncertainty_low=72.,uncertainty_high=72.)

# Registry entries can be context/reference-only without implying an applied correction.
for record in ROWS:
 record['used_in']='V5 conditional calculations; see module and source fingerprints'
 record['active_in_current_run']=record['parameter_name'] not in ['freeboard','hk_chart_datum_offset','clearance_cost_km','macro_prior_road_amp','repair_access_floor']
 if not record['active_in_current_run']:record['used_in']='Context reference only: datum unidentified or common clearance cost; not applied as a hidden intervention'
