"""Weld-radius scenarios and matched street-corridor redundancy nulls."""

import numpy as np
import pandas as pd

from .v5_coastal_data import load_profile
from .v5_config import P
from .v5_network import (
    BRIDGE_MODE,
    DISTANCE_MATCH_BAND,
    DISTANCE_MATCH_MIN_CANDIDATES,
    DISTANCE_MATCH_SENSITIVITY_BAND,
    ENDPOINT_POLICIES,
    ENDPOINT_REFERENCE_RADIUS_M,
    LEGACY_WELD_MODE,
    LOCAL_PROXIMITY_MIN_CANDIDATES,
    LOCAL_PROXIMITY_RADIUS_M,
    NULL_MODES,
    NULL_SCOPE,
    OPERATOR_SCOPE,
    WELD_MODES,
    _permutation_paths,
    graph,
    network_state,
    permutation_null,
)
from .v5_solver import grid_trajectory

BASIS = (
    "Population-weighted city grid-only EENS mapped through conditional street-corridor "
    "access redundancy on OpenStreetMap road graphs under the stated weld mode"
)
ENDPOINT_COMPARISON_SCOPE = (
    'Combined endpoint-policy effect of station re-registration, snapping, and recomputed '
    'grid-deficit weights on the same bridge-only graph at the same weld radius.'
)
RADII_M = (25., 50., 75.)
CITIES = ('hongkong', 'london')
LEVELS = (3, 5)


def _cohort_null(draws, observed, weights, eligible):
    """Aggregate each joint draw before constructing its empirical interval."""
    if not eligible.any():
        return (np.nan,) * 5
    values = np.average(draws[eligible], axis=0, weights=weights[eligible])
    actual = float(np.average(observed[eligible], weights=weights[eligible]))
    lower, upper = np.quantile(values, [.025, .975])
    p_upper = (1 + np.count_nonzero(values >= actual)) / (1 + len(values))
    return actual, float(values.mean()), float(lower), float(upper), float(p_upper)


def _distance_diagnostics(rows, weights, observed, indices, routes, draws):
    """Summarize the wider band and continuous distance weighting on that band."""
    idx = np.asarray(indices)
    pools = routes['candidate_count'][idx]
    eligible = pools > 0
    matched = eligible & routes['observed_backup_in_pool'][idx]
    distances = np.concatenate([routes['matched_distances_km'][i] for i in idx])
    actual, mean, low, high, p_upper = _cohort_null(draws[idx], observed[idx], weights, matched)

    # A triangular kernel gives similar-length routes more weight and drops
    # continuously to zero at the ±50% edge. This is a descriptive weighted
    # mean on the same matched cohort, without an extra hypothesis test.
    mismatch = np.abs(routes['selected_distances_km'][idx] / rows.d_k2_km.to_numpy()[idx,None] - 1)
    kernel = np.where(np.isfinite(mismatch),
                      np.maximum(0., 1 - mismatch / DISTANCE_MATCH_SENSITIVITY_BAND), 0.)
    support = matched & (kernel.sum(axis=1) > 0)
    if support.any():
        conditional = np.average(draws[idx][support], axis=1, weights=kernel[support])
        continuous_observed = float(np.average(observed[idx][support], weights=weights[support]))
        continuous_null = float(np.average(conditional, weights=weights[support]))
    else:
        continuous_observed = continuous_null = np.nan
    return dict(
        distance_match_50_band_fraction=DISTANCE_MATCH_SENSITIVITY_BAND,
        distance_match_50_eligible_hub_count=int(eligible.sum()),
        distance_match_50_eligible_hub_fraction=float(eligible.mean()),
        distance_match_50_eligible_night_population_fraction=float(weights[eligible].sum()/weights.sum()),
        distance_match_50_observed_in_pool_hub_count=int(matched.sum()),
        distance_match_50_observed_in_pool_hub_fraction=float(matched.mean()),
        distance_match_50_fallback_hub_count=int(routes['local_fallback'][idx].sum()),
        distance_match_50_candidate_pool_min=int(pools.min()),
        distance_match_50_candidate_pool_max=int(pools.max()),
        distance_match_50_candidate_route_min_km=float(distances.min()) if distances.size else None,
        distance_match_50_candidate_route_max_km=float(distances.max()) if distances.size else None,
        distance_match_50_observed_in_pool_k2_eens_relief_pct=actual,
        distance_match_50_observed_in_pool_null_mean_eens_relief_pct=mean,
        distance_match_50_observed_in_pool_null_ci95_low_pct=low,
        distance_match_50_observed_in_pool_null_ci95_high_pct=high,
        distance_match_50_observed_in_pool_null_upper_tail_p_value=p_upper,
        continuous_distance_conditioned_hub_count=int(support.sum()),
        continuous_distance_conditioned_observed_relief_pct=continuous_observed,
        continuous_distance_conditioned_null_mean_relief_pct=continuous_null,
        continuous_distance_conditioned_observed_minus_null_pp=continuous_observed-continuous_null,
        continuous_distance_conditioned_basis=(
            'Descriptive population-weighted hub means. Within each matched hub, null draws '
            'are weighted by max(0,1-abs(route_length/selected_length-1)/0.5). '
            'No additional p-value or extrapolation.'
        ),
    )


def _null_rows(city, level, rows, deficit, observed):
    weights = rows.night_pop.to_numpy()
    groups = [('district', code, [idx]) for idx, code in enumerate(rows.unit_code)]
    groups += [('operator', key, group.index.to_numpy()) for key, group in rows.groupby('operator')]
    groups.append(('city', city, rows.index.to_numpy()))
    for mode in NULL_MODES:
        routes = _permutation_paths(city,mode,DISTANCE_MATCH_BAND)
        pool_sizes = routes['candidate_count']
        gains = permutation_null(city, level, mode=mode)
        null_pct = 100 * (gains @ deficit) / deficit.sum()
        local_proximity = mode == NULL_MODES[2]
        distance_matched = mode == NULL_MODES[3]
        if distance_matched:
            wider_routes = _permutation_paths(city,mode,DISTANCE_MATCH_SENSITIVITY_BAND)
            wider_gains = permutation_null(city,level,mode=mode,distance_band=DISTANCE_MATCH_SENSITIVITY_BAND)
            wider_null_pct = 100 * (wider_gains @ deficit) / deficit.sum()
        for scale, key, idx in groups:
            idx = np.asarray(idx)
            w = weights[idx]
            eligible = pool_sizes[idx] > 0
            matched = eligible & routes['observed_backup_in_pool'][idx]
            actual, mean, low, high, p_upper = _cohort_null(
                null_pct[idx], observed[idx], w, eligible)
            matched_actual, matched_mean, matched_low, matched_high, matched_p = _cohort_null(
                null_pct[idx], observed[idx], w, matched)
            # The eligible cohort is descriptive when any observed backup cannot be drawn.
            if not np.array_equal(eligible, matched):
                p_upper = np.nan
            district = scale == 'district'
            primary_operator = routes['primary_operator']
            districts = [routes['matched_distances_km'][i] for i in idx]
            distances = np.concatenate(districts)
            local_draws = routes['selected_distances_km'][idx][eligible] if local_proximity else None
            diagnostics = (_distance_diagnostics(rows,w,observed,idx,wider_routes,wider_null_pct)
                           if distance_matched else {})
            yield dict(
                city=city, level=level, scale=scale, unit_code=key, row_type='topology_null',
                weld_mode=BRIDGE_MODE,weld_radius_m=P['weld_radius_m'], null_type=mode,
                null_permutations=gains.shape[1], hub_count=len(idx), total_hub_count=len(idx),
                eligible_hub_count=int(eligible.sum()),
                eligible_hub_fraction=float(eligible.mean()),
                total_night_population=float(w.sum()),
                eligible_night_population=float(w[eligible].sum()),
                eligible_night_population_fraction=float(w[eligible].sum() / w.sum()),
                observed_in_pool_hub_count=int(matched.sum()),
                observed_in_pool_hub_fraction=float(matched.mean()),
                observed_in_pool_night_population=float(w[matched].sum()),
                observed_in_pool_night_population_fraction=float(w[matched].sum() / w.sum()),
                candidate_pool_min=int(pool_sizes[idx].min()),
                candidate_pool_max=int(pool_sizes[idx].max()),
                local_fallback_hub_count=int(routes['local_fallback'][idx].sum()) if local_proximity else 0,
                local_proximity_radius_km=LOCAL_PROXIMITY_RADIUS_M / 1000 if local_proximity else None,
                local_proximity_min_distinct_candidates=LOCAL_PROXIMITY_MIN_CANDIDATES if local_proximity else None,
                local_proximity_candidate_max_km=float(distances.max()) if local_proximity and distances.size else None,
                local_proximity_draw_max_km=float(local_draws.max()) if local_proximity and local_draws.size else None,
                distance_match_fallback_hub_count=int(routes['local_fallback'][idx].sum()) if distance_matched else 0,
                distance_match_band_fraction=DISTANCE_MATCH_BAND if distance_matched else None,
                distance_match_min_distinct_candidates=DISTANCE_MATCH_MIN_CANDIDATES if distance_matched else None,
                distance_match_target_km=float(rows.d_k2_km.iloc[idx[0]]) if district and distance_matched else None,
                matched_candidate_route_min_km=float(distances.min()) if distance_matched and distances.size else None,
                matched_candidate_route_max_km=float(distances.max()) if distance_matched and distances.size else None,
                hub_operator_proxy=rows.operator.iloc[idx[0]] if district else None,
                primary_station_operator_proxy=primary_operator[idx[0]] if district and primary_operator is not None else None,
                identifiable_station_operator_count=routes['operator_inventory_count'],
                inventory_station_count=int(rows.inventory_nodes.iloc[0]),
                observed_k2_eens_relief_pct=actual, null_mean_eens_relief_pct=mean,
                null_ci95_low_pct=low, null_ci95_high_pct=high, null_upper_tail_p_value=p_upper,
                observed_in_pool_k2_eens_relief_pct=matched_actual,
                observed_in_pool_null_mean_eens_relief_pct=matched_mean,
                observed_in_pool_null_ci95_low_pct=matched_low,
                observed_in_pool_null_ci95_high_pct=matched_high,
                observed_in_pool_null_upper_tail_p_value=matched_p,
                grid_only_primary_eens_mwh=float(deficit.sum() * w.sum() / weights.sum()),
                null_control_scope=NULL_SCOPE[mode],
                null_comparison_scope=(
                    'Descriptive means and intervals use only eligible hubs. Upper-tail tests '
                    'condition on eligible hubs where the observed backup is also in the pool.'
                ),
                operator_proxy_scope=OPERATOR_SCOPE if primary_operator is not None else None,
                topology_eens_basis=BASIS,
                endpoint_policy=ENDPOINT_POLICIES[LEGACY_WELD_MODE],
                endpoint_reference_mode=LEGACY_WELD_MODE,
                endpoint_reference_radius_m=ENDPOINT_REFERENCE_RADIUS_M,
                **diagnostics,
            )


def _weld_scenarios(theta, modes, endpoint_reference_mode=LEGACY_WELD_MODE):
    """Calculate each fixed-endpoint radius and graph-mode scenario."""
    from .v5_coastal_coupled_model import hazard_inputs

    for city in CITIES:
        load = load_profile(city)[0][(14 + np.arange(72)) % 24] * P['critical_share']
        for level in LEVELS:
            gust, rain = hazard_inputs(city, level)
            for mode in modes:
                for radius in RADII_M:
                    rows, network = network_state(city, level, {
                        'weld_radius_m': radius, 'weld_mode': mode,
                        'endpoint_reference_mode': endpoint_reference_mode,
                    })
                    grid = grid_trajectory(theta, city, gust, rain, network)
                    deficit = (1 - grid['grid'][:72]) * load
                    base = float(deficit.sum())
                    if base <= 0:
                        raise ValueError('Expected positive primary-route EENS in the topology scenario')
                    observed = 100 * (network['ward_k2_gain_hourly'] @ deficit) / base
                    yield city,level,mode,radius,rows,deficit,observed


def _weld_summary(rows, observed, deficit, citywide_weight):
    weights = rows.night_pop.to_numpy()
    missing = rows.after_welding_disconnected.to_numpy()
    relief = float(np.average(observed, weights=weights))
    base = float(deficit.sum() * weights.sum() / citywide_weight)
    detours = rows.same_od_detour_factor.dropna()
    return dict(
        hub_count=len(rows),
        unreachable_hub_count=int(missing.sum()),
        primary_unreachable=bool(missing.any()),
        before_welding_disconnected=bool(rows.before_welding_disconnected.any()),
        before_welding_disconnected_count=int(rows.before_welding_disconnected.sum()),
        after_welding_disconnected=bool(missing.any()),
        after_welding_disconnected_count=int(missing.sum()),
        after_welding_disconnected_fraction=float(missing.mean()),
        unreachable_night_population_fraction=float(weights[missing].sum() / weights.sum()),
        backup_unreachable_hub_count=int(rows.backup_unreachable.sum()),
        backup_unreachable=bool(rows.backup_unreachable.any()),
        both_routes_reachable_hub_count=int((~missing & ~rows.backup_unreachable.to_numpy()).sum()),
        primary_weld_edge_fraction_mean=float(rows.primary_weld_edge_fraction.mean()),
        primary_weld_edge_fraction_max=float(rows.primary_weld_edge_fraction.max()),
        median_same_od_detour_factor=float(detours.median()) if not detours.empty else np.nan,
        grid_only_primary_eens_mwh=base,
        population_weighted_k2_eens_relief_pct=relief,
        population_weighted_k2_eens_relief_mwh=base * relief / 100.,
    )


def _scenario_reference(city, level, mode, radius, endpoint_reference_mode=LEGACY_WELD_MODE):
    data = graph(city, radius, mode)
    audit_keys = (
        'base_osm_edge_count', 'unique_osm_edge_count', 'welded_graph_edge_count',
        'before_component_count', 'after_component_count', 'synthetic_weld_edge_count',
        'replaced_osm_edge_count', 'intra_component_synthetic_edge_count',
    )
    return dict(
        city=city, level=level, weld_mode=mode, weld_radius_m=radius,
        topology_eens_basis=BASIS, endpoint_policy=ENDPOINT_POLICIES[endpoint_reference_mode],
        endpoint_reference_mode=endpoint_reference_mode,
        endpoint_reference_radius_m=ENDPOINT_REFERENCE_RADIUS_M,
        **{key: data[key] for key in audit_keys},
    )


def weld_and_null_sensitivity(theta):
    """Return bridge-only radius sweeps and four matched city-level tests at 75 m."""
    from .v5_coastal_coupled_model import bh_qvalues

    records = []
    for city,level,mode,radius,rows,deficit,observed in _weld_scenarios(theta, (BRIDGE_MODE,)):
        reference = _scenario_reference(city,level,mode,radius)
        records.append(dict(
            scale='city', unit_code=city, row_type='weld_radius',
            **reference, **_weld_summary(rows, observed, deficit, rows.night_pop.sum()),
        ))
        if radius == P['weld_radius_m']:
            records.extend(_null_rows(city, level, rows, deficit, observed))
    frame = pd.DataFrame(records)
    family = frame.row_type.eq('topology_null') & frame.scale.eq('city')
    p = frame.loc[family, 'observed_in_pool_null_upper_tail_p_value']
    if len(p) != len(CITIES)*len(LEVELS)*len(NULL_MODES) or not np.isfinite(p).all():
        raise ValueError('Expected 16 estimable city-level matched topology-null tests')
    frame.loc[family,'p_raw'] = p
    frame.loc[family,'q_bh'] = bh_qvalues(p.to_numpy())
    frame.loc[family,'q_bh_family_size'] = len(p)
    frame.loc[family,'q_bh_scope'] = (
        '16 prespecified city-level observed-in-pool tests: 4 primary null modes, 2 cities, '
        'L3 and L5, at 75 m. The ±50% band and distance-weighted summaries are sensitivities.'
    )
    return frame


def weld_bridge_vs_shortcut_audit(theta):
    """Audit fixed-endpoint weld modes and the combined endpoint-policy effect."""
    records = []
    detail = ['d_euclid_km','d_k1_km','d_k2_km','same_od_detour_factor',
              'primary_graph_edge_count','primary_connector_count','primary_weld_edge_fraction',
              'hub_snap_node','primary_snap_node','backup_snap_node',
              'primary_station_index','backup_station_index']
    comparison_keys = {}
    metrics = ('unreachable_hub_count','backup_unreachable_hub_count',
               'population_weighted_k2_eens_relief_pct')
    for endpoint_reference_mode, modes in [(LEGACY_WELD_MODE,WELD_MODES),(BRIDGE_MODE,(BRIDGE_MODE,))]:
        for city,level,mode,radius,rows,deficit,observed in _weld_scenarios(theta,modes,endpoint_reference_mode):
            reference = _scenario_reference(city,level,mode,radius,endpoint_reference_mode)
            total_weight = rows.night_pop.sum()
            groups = [('city',city,rows,observed,{})]
            groups += [('district',row.unit_code,rows.iloc[i:i+1],observed[i:i+1],row[detail].to_dict())
                       for i,row in rows.iterrows()]
            for scale,key,cohort,relief,info in groups:
                summary = _weld_summary(cohort,relief,deficit,total_weight)
                identity = (city,level,mode,radius,scale,key)
                if endpoint_reference_mode == LEGACY_WELD_MODE:
                    comparison_keys[identity] = summary
                else:
                    legacy = comparison_keys[identity]
                    summary['endpoint_policy_comparison_scope'] = ENDPOINT_COMPARISON_SCOPE
                    summary.update({f'delta_{metric}_vs_legacy_endpoints':summary[metric]-legacy[metric]
                                    for metric in metrics})
                records.append(dict(
                    scale=scale, unit_code=key, **reference, **summary, **info,
                ))
    return pd.DataFrame(records)
