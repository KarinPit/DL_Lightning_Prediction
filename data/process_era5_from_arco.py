"""
ERA5 + ENTLN Processing Pipeline  —  ARCO-ERA5 edition
Streams ERA5 data directly from Google Cloud Storage (no local NC files needed).
Loads the entire case time range in ONE batch fetch, then iterates in memory.

Output:
  local_processed_data/ERA5/{case_name}/1_hours/{timestamp}.nc

Variable coverage:
  ARCO single-level  (6):         cape, kx, totot, tciw, tclw, sp
  ARCO pressure-level (3 × 37):   t, w, q (q used only to derive r)
  Derived  (1 × 37):              r  (relative humidity, from q + t)

  Total channels (with lookback=3): 9 vars × 3 hours = 27 input channels

Karin Pitlik
"""

import xarray as xr
import numpy as np
import scipy.io
import netCDF4 as nc4
import os
import pandas as pd
from datetime import datetime
import gcsfs

# ============================================================
#  CONFIGURATION
# ============================================================

CASES = [
    ('Case1_Nov_2022_23_25', '2022-11-23', '2022-11-25'),
    ('Case2_Jan_2023_11_16', '2023-01-11', '2023-01-16'),
    ('Case3_Mar_2023_13_15', '2023-03-13', '2023-03-15'),
    ('Case4_Apr_2023_09_13', '2023-04-09', '2023-04-13'),
    ('Case5_Jan_2024_26_31', '2024-01-26', '2024-01-31'),
]

MIN_LAT = 27.296
MAX_LAT = 36.598
MIN_LON = 27.954
MAX_LON = 39.292

BASE_PATH   = '/home/ec2-user'
ENTLN_PATH  = os.path.join(BASE_PATH, 'local_processed_data/ENTLN')
OUTPUT_PATH = os.path.join(BASE_PATH, 'local_processed_data/ERA5')

ARCO_ZARR_PATH = 'gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3'

PRESSURE_LEVELS = [
    1, 2, 3, 5, 7, 10, 20, 30, 50, 70,
    100, 125, 150, 175, 200, 225, 250, 300,
    350, 400, 450, 500, 550, 600, 650, 700,
    750, 775, 800, 825, 850, 875, 900, 925,
    950, 975, 1000
]

# ARCO long name → short name  (only vars we need)
# q (specific_humidity) is fetched solely to derive r; it is NOT saved to NC
ARCO_PRESSURE_VARS = {
    'temperature':       't',
    'vertical_velocity': 'w',
    'specific_humidity': 'q',   # used only to derive r — not written to output
    'specific_cloud_ice_water_content':    'ciwc',
}

ARCO_SINGLE_VARS = {
    'convective_available_potential_energy': 'cape',
    'k_index':                               'kx',
    'total_totals_index':                    'totot',
    'total_column_cloud_ice_water':          'tciw',
    'total_column_cloud_liquid_water':       'tclw',
    'surface_pressure':                      'sp',
}


# ============================================================
#  OPEN ARCO-ERA5 STORE (once at startup)
# ============================================================

def open_arco_store():
    """Open the ARCO-ERA5 Zarr store with anonymous GCS access."""
    print("Opening ARCO-ERA5 Zarr store (anonymous)...")
    fs = gcsfs.GCSFileSystem(token='anon')
    store = gcsfs.GCSMap(ARCO_ZARR_PATH, gcs=fs)
    ds = xr.open_zarr(store, consolidated=True)
    print(f"  ARCO store opened. Available variables: {len(list(ds.data_vars))}")
    print(f"  Time range: {pd.Timestamp(ds.time.values[0])} → {pd.Timestamp(ds.time.values[-1])}")
    return ds

def load_cds_pressure_batch(case_name, start_dt, end_dt):
    """
    Load cswc and z from local CDS-downloaded NC files for a case.
    Returns dict: { 'cswc': (DataArray, plevel_dim), 'z': (DataArray, plevel_dim) }
    """
    pressure_folder = os.path.join(
        OUTPUT_PATH, case_name, 'ERA5_pressure'
    )
    result = {}
    var_map = {
        'specific_snow_water_content': 'cswc',
        'geopotential':                'z',
    }

    for file_stem, short_name in var_map.items():
        nc_path = os.path.join(pressure_folder, f'{file_stem}.nc')
        if not os.path.exists(nc_path):
            print(f"  WARNING: {short_name} not found at {nc_path}")
            continue

        ds = xr.open_dataset(nc_path)
        if 'valid_time' in ds.coords:
            ds = ds.rename({'valid_time': 'time'})

        # find pressure dim
        plevel_dim = next(
            (d for d in ['pressure_level', 'level', 'plev'] if d in ds.dims),
            None
        )
        if plevel_dim is None:
            print(f"  WARNING: No pressure dim in {nc_path}")
            ds.close()
            continue

        var_name = list(ds.data_vars)[0]
        t_slice  = slice(start_dt, end_dt - pd.Timedelta(hours=1))
        da = (
            ds[var_name]
            .sel(
                time=t_slice,
                latitude=slice(MAX_LAT, MIN_LAT),
                longitude=slice(MIN_LON, MAX_LON),
            )
            .load()
        )
        result[short_name] = (da, plevel_dim)
        ds.close()
        print(f"  Loaded CDS {short_name}: shape {da.shape}")

    return result


# ============================================================
#  DERIVE RELATIVE HUMIDITY FROM q AND t
# ============================================================

def derive_relative_humidity(t_da, q_da, plevel_hpa):
    """
    Compute relative humidity (%) from temperature (K), specific humidity (kg/kg),
    and pressure level (hPa) using Bolton's formula.

    Parameters
    ----------
    t_da       : xarray.DataArray  temperature in Kelvin
    q_da       : xarray.DataArray  specific humidity in kg/kg
    plevel_hpa : float             pressure level in hPa

    Returns
    -------
    xarray.DataArray  relative humidity in %
    """
    T_c   = t_da - 273.15                                        # K → °C
    e_sat = 6.112 * np.exp(17.67 * T_c / (T_c + 243.5))         # hPa, Bolton 1980
    p     = float(plevel_hpa)
    e     = q_da * p / (0.622 + 0.378 * q_da)                   # hPa
    rh    = 100.0 * e / e_sat
    rh    = rh.clip(0.0, 100.0)
    return rh


def calculate_proxy_lpi(t_slice, w_slice, cds_batch, t_timestamp, 
                         plevel_dim, cape_2d, PRESSURE_LEVELS):
    """
    Compute proxy LPI from 3D pressure-level fields at a single timestep.
    Requires: t (temperature), w (vertical velocity), 
              cswc (snow water), z (geopotential), cape (surface)
    Returns: 2D xarray.DataArray [lat, lon]
    """
    g  = 9.80665
    Rd = 287.05

    # Get cswc and z for this timestep
    if 'cswc' not in cds_batch or 'z' not in cds_batch:
        return None

    cswc_da, cswc_plevel_dim = cds_batch['cswc']
    z_da,    z_plevel_dim    = cds_batch['z']

    try:
        cswc_t = cswc_da.sel(time=t_timestamp)
        z_t    = z_da.sel(time=t_timestamp)
    except KeyError:
        return None

    # Build 3D arrays aligned on pressure levels
    levels = [l for l in PRESSURE_LEVELS]

    # Stack into 3D [level, lat, lon]
    t_3d    = t_slice['temperature'].drop_vars(plevel_dim, errors='ignore')
    w_3d    = w_slice['vertical_velocity'].drop_vars(plevel_dim, errors='ignore')
    cswc_3d = cswc_t.drop_vars(cswc_plevel_dim, errors='ignore')
    z_3d    = z_t.drop_vars(z_plevel_dim, errors='ignore')

    # Convert geopotential → geopotential height (m)
    Z_height = z_3d / g

    # Convert omega (Pa/s) → w (m/s)
    P_pa = xr.DataArray(
        [l * 100.0 for l in levels],
        dims=[plevel_dim]
    )
    rho  = P_pa / (Rd * t_3d)
    W    = -w_3d / (rho * g)

    # Charging zone mask: 0°C to -20°C
    in_zone = (t_3d <= 273.15) & (t_3d >= 253.15)

    # Charging layer depth ΔZ
    Z_masked = Z_height.where(in_zone)
    Z_top    = Z_masked.max(dim=plevel_dim)
    Z_bot    = Z_masked.min(dim=plevel_dim)
    delta_Z  = (Z_top - Z_bot).where((Z_top - Z_bot) > 0)

    # Get ciwc from ARCO (already in pl_slice)
    # Use tciw as proxy if ciwc not available at levels
    qi = t_slice['specific_cloud_ice_water_content'] if 'specific_cloud_ice_water_content' in t_slice else None
    print(f"  DEBUG: qi is None = {qi is None}, t_slice vars = {list(t_slice.data_vars)}")
    if qi is None:
        return None
    qi = qi.where(qi > 0, 0.0)
    qs = cswc_3d.where(cswc_3d > 0, 0.0)

    # Microphysical term
    numerator   = qi * qs
    denominator = (np.sqrt(qi) + np.sqrt(qs)) ** 2
    micro_term  = xr.where(denominator > 0, numerator / denominator, 0.0)

    # Updraft only
    W_up      = W.where(W > 0, 0.0)
    integrand = (W_up * micro_term).where(in_zone, 0.0)

    # Integrate over pressure levels
    integral = integrand.integrate(coord=plevel_dim)
    proxy_lpi = (integral / delta_Z).fillna(0.0)

    # CAPE mask
    proxy_lpi = proxy_lpi.where(cape_2d >= 100.0, 0.0)

    return proxy_lpi

# ============================================================
#  BATCH-LOAD ERA5 FOR AN ENTIRE CASE  (one GCS fetch)
# ============================================================

def load_case_from_arco(arco_ds, start_dt, end_dt):
    """
    Load all required ERA5 variables for the case time window in a single batch.
    Crops to the domain and pulls into RAM once.

    Returns
    -------
    sl_batch  : xarray.Dataset  single-level vars,   dims (time, latitude, longitude)
    pl_batch  : xarray.Dataset  pressure-level vars,  dims (time, level, latitude, longitude)
    plevel_dim: str             name of the pressure dimension in pl_batch
    """
    avail_single   = [k for k in ARCO_SINGLE_VARS   if k in arco_ds.data_vars]
    avail_pressure = [k for k in ARCO_PRESSURE_VARS if k in arco_ds.data_vars]

    t_slice = slice(start_dt, end_dt - pd.Timedelta(hours=1))

    print(f"  Fetching single-level vars from ARCO: {len(avail_single)} vars ...")
    sl_batch = (
        arco_ds[avail_single]
        .sel(
            time=t_slice,
            latitude=slice(MAX_LAT, MIN_LAT),
            longitude=slice(MIN_LON, MAX_LON),
        )
        .load()
    )
    print(f"  Single-level fetch done. Shape example: {sl_batch[avail_single[0]].shape}")

    # Determine pressure dimension name
    plevel_dim = None
    for dim in ['level', 'pressure_level', 'plev']:
        if dim in arco_ds.dims:
            plevel_dim = dim
            break

    pl_batch = None
    if avail_pressure and plevel_dim is not None:
        print(f"  Fetching pressure-level vars from ARCO: {len(avail_pressure)} vars × {len(PRESSURE_LEVELS)} levels ...")
        pl_batch = (
            arco_ds[avail_pressure]
            .sel(
                time=t_slice,
                **{plevel_dim: PRESSURE_LEVELS},
                latitude=slice(MAX_LAT, MIN_LAT),
                longitude=slice(MIN_LON, MAX_LON),
            )
            .load()
        )
        print(f"  Pressure-level fetch done. Shape example: {pl_batch[avail_pressure[0]].shape}")
    else:
        print("  WARNING: No pressure-level dimension found — skipping pressure vars")

    return sl_batch, pl_batch, plevel_dim


# ============================================================
#  EXTRACT ONE TIMESTEP FROM THE BATCH (pure in-memory)
# ============================================================

def extract_timestep(sl_batch, pl_batch, plevel_dim, cds_batch, timestamp):
    """
    Slice a single hour from the pre-loaded batch datasets.
    Saves: t_*, w_*, r_* (derived from q+t) for all pressure levels.
    Saves: cape, kx, totot, tciw, tclw, sp at surface.
    Note: q is used only to derive r and is NOT written to the output NC file.

    Returns an xarray.Dataset with dims (latitude, longitude) only.
    """
    t = pd.Timestamp(timestamp)
    all_vars = {}

    # ── Single-level ────────────────────────────────────────────────────────
    sl_slice = sl_batch.sel(time=t)
    for long_name, short_name in ARCO_SINGLE_VARS.items():
        if long_name in sl_slice:
            all_vars[short_name] = sl_slice[long_name].squeeze(drop=True)

    # ── Pressure-level: t, w, and derived r ─────────────────────────────────
    if pl_batch is not None and plevel_dim is not None:
        pl_slice = pl_batch.sel(time=t)

        # Save t and w directly; skip q (only needed for r derivation)
        for long_name, short_name in ARCO_PRESSURE_VARS.items():
            if long_name not in pl_slice or short_name == 'q':
                continue
            var_all_levels = pl_slice[long_name]
            for plevel in PRESSURE_LEVELS:
                new_name = f"{short_name}_{int(plevel)}"
                try:
                    arr = var_all_levels.sel({plevel_dim: plevel})
                    all_vars[new_name] = arr.drop_vars(plevel_dim, errors='ignore').squeeze(drop=True)
                except KeyError:
                    pass

        # Derive r (relative humidity) from q + t
        if 'temperature' in pl_slice and 'specific_humidity' in pl_slice:
            t_all = pl_slice['temperature']
            q_all = pl_slice['specific_humidity']
            for plevel in PRESSURE_LEVELS:
                rh_name = f"r_{int(plevel)}"
                try:
                    t_lev = t_all.sel({plevel_dim: plevel}).drop_vars(plevel_dim, errors='ignore').squeeze(drop=True)
                    q_lev = q_all.sel({plevel_dim: plevel}).drop_vars(plevel_dim, errors='ignore').squeeze(drop=True)
                    all_vars[rh_name] = derive_relative_humidity(t_lev, q_lev, plevel)
                except KeyError:
                    pass
        # ── CDS pressure-level vars: cswc, z ────────────────────────────────
        for short_name, (da, cds_plevel_dim) in cds_batch.items():
            try:
                da_t = da.sel(time=t)
            except KeyError:
                continue
            for plevel in PRESSURE_LEVELS:
                new_name = f"{short_name}_{int(plevel)}"
                try:
                    arr = da_t.sel({cds_plevel_dim: plevel})
                    all_vars[new_name] = arr.drop_vars(
                        cds_plevel_dim, errors='ignore'
                    ).squeeze(drop=True)
                except KeyError:
                    pass
                
        cape_2d = all_vars.get('cape')
        if cape_2d is not None and pl_batch is not None:
            lpi = calculate_proxy_lpi(
                t_slice      = pl_slice,
                w_slice      = pl_slice,
                cds_batch    = cds_batch,
                t_timestamp  = t,
                plevel_dim   = plevel_dim,
                cape_2d      = cape_2d,
                PRESSURE_LEVELS = PRESSURE_LEVELS,
            )
            if lpi is not None:
                all_vars['lpi'] = lpi

    if not all_vars:
        return None
    return xr.Dataset(all_vars)


# ============================================================
#  LOAD ENTLN DATA
# ============================================================

def load_entln_mat(mat_path):
    """Load ENTLN _struct.mat → DataFrame with lat, lon, UTC columns."""
    S = scipy.io.loadmat(mat_path, squeeze_me=True, struct_as_record=False)
    key = [k for k in S.keys() if not k.startswith('_')][0]
    entln = S[key]

    lats     = np.array(entln.lat).flatten().astype(float)
    lons     = np.array(entln.lon).flatten().astype(float)
    utc_raw  = np.array(entln.UTC).flatten()
    utc_strs = [str(u).strip() for u in utc_raw]
    utc      = pd.to_datetime(utc_strs, format='%d-%b-%Y %H:%M:%S', errors='coerce')

    df = pd.DataFrame({'lat': lats, 'lon': lons, 'UTC': utc})
    return df.dropna(subset=['UTC'])


# ============================================================
#  BIN ENTLN TO ERA5 GRID
# ============================================================

def bin_entln_to_grid(df_entln, lats_1d, lons_1d):
    """Bin lightning pulses onto the ERA5 lat/lon grid."""
    if df_entln.empty:
        return np.zeros((len(lats_1d), len(lons_1d)), dtype=np.float32)

    dlat = abs(float(lats_1d[1]) - float(lats_1d[0])) / 2.0
    dlon = abs(float(lons_1d[1]) - float(lons_1d[0])) / 2.0

    lats_sorted = np.sort(lats_1d)
    lat_edges = np.concatenate([
        [lats_sorted[0] - dlat],
        lats_sorted[:-1] + np.diff(lats_sorted) / 2,
        [lats_sorted[-1] + dlat]
    ])
    lon_edges = np.concatenate([
        [lons_1d[0] - dlon],
        lons_1d[:-1] + np.diff(lons_1d) / 2,
        [lons_1d[-1] + dlon]
    ])

    N, _, _ = np.histogram2d(
        df_entln.lat.values, df_entln.lon.values,
        bins=[lat_edges, lon_edges]
    )
    if lats_1d[0] > lats_1d[-1]:
        N = N[::-1, :]
    return N.astype(np.float32)


# ============================================================
#  SAVE HOURLY NC
# ============================================================

def save_hourly_nc(outfile, era5_slice, lightning_grid, lats, lons, t_start):
    """Save one hourly NC file: all ERA5 variables + ENTLN pulse count."""
    if os.path.exists(outfile):
        os.remove(outfile)

    nlat, nlon = len(lats), len(lons)

    with nc4.Dataset(outfile, 'w') as ds:
        ds.createDimension('lat', nlat)
        ds.createDimension('lon', nlon)

        lat_v = ds.createVariable('lat', 'f4', ('lat',))
        lon_v = ds.createVariable('lon', 'f4', ('lon',))
        lat_v[:] = lats;  lat_v.units = 'degrees_north'
        lon_v[:] = lons;  lon_v.units = 'degrees_east'

        for vname in era5_slice.data_vars:
            data = era5_slice[vname].values
            if data.ndim != 2:
                continue
            v = ds.createVariable(vname, 'f4', ('lat', 'lon'), fill_value=np.nan)
            v[:] = data.astype(np.float32)
            v.units     = era5_slice[vname].attrs.get('units', '')
            v.long_name = era5_slice[vname].attrs.get('long_name', vname)

        ln_v = ds.createVariable('entln_count', 'f4', ('lat', 'lon'), fill_value=np.nan)
        ln_v[:] = lightning_grid
        ln_v.long_name = 'ENTLN lightning pulse count'
        ln_v.units     = 'count'

        ds.description   = 'ERA5 (ARCO) + ENTLN lightning counts'
        ds.created_by    = 'Karin Pitlik'
        ds.creation_date = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
        ds.timestamp_utc = str(t_start)


# ============================================================
#  PROCESS ONE CASE
# ============================================================

def process_case(case_name, start_str, end_str, arco_ds):
    print(f"\n{'='*60}")
    print(f"PROCESSING: {case_name}")
    print(f"{'='*60}")

    out_folder = os.path.join(OUTPUT_PATH, case_name, '1_hours')
    os.makedirs(out_folder, exist_ok=True)

    start_dt   = pd.Timestamp(start_str)
    end_dt     = pd.Timestamp(end_str) + pd.Timedelta(days=1)
    case_times = pd.date_range(start=start_dt, end=end_dt, freq='1h', inclusive='left')

    # Skip timesteps whose output file already exists
    missing_times = []
    for t in case_times:
        tstr     = t.strftime('%Y-%m-%d_%H_%M_%S')
        tend_str = (t + pd.Timedelta(hours=1)).strftime('%Y-%m-%d_%H_%M_%S')
        outfile  = os.path.join(out_folder, f'{tstr}_{tend_str}.nc')
        if not os.path.exists(outfile):
            missing_times.append(t)

    print(f"  Timesteps total: {len(case_times)} | to process: {len(missing_times)} | already done: {len(case_times) - len(missing_times)}")
    if not missing_times:
        print("  All files exist — skipping case.")
        return

    # ── Load ENTLN ──────────────────────────────────────────────────────────
    entln_file = os.path.join(ENTLN_PATH, f'ENTLN_pulse_{case_name}_struct.mat')
    if not os.path.exists(entln_file):
        print(f"  WARNING: ENTLN file not found — lightning will be zeros")
        df_entln_full = pd.DataFrame(columns=['lat', 'lon', 'UTC'])
    else:
        df_entln_full = load_entln_mat(entln_file)
        print(f"  ENTLN loaded: {len(df_entln_full):,} pulses")

    # ── ONE batch fetch from ARCO for the whole case ─────────────────────
    sl_batch, pl_batch, plevel_dim = load_case_from_arco(arco_ds, start_dt, end_dt)

    # ── Load CDS vars (cswc, z) for LPI ──────────────────────────────────
    cds_batch = load_cds_pressure_batch(case_name, start_dt, end_dt)

    lats = sl_batch.latitude.values
    lons = sl_batch.longitude.values
    print(f"  Domain grid: {len(lats)} lats × {len(lons)} lons")

    # ── Iterate over hours in memory ──────────────────────────────────────
    n_ok = n_skip = 0
    for t_start in missing_times:
        t_end    = t_start + pd.Timedelta(hours=1)
        tstr     = t_start.strftime('%Y-%m-%d_%H_%M_%S')
        tend_str = t_end.strftime('%Y-%m-%d_%H_%M_%S')
        outfile  = os.path.join(out_folder, f'{tstr}_{tend_str}.nc')

        try:
            era5_slice = extract_timestep(sl_batch, pl_batch, plevel_dim, cds_batch, t_start)
        except Exception as e:
            print(f"  ERROR {tstr}: {e}")
            n_skip += 1
            continue

        if era5_slice is None:
            print(f"  SKIP {tstr}: no ERA5 vars")
            n_skip += 1
            continue

        mask_t         = (df_entln_full['UTC'] >= t_start) & (df_entln_full['UTC'] < t_end)
        lightning_grid = bin_entln_to_grid(df_entln_full[mask_t], lats, lons)

        save_hourly_nc(outfile, era5_slice, lightning_grid, lats, lons, t_start)
        n_ok += 1
        print(f"  Saved: {tstr} | lightning: {mask_t.sum():4d} pulses | ERA5 vars: {len(era5_slice.data_vars)}")

    print(f"  Done: {case_name} — {n_ok} saved, {n_skip} errors")


# ============================================================
#  MAIN
# ============================================================

if __name__ == '__main__':
    arco_ds = open_arco_store()

    for case_name, start_str, end_str in CASES:
        process_case(case_name, start_str, end_str, arco_ds)

    print("\n\nAll cases processed!")