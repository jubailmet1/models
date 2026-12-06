import os
import tempfile
import warnings
from datetime import datetime, timedelta, timezone
import numpy as np
import requests
import cfgrib
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import metpy.calc as mpcalc
from metpy.units import units

warnings.filterwarnings("ignore", category=FutureWarning)

try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
except Exception:
    HAS_CARTOPY = False

# نطاق المملكة والخليج
LAT_MIN, LAT_MAX = 15.0, 33.0
LON_MIN, LON_MAX = 34.0, 60.0
OUT_DIR = "docs/maps"

THRESHOLDS = {
    "cape_active_jkg": 1000.0,
    "cape_low_inhibit_jkg": 250.0,
    "cin_max_jkg": 50.0,
    "cin_strong_inhibit_jkg": 150.0,
    "shear_0_6km_ms": 20.0,
    "shear_weak_inhibit_ms": 10.0,
    "srh_0_3km_m2s2": 150.0,
    "pw_heavy_mm": 30.0,
    "pw_dry_inhibit_mm": 15.0,
    "fog_spread_max_c": 2.5,
    "fog_rh_min_pct": 85.0,
    "fog_wind_max_ms": 4.0,
    "fog_wind_inhibit_ms": 6.0,
    "fog_spread_inhibit_c": 5.0,
    "fog_cape_inhibit_jkg": 250.0,
    "lapse_vertical_ckm": 7.0,
    "lapse_stable_inhibit_ckm": 5.5,
    "gust_high_ms": 14.0,
    "gust_calm_inhibit_ms": 7.0,
}


def download_latest_gfs_grib2(dest_path):
    """تنزيل أحدث ملف GFS 0.25° GRIB2 مقصوص على المملكة والخليج من NOAA NOMADS."""
    now_utc = datetime.now(timezone.utc)
    cycles = [18, 12, 6, 0]

    candidate_runs = []
    for day_offset in [0, 1]:
        dt = now_utc - timedelta(days=day_offset)
        date_str = dt.strftime("%Y%m%d")
        for cyc in cycles:
            run_dt = datetime(dt.year, dt.month, dt.day, cyc, tzinfo=timezone.utc)
            if run_dt <= now_utc - timedelta(hours=3):
                fhr = int(round((now_utc - run_dt).total_seconds() / 3600.0))
                fhr = max(0, min(fhr, 12))
                candidate_runs.append((date_str, f"{cyc:02d}", f"{fhr:03d}"))

    base_url = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"

    for date_str, cyc_str, fhr_str in candidate_runs:
        params = {
            "file": f"gfs.t{cyc_str}z.pgrb2.0p25.f{fhr_str}",
            "dir": f"/gfs.{date_str}/{cyc_str}/atmos",
            "subregion": "",
            "leftlon": str(LON_MIN),
            "rightlon": str(LON_MAX),
            "toplat": str(LAT_MAX),
            "bottomlat": str(LAT_MIN),
            "var_CAPE": "on",
            "var_CIN": "on",
            "var_PWAT": "on",
            "var_HLCY": "on",
            "var_HPBL": "on",
            "var_TMP": "on",
            "var_DPT": "on",
            "var_RH": "on",
            "var_UGRD": "on",
            "var_VGRD": "on",
            "var_GUST": "on",
            "var_HGT": "on",
            "lev_surface": "on",
            "lev_2_m_above_ground": "on",
            "lev_10_m_above_ground": "on",
            "lev_3000-0_m_above_ground": "on",
            "lev_6000-0_m_above_ground": "on",
            "lev_850_mb": "on",
            "lev_500_mb": "on",
            "lev_entire_atmosphere_(considered_as_a_single_layer)": "on",
        }
        try:
            resp = requests.get(base_url, params=params, timeout=60)
            if resp.ok and len(resp.content) > 5000:
                with open(dest_path, "wb") as f:
                    f.write(resp.content)
                return f"{date_str} {cyc_str}Z +f{fhr_str}"
        except Exception:
            continue

    raise RuntimeError("تعذر تنزيل ملف GFS GRIB2 من NOAA NOMADS حالياً.")


def _pick_2d(fields, candidates, fallback_shape):
    for k in candidates:
        if k in fields and np.asarray(fields[k]).ndim == 2:
            return np.asarray(fields[k], dtype=float)
    return np.zeros(fallback_shape, dtype=float)


def parse_grib_fields(grib_path):
    """قراءة حقول GRIB2 عبر cfgrib واستخراج المتغيرات الفيزيائية بأمان."""
    datasets = cfgrib.open_datasets(grib_path)

    fields = {}
    lats = None
    lons = None

    for ds in datasets:
        if lats is None and "latitude" in ds.coords:
            lats = np.asarray(ds["latitude"].values, dtype=float)
            lons = np.asarray(ds["longitude"].values, dtype=float)

        for var_name in ds.data_vars:
            da = ds[var_name]
            arr = np.squeeze(da.values)
            if arr.ndim != 2:
                if "isobaricInhPa" in da.dims:
                    for p_val in da["isobaricInhPa"].values:
                        sub = np.squeeze(da.sel(isobaricInhPa=p_val).values)
                        if sub.ndim == 2:
                            fields[f"{var_name}_{int(p_val)}"] = sub
                continue

            if var_name == "hlcy" and "heightAboveGroundLayer" in da.coords:
                top_m = float(np.squeeze(da["heightAboveGroundLayer"].values))
                if np.isclose(top_m, 3000.0):
                    fields["srh_0_3km"] = arr
            elif var_name in ("u", "v") and "heightAboveGroundLayer" in da.coords:
                top_m = float(np.squeeze(da["heightAboveGroundLayer"].values))
                if np.isclose(top_m, 6000.0):
                    fields[f"{var_name}_0_6km"] = arr
            elif var_name in ("u10", "10u") or (
                var_name == "u"
                and "heightAboveGround" in da.coords
                and np.isclose(float(np.squeeze(da["heightAboveGround"].values)), 10.0)
            ):
                fields["u10"] = arr
            elif var_name in ("v10", "10v") or (
                var_name == "v"
                and "heightAboveGround" in da.coords
                and np.isclose(float(np.squeeze(da["heightAboveGround"].values)), 10.0)
            ):
                fields["v10"] = arr
            elif var_name in ("t2m", "2t") or (
                var_name == "t"
                and "heightAboveGround" in da.coords
                and np.isclose(float(np.squeeze(da["heightAboveGround"].values)), 2.0)
            ):
                fields["t2m_k"] = arr
            elif var_name in ("d2m", "2d", "dpt") or (
                var_name in ("dpt", "d")
                and "heightAboveGround" in da.coords
                and np.isclose(float(np.squeeze(da["heightAboveGround"].values)), 2.0)
            ):
                fields["d2m_k"] = arr
            elif var_name in ("r2", "2r") or (
                var_name == "r"
                and "heightAboveGround" in da.coords
                and np.isclose(float(np.squeeze(da["heightAboveGround"].values)), 2.0)
            ):
                fields["rh2m"] = arr
            else:
                if var_name not in fields:
                    fields[var_name] = arr

    if lats is None or lons is None:
        raise RuntimeError("تعذر قراءة إحداثيات العرض والطول من ملف GRIB2.")

    if lats[0] > lats[-1]:
        lats = lats[::-1]
        for k in list(fields.keys()):
            if np.asarray(fields[k]).ndim == 2:
                fields[k] = np.asarray(fields[k])[::-1, :]

    shape_2d = (len(lats), len(lons))

    t2m_k = _pick_2d(fields, ["t2m_k", "t2m", "t"], shape_2d)
    d2m_k = _pick_2d(fields, ["d2m_k", "d2m", "dpt"], shape_2d)

    if np.all(t2m_k == 0):
        t2m_k = np.full(shape_2d, 298.15)
    if np.all(d2m_k == 0):
        d2m_k = t2m_k - 10.0

    t2m_c = t2m_k - 273.15
    d2m_c = d2m_k - 273.15
    spread_2m = t2m_c - d2m_c

    if "rh2m" in fields:
        rh2m = np.clip(np.asarray(fields["rh2m"], dtype=float), 0.0, 100.0)
    else:
        es = 6.112 * np.exp((17.67 * t2m_c) / (t2m_c + 243.5))
        e = 6.112 * np.exp((17.67 * d2m_c) / (d2m_c + 243.5))
        rh2m = np.clip(100.0 * (e / np.maximum(es, 1e-6)), 0.0, 100.0)

    u10 = _pick_2d(fields, ["u10", "10u", "u"], shape_2d)
    v10 = _pick_2d(fields, ["v10", "10v", "v"], shape_2d)
    w10 = np.hypot(u10, v10)
    gust10 = _pick_2d(fields, ["gust", "i10fg", "10fg"], shape_2d)
    if np.all(gust10 == 0):
        gust10 = w10.copy()

    cape = np.maximum(_pick_2d(fields, ["cape"], shape_2d), 0.0)
    cin_abs = np.abs(_pick_2d(fields, ["cin"], shape_2d))

    if "u_0_6km" in fields and "v_0_6km" in fields:
        shear_0_6km = np.hypot(
            np.asarray(fields["u_0_6km"], dtype=float),
            np.asarray(fields["v_0_6km"], dtype=float),
        )
    elif "u_500" in fields and "v_500" in fields:
        shear_0_6km = np.hypot(
            np.asarray(fields["u_500"], dtype=float) - u10,
            np.asarray(fields["v_500"], dtype=float) - v10,
        )
    else:
        shear_0_6km = np.zeros(shape_2d, dtype=float)

    srh_0_3km = _pick_2d(fields, ["srh_0_3km", "hlcy"], shape_2d)
    pwat_mm = _pick_2d(fields, ["pwat"], shape_2d)

    try:
        dx, dy = mpcalc.lat_lon_grid_deltas(lons * units.deg, lats * units.deg)
        conv_10m = (-mpcalc.divergence(u10 * units("m/s"), v10 * units("m/s"), dx=dx, dy=dy)).magnitude * 1e5
    except Exception:
        conv_10m = np.zeros(shape_2d, dtype=float)

    t850 = _pick_2d(fields, ["t_850"], shape_2d) - 273.15
    t500 = _pick_2d(fields, ["t_500"], shape_2d) - 273.15
    gh850 = _pick_2d(fields, ["gh_850"], shape_2d)
    gh500 = _pick_2d(fields, ["gh_500"], shape_2d)

    if np.all(t850 == -273.15) or np.all(t500 == -273.15):
        lapse_850_500 = np.full(shape_2d, 5.5)
    else:
        dz_km = np.maximum((gh500 - gh850) / 1000.0, 3.0)
        lapse_850_500 = (t850 - t500) / dz_km

    return {
        "lons": lons,
        "lats": lats,
        "u10": u10,
        "v10": v10,
        "cape": cape,
        "cin_abs": cin_abs,
        "shear_0_6km": shear_0_6km,
        "srh_0_3km": srh_0_3km,
        "pwat_mm": pwat_mm,
        "conv_10m": conv_10m,
        "spread_2m": spread_2m,
        "rh2m": rh2m,
        "w10": w10,
        "gust10": gust10,
        "lapse_850_500": lapse_850_500,
    }


def draw_geo_features(ax):
    """إضافة السواحل والحدود والمدن المرجعية بوضوح."""
    if HAS_CARTOPY:
        ax.add_feature(cfeature.LAND.with_scale("50m"), facecolor="#f8fafc", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.OCEAN.with_scale("50m"), facecolor="#eff6ff", edgecolor="none", zorder=0)
        ax.add_feature(cfeature.COASTLINE.with_scale("50m"), edgecolor="#0f172a", linewidth=1.4, zorder=4)
        ax.add_feature(cfeature.BORDERS.with_scale("50m"), edgecolor="#334155", linestyle="-.", linewidth=1.0, zorder=4)
        gl = ax.gridlines(draw_labels=True, linewidth=0.6, color="#475569", alpha=0.45, linestyle="--", zorder=5)
        gl.top_labels = False
        gl.right_labels = False

    cities = {
        "Riyadh": (46.72, 24.71),
        "Jeddah": (39.19, 21.54),
        "Jubail": (49.66, 27.00),
        "Dammam": (50.10, 26.43),
        "Abha": (42.50, 18.22),
        "Tabuk": (36.57, 28.38),
        "Salalah": (54.09, 17.02),
        "Muscat": (58.38, 23.59),
        "Kuwait": (47.98, 29.38),
        "Doha": (51.53, 25.29),
    }
    for name, (lon_c, lat_c) in cities.items():
        if LON_MIN <= lon_c <= LON_MAX and LAT_MIN <= lat_c <= LAT_MAX:
            ax.plot(lon_c, lat_c, marker="o", markersize=4.2, color="#0f172a", markerfacecolor="#ffffff", markeredgewidth=1.3, zorder=6)
            ax.text(
                lon_c + 0.25,
                lat_c + 0.18,
                name,
                fontsize=7.8,
                fontweight="bold",
                color="#0f172a",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="#ffffff", edgecolor="none", alpha=0.75),
                zorder=6,
            )


def render_phenomenon_map(
    lons,
    lats,
    field,
    active_zone,
    support_mask,
    inhibit_mask,
    title,
    cbar_label,
    cmap,
    levels,
    contour_val,
    contour_label,
    out_path,
    meta_str,
    quiver_u=None,
    quiver_v=None,
):
    """رسم موحد لأي ظاهرة: يبرز منطقة النشاط/الدعم ويوضح مناطق الإحباط/المنع دون صبغ كامل الخريطة."""
    field_s = gaussian_filter(np.nan_to_num(field, nan=0.0), sigma=0.7)
    plot_data = np.ma.masked_where(~active_zone, field_s)

    kw = {"transform": ccrs.PlateCarree()} if HAS_CARTOPY else {}
    if HAS_CARTOPY:
        proj = ccrs.PlateCarree()
        fig, ax = plt.subplots(figsize=(12, 8.5), dpi=160, subplot_kw={"projection": proj})
        ax.set_extent([LON_MIN, LON_MAX, LAT_MIN, LAT_MAX], crs=proj)
    else:
        fig, ax = plt.subplots(figsize=(12, 8.5), dpi=160)
        ax.set_xlim(LON_MIN, LON_MAX)
        ax.set_ylim(LAT_MIN, LAT_MAX)
        ax.set_xlabel("Longitude (°E)")
        ax.set_ylabel("Latitude (°N)")
        ax.grid(True, linestyle="--", alpha=0.35)

    if np.any(active_zone):
        cf = ax.contourf(lons, lats, plot_data, levels=levels, cmap=cmap, extend="both", zorder=1, **kw)
        cbar = plt.colorbar(cf, ax=ax, shrink=0.86, pad=0.04)
        cbar.set_label(cbar_label, fontsize=9.5)

    if support_mask is not None and np.any(support_mask):
        ax.contourf(lons, lats, support_mask.astype(float), levels=[0.5, 1.5], colors=["#0284c7"], alpha=0.28, zorder=2, **kw)
        ax.contour(lons, lats, support_mask.astype(float), levels=[0.5], colors=["#0369a1"], linewidths=1.8, zorder=3, **kw)

    if inhibit_mask is not None and np.any(inhibit_mask):
        ax.contourf(lons, lats, inhibit_mask.astype(float), levels=[0.5, 1.5], colors="none", hatches=["xxx"], zorder=2, **kw)
        ax.contour(lons, lats, inhibit_mask.astype(float), levels=[0.5], colors=["#dc2626"], linestyles="--", linewidths=1.1, alpha=0.75, zorder=3, **kw)

    if contour_val is not None and np.any(active_zone):
        try:
            cs = ax.contour(lons, lats, plot_data, levels=[contour_val], colors="#0f172a", linewidths=1.9, zorder=3, **kw)
            ax.clabel(cs, fmt=contour_label, fontsize=8.2, inline=True)
        except Exception:
            pass

    if quiver_u is not None and quiver_v is not None:
        step = 6
        lon_q, lat_q = np.meshgrid(lons[::step], lats[::step])
        ax.quiver(lon_q, lat_q, quiver_u[::step, ::step], quiver_v[::step, ::step], color="#1e293b", alpha=0.5, scale=220, width=0.002, zorder=4, **kw)

    draw_geo_features(ax)
    ax.set_title(
        f"{title}\n{meta_str} | Blue=Supporters/Active | Red Hatched (xxx)=Inhibitors/Suppression",
        fontsize=9.6,
        fontweight="bold",
        pad=10,
    )

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    now_ast = datetime.now(timezone(timedelta(hours=3)))
    ts_ast = now_ast.strftime("%Y-%m-%d %H:%M UTC+3")

    with tempfile.NamedTemporaryFile(suffix=".grib2", delete=False) as tmp:
        grib_path = tmp.name

    try:
        run_info = download_latest_gfs_grib2(grib_path)
        d = parse_grib_fields(grib_path)
    finally:
        if os.path.exists(grib_path):
            os.remove(grib_path)

    lons, lats = d["lons"], d["lats"]
    meta_str = f"GFS 0.25° GRIB2 ({run_info}) | Updated: {ts_ast}"

    # 1. الحمل الحراري النشط وانخفاض CIN
    cape_active_zone = (d["cape"] >= THRESHOLDS["cape_low_inhibit_jkg"]) & (d["cin_abs"] <= THRESHOLDS["cin_strong_inhibit_jkg"])
    cape_support = (d["cape"] >= THRESHOLDS["cape_active_jkg"]) & (d["cin_abs"] <= THRESHOLDS["cin_max_jkg"])
    cape_inhibit = (d["cin_abs"] > THRESHOLDS["cin_strong_inhibit_jkg"]) | (d["cape"] < THRESHOLDS["cape_low_inhibit_jkg"])
    render_phenomenon_map(
        lons, lats, d["cape"], cape_active_zone, cape_support, cape_inhibit,
        title="CAPE & CIN: Supporters (CAPE>=1000, CIN<=50) vs Inhibitors (CIN>150 or CAPE<250)",
        cbar_label="CAPE (J/kg) [Active/Low-CIN Zone]",
        cmap="YlOrRd",
        levels=np.linspace(250, 3200, 13),
        contour_val=THRESHOLDS["cape_active_jkg"],
        contour_label="CAPE %g",
        out_path=f"{OUT_DIR}/cape_cin.png",
        meta_str=meta_str,
    )

    # 2. قص الرياح ودوامية العواصف
    shear_active_zone = (d["shear_0_6km"] >= THRESHOLDS["shear_weak_inhibit_ms"]) & (d["cape"] >= THRESHOLDS["cape_low_inhibit_jkg"])
    shear_support = (
        (d["shear_0_6km"] >= THRESHOLDS["shear_0_6km_ms"])
        & (d["cape"] >= THRESHOLDS["cape_active_jkg"])
        & (d["srh_0_3km"] >= THRESHOLDS["srh_0_3km_m2s2"])
    )
    shear_inhibit = (d["shear_0_6km"] < THRESHOLDS["shear_weak_inhibit_ms"]) | (d["cape"] < THRESHOLDS["cape_low_inhibit_jkg"])
    render_phenomenon_map(
        lons, lats, d["shear_0_6km"], shear_active_zone, shear_support, shear_inhibit,
        title="0-6km Shear & SRH: Supporters (Shear>=20, CAPE>=1000, SRH>=150) vs Inhibitors (Shear<10 or CAPE<250)",
        cbar_label="0-6 km Wind Shear (m/s)",
        cmap="PuBu",
        levels=np.linspace(10, 36, 14),
        contour_val=THRESHOLDS["shear_0_6km_ms"],
        contour_label="Shear %g m/s",
        out_path=f"{OUT_DIR}/shear_storm.png",
        meta_str=meta_str,
    )

    # 3. الماء القابل للتساقط وتقارب الرياح
    pw_active_zone = (d["pwat_mm"] >= THRESHOLDS["pw_dry_inhibit_mm"]) & (d["conv_10m"] > 0.0)
    pw_support = (d["pwat_mm"] >= THRESHOLDS["pw_heavy_mm"]) & (d["conv_10m"] > 0.0)
    pw_inhibit = (d["pwat_mm"] < THRESHOLDS["pw_dry_inhibit_mm"]) | (d["conv_10m"] <= 0.0)
    render_phenomenon_map(
        lons, lats, d["pwat_mm"], pw_active_zone, pw_support, pw_inhibit,
        title="PWAT & Convergence: Supporters (PWAT>=30mm, Conv>0) vs Inhibitors (PWAT<15mm or Conv<=0)",
        cbar_label="PWAT (mm) [Moist + Convergent]",
        cmap="BuGn",
        levels=np.linspace(15, 65, 11),
        contour_val=THRESHOLDS["pw_heavy_mm"],
        contour_label="PWAT %g mm",
        out_path=f"{OUT_DIR}/pw_moisture.png",
        meta_str=meta_str,
    )

    # 4. الضباب السطحي
    fog_active_zone = (d["spread_2m"] <= 3.5) & (d["rh2m"] >= 80.0) & (d["w10"] <= 5.0)
    fog_support = (
        (d["spread_2m"] <= THRESHOLDS["fog_spread_max_c"])
        & (d["rh2m"] >= THRESHOLDS["fog_rh_min_pct"])
        & (d["w10"] <= THRESHOLDS["fog_wind_max_ms"])
        & (d["cape"] < THRESHOLDS["fog_cape_inhibit_jkg"])
    )
    fog_inhibit = (
        (d["w10"] >= THRESHOLDS["fog_wind_inhibit_ms"])
        | (d["spread_2m"] >= THRESHOLDS["fog_spread_inhibit_c"])
        | (d["cape"] >= THRESHOLDS["fog_cape_inhibit_jkg"])
    )
    render_phenomenon_map(
        lons, lats, d["spread_2m"], fog_active_zone, fog_support, fog_inhibit,
        title="Fog Potential: Supporters (T-Td<=2.5°C, RH>=85%, Wind<=4m/s) vs Inhibitors (Wind>=6m/s, T-Td>=5°C, CAPE>=250)",
        cbar_label="T - Td (°C) [Fog Candidate Zone]",
        cmap="Blues_r",
        levels=np.linspace(0.0, 3.5, 8),
        contour_val=THRESHOLDS["fog_spread_max_c"],
        contour_label="Spread %g°C",
        out_path=f"{OUT_DIR}/fog_potential.png",
        meta_str=meta_str,
        quiver_u=d["u10"],
        quiver_v=d["v10"],
    )

    # 5. عدم الاستقرار الرأسي 850-500 hPa
    lapse_active_zone = (d["lapse_850_500"] >= THRESHOLDS["lapse_stable_inhibit_ckm"]) & (d["cape"] > 100.0)
    lapse_support = (d["lapse_850_500"] >= THRESHOLDS["lapse_vertical_ckm"]) & (d["cape"] > 250.0)
    lapse_inhibit = (d["lapse_850_500"] < THRESHOLDS["lapse_stable_inhibit_ckm"]) | (d["cape"] <= 100.0)
    render_phenomenon_map(
        lons, lats, d["lapse_850_500"], lapse_active_zone, lapse_support, lapse_inhibit,
        title="Lapse Rate 850-500hPa: Supporters (LR>=7.0°C/km, CAPE>250) vs Inhibitors (LR<5.5°C/km or CAPE<=100)",
        cbar_label="Lapse Rate (°C/km)",
        cmap="Oranges",
        levels=np.linspace(5.5, 10.0, 10),
        contour_val=THRESHOLDS["lapse_vertical_ckm"],
        contour_label="7.0 °C/km",
        out_path=f"{OUT_DIR}/lapse_vertical.png",
        meta_str=meta_str,
    )

    # 6. هبات الرياح والغبار المثار
    gust_active_zone = d["gust10"] >= THRESHOLDS["gust_calm_inhibit_ms"]
    gust_support = d["gust10"] >= THRESHOLDS["gust_high_ms"]
    gust_inhibit = d["gust10"] < THRESHOLDS["gust_calm_inhibit_ms"]
    render_phenomenon_map(
        lons, lats, d["gust10"], gust_active_zone, gust_support, gust_inhibit,
        title="Wind Gusts & Dust: Supporters/High Gusts (>=14 m/s) vs Calm/Inhibitors (<7 m/s)",
        cbar_label="Surface Wind Gusts (m/s)",
        cmap="YlGnBu",
        levels=np.linspace(7, 28, 12),
        contour_val=THRESHOLDS["gust_high_ms"],
        contour_label="Gust %g m/s",
        out_path=f"{OUT_DIR}/wind_gusts.png",
        meta_str=meta_str,
        quiver_u=d["u10"],
        quiver_v=d["v10"],
    )


if __name__ == "__main__":
    main()
