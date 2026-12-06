import os
import tempfile
from datetime import datetime, timedelta, timezone
import numpy as np
import requests
import cfgrib
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import metpy.calc as mpcalc
from metpy.units import units

# نطاق المملكة والخليج
LAT_MIN, LAT_MAX = 15.0, 33.0
LON_MIN, LON_MAX = 34.0, 60.0

THRESHOLDS = {
    "cape_active_jkg": 1000.0,       # J/kg (حمل حراري نشط)
    "cape_severe_jkg": 2500.0,       # J/kg (عواصف شديدة)
    "cin_max_jkg": 50.0,             # J/kg (حد الكبح المنخفض)
    "shear_0_6km_ms": 20.0,          # m/s  (قص رياح 0-6 كم)
    "srh_0_3km_m2s2": 150.0,         # m²/s² (دوامية نسبية للعاصفة 0-3 كم)
    "pw_heavy_mm": 30.0,             # mm   (الماء القابل للتساقط الحقيقي PWAT)
    "fog_spread_max_c": 2.5,         # °C   (T2m - Td2m <= 2.5°C)
    "fog_wind_max_ms": 4.0,          # m/s  (رياح سطحية خفيفة <= 4 m/s)
    "lapse_vertical_ckm": 7.0,       # °C/km (معدل التناقص الرأسي 850-500 hPa)
    "gust_high_ms": 14.0,            # m/s  (هبات رياح سطحية نشطة)
}


def download_latest_gfs_grib2(dest_path):
    """تنزيل أحدث ملف GFS 0.25° GRIB2 مقصوص على المملكة والخليج من NOAA NOMADS."""
    now_utc = datetime.now(timezone.utc)
    cycles = [18, 12, 6, 0]

    # تجربة اليوم الحالي واليوم السابق لاختيار أحدث دورة متاحة على الخادم
    candidate_runs = []
    for day_offset in [0, 1]:
        dt = now_utc - timedelta(days=day_offset)
        date_str = dt.strftime("%Y%m%d")
        for cyc in cycles:
            run_dt = datetime(dt.year, dt.month, dt.day, cyc, tzinfo=timezone.utc)
            if run_dt <= now_utc - timedelta(hours=3):
                # اختيار أقرب ساعة تنبؤ (f000 إلى f009)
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
            # المتغيرات المطلوبة
            "var_CAPE": "on",
            "var_CIN": "on",
            "var_PWAT": "on",
            "var_HLCY": "on",
            "var_HPBL": "on",
            "var_TMP": "on",
            "var_DPT": "on",
            "var_UGRD": "on",
            "var_VGRD": "on",
            "var_GUST": "on",
            "var_HGT": "on",
            # المستويات المطلوبة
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


def parse_grib_fields(grib_path):
    """قراءة حقول GRIB2 عبر cfgrib واستخراج المتغيرات الفيزيائية بدقة."""
    datasets = cfgrib.open_datasets(grib_path)

    fields = {}
    lats = None
    lons = None

    for ds in datasets:
        if lats is None and "latitude" in ds.coords:
            lats = ds["latitude"].values
            lons = ds["longitude"].values

        for var_name in ds.data_vars:
            da = ds[var_name]
            arr = np.squeeze(da.values)
            if arr.ndim != 2:
                # التعامل مع متغيرات مستويات الضغط (850 و 500 hPa)
                if "isobaricInhPa" in da.dims:
                    for p_val in da["isobaricInhPa"].values:
                        sub = np.squeeze(da.sel(isobaricInhPa=p_val).values)
                        fields[f"{var_name}_{int(p_val)}"] = sub
                continue

            # تمييز المستويات الرأسية للرياح والدوامية
            if var_name == "hlcy" and "heightAboveGroundLayer" in da.coords:
                top_m = float(da["heightAboveGroundLayer"].values)
                if np.isclose(top_m, 3000.0):
                    fields["srh_0_3km"] = arr
            elif var_name in ("u", "v") and "heightAboveGroundLayer" in da.coords:
                top_m = float(da["heightAboveGroundLayer"].values)
                if np.isclose(top_m, 6000.0):
                    fields[f"{var_name}_0_6km"] = arr
            elif var_name == "u10" or (var_name == "u" and "heightAboveGround" in da.coords and np.isclose(float(da["heightAboveGround"].values), 10.0)):
                fields["u10"] = arr
            elif var_name == "v10" or (var_name == "v" and "heightAboveGround" in da.coords and np.isclose(float(da["heightAboveGround"].values), 10.0)):
                fields["v10"] = arr
            elif var_name == "t2m" or (var_name == "t" and "heightAboveGround" in da.coords and np.isclose(float(da["heightAboveGround"].values), 2.0)):
                fields["t2m_k"] = arr
            elif var_name == "d2m" or (var_name == "dpt" and "heightAboveGround" in da.coords and np.isclose(float(da["heightAboveGround"].values), 2.0)):
                fields["d2m_k"] = arr
            else:
                fields[var_name] = arr

    # ترتيب خطوط العرض تصاعدياً إن كانت مقلوبة (من الشمال للجنوب)
    if lats[0] > lats[-1]:
        lats = lats[::-1]
        for k in list(fields.keys()):
            if fields[k].ndim == 2:
                fields[k] = fields[k][::-1, :]

    t2m_c = fields["t2m_k"] - 273.15
    d2m_c = fields["d2m_k"] - 273.15
    spread_2m = t2m_c - d2m_c

    u10 = fields["u10"]
    v10 = fields["v10"]
    w10 = np.hypot(u10, v10)
    gust10 = fields.get("gust", w10)

    cape = np.maximum(fields.get("cape", np.zeros_like(t2m_c)), 0.0)
    # تحويل CIN إلى قيمة موجبة للمقارنة بسهولة (CIN < 50 J/kg)
    cin_raw = fields.get("cin", np.zeros_like(t2m_c))
    cin_abs = np.abs(cin_raw)

    # قص الرياح الفعلي 0-6 كم (من متغير USTM/VSTM أو طبقة 6000-0m أو فرق 500-سطح)
    if "u_0_6km" in fields and "v_0_6km" in fields:
        shear_0_6km = np.hypot(fields["u_0_6km"], fields["v_0_6km"])
    else:
        shear_0_6km = np.hypot(fields["u_500"] - u10, fields["v_500"] - v10)

    srh_0_3km = fields.get("srh_0_3km", np.zeros_like(t2m_c))
    pwat_mm = fields.get("pwat", np.zeros_like(t2m_c))  # في GFS وحدة PWAT هي kg/m^2 = mm

    # تقارب الرياح السطحية
    dx, dy = mpcalc.lat_lon_grid_deltas(lons * units.deg, lats * units.deg)
    conv_10m = (-mpcalc.divergence(u10 * units("m/s"), v10 * units("m/s"), dx=dx, dy=dy)).magnitude * 1e5

    # معدل التناقص الحراري الرأسي الفعلي بين 850 و 500 hPa باستخدام الارتفاع الجهدي الفعلي
    t850 = fields["t_850"] - 273.15
    t500 = fields["t_500"] - 273.15
    dz_km = np.maximum((fields["gh_500"] - fields["gh_850"]) / 1000.0, 3.0)
    lapse_850_500 = (t850 - t500) / dz_km

    return {
        "lons": lons,
        "lats": lats,
        "cape": cape,
        "cin_abs": cin_abs,
        "shear_0_6km": shear_0_6km,
        "srh_0_3km": srh_0_3km,
        "pwat_mm": pwat_mm,
        "conv_10m": conv_10m,
        "spread_2m": spread_2m,
        "w10": w10,
        "gust10": gust10,
        "lapse_850_500": lapse_850_500,
    }


def render_map(lons, lats, field, mask, title, cbar_label, cmap, levels, contour_val, contour_label, out_path, meta_str):
    fig, ax = plt.subplots(figsize=(12, 8.5), dpi=150)
    field_s = gaussian_filter(np.nan_to_num(field, nan=0.0), sigma=0.8)

    cf = ax.contourf(lons, lats, field_s, levels=levels, cmap=cmap, extend="both")
    cbar = plt.colorbar(cf, ax=ax, shrink=0.86, pad=0.02)
    cbar.set_label(cbar_label, fontsize=10)

    if contour_val is not None:
        try:
            cs = ax.contour(lons, lats, field_s, levels=[contour_val], colors="#111827", linewidths=1.8)
            ax.clabel(cs, fmt=contour_label, fontsize=8.5)
        except Exception:
            pass

    if mask is not None and np.any(mask):
        ax.contourf(lons, lats, mask.astype(float), levels=[0.5, 1.5], colors="none", hatches=["///"])
        ax.contour(lons, lats, mask.astype(float), levels=[0.5], colors="#dc2626", linewidths=1.6)

    ax.set_xlim(LON_MIN, LON_MAX)
    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_xlabel("Longitude (°E)")
    ax.set_ylabel("Latitude (°N)")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.set_title(f"{title}\n{meta_str} | Hatched/Red = Critical Condition Met", fontsize=10.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs("public/maps", exist_ok=True)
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

    # 1) الحمل الحراري النشط مع انخفاض CIN
    mask_cape = (d["cape"] >= THRESHOLDS["cape_active_jkg"]) & (d["cin_abs"] <= THRESHOLDS["cin_max_jkg"])
    render_map(
        lons, lats, d["cape"], mask_cape,
        title=f"GFS Surface CAPE (J/kg) & Low CIN (<= {THRESHOLDS['cin_max_jkg']:.0f} J/kg)",
        cbar_label="CAPE (J/kg)",
        cmap="YlOrRd",
        levels=np.linspace(0, 3200, 17),
        contour_val=THRESHOLDS["cape_active_jkg"],
        contour_label="CAPE %g",
        out_path="public/maps/cape_cin.png",
        meta_str=meta_str,
    )

    # 2) قص الرياح 0-6 كم + دوامية 0-3 كم SRH + CAPE (العواصف الشديدة/المنظمة)
    mask_shear = (
        (d["shear_0_6km"] >= THRESHOLDS["shear_0_6km_ms"])
        & (d["cape"] >= THRESHOLDS["cape_active_jkg"])
        & (d["srh_0_3km"] >= THRESHOLDS["srh_0_3km_m2s2"])
    )
    render_map(
        lons, lats, d["shear_0_6km"], mask_shear,
        title=f"0-6 km Bulk Shear (m/s) | Critical: Shear>=20, CAPE>=1000, 0-3km SRH>=150",
        cbar_label="0-6 km Wind Shear (m/s)",
        cmap="PuBu",
        levels=np.linspace(0, 36, 19),
        contour_val=THRESHOLDS["shear_0_6km_ms"],
        contour_label="Shear %g m/s",
        out_path="public/maps/shear_storm.png",
        meta_str=meta_str,
    )

    # 3) الماء القابل للتساقط الحقيقي (PWAT) وتقارب الرياح السطحية
    mask_moisture = (d["pwat_mm"] >= THRESHOLDS["pw_heavy_mm"]) & (d["conv_10m"] > 0.0)
    render_map(
        lons, lats, d["pwat_mm"], mask_moisture,
        title=f"Precipitable Water PWAT (mm) + Surface Convergence > 0",
        cbar_label="PWAT (mm)",
        cmap="BuGn",
        levels=np.linspace(5, 65, 13),
        contour_val=THRESHOLDS["pw_heavy_mm"],
        contour_label="PWAT %g mm",
        out_path="public/maps/pw_moisture.png",
        meta_str=meta_str,
    )

    # 4) ملاءمة الضباب السطحي (T2m - Td2m <= 2.5°C ورياح 10م <= 4 m/s)
    mask_fog = (d["spread_2m"] <= THRESHOLDS["fog_spread_max_c"]) & (d["w10"] <= THRESHOLDS["fog_wind_max_ms"])
    render_map(
        lons, lats, d["spread_2m"], mask_fog,
        title=f"Dew Point Depression T-Td (°C) | Fog Zone: Spread <= {THRESHOLDS['fog_spread_max_c']}°C & Wind <= {THRESHOLDS['fog_wind_max_ms']} m/s",
        cbar_label="T - Td (°C)",
        cmap="coolwarm_r",
        levels=np.linspace(0, 20, 11),
        contour_val=THRESHOLDS["fog_spread_max_c"],
        contour_label="Spread %g°C",
        out_path="public/maps/fog_potential.png",
        meta_str=meta_str,
    )

    # 5) عدم الاستقرار الرأسي/الحملي الفعلي (850-500 hPa Lapse Rate)
    mask_lapse = (d["lapse_850_500"] >= THRESHOLDS["lapse_vertical_ckm"]) & (d["cape"] > 250.0)
    render_map(
        lons, lats, d["lapse_850_500"], mask_lapse,
        title="Vertical/Convective Lapse Rate 850-500 hPa (°C/km) [Vertical Instability]",
        cbar_label="Lapse Rate (°C/km)",
        cmap="Oranges",
        levels=np.linspace(3, 10, 15),
        contour_val=THRESHOLDS["lapse_vertical_ckm"],
        contour_label="7.0 °C/km",
        out_path="public/maps/lapse_vertical.png",
        meta_str=meta_str,
    )

    # 6) هبات الرياح السطحية / الغبار المثار
    mask_gust = d["gust10"] >= THRESHOLDS["gust_high_ms"]
    render_map(
        lons, lats, d["gust10"], mask_gust,
        title=f"Surface Wind Gusts (m/s) | High Gust / Dust Threshold >= {THRESHOLDS['gust_high_ms']} m/s",
        cbar_label="Wind Gusts (m/s)",
        cmap="YlGnBu",
        levels=np.linspace(0, 28, 15),
        contour_val=THRESHOLDS["gust_high_ms"],
        contour_label="Gust %g m/s",
        out_path="public/maps/wind_gusts.png",
        meta_str=meta_str,
    )


if __name__ == "__main__":
    main()
