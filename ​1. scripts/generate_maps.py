import os
from datetime import datetime, timedelta, timezone
import numpy as np
import requests
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import metpy.calc as mpcalc
from metpy.units import units

# نطاق المملكة والخليج
LAT_MIN, LAT_MAX = 15.0, 33.0
LON_MIN, LON_MAX = 34.0, 60.0
GRID_STEP = 1.5  # درجة عرض/طول لتسريع الجلب المجاني وتغطية الإقليم بالكامل

THRESHOLDS = {
    "cape_active_jkg": 1000.0,       # حمل حراري نشط
    "cape_severe_jkg": 2500.0,       # حمل حراري مرتفع جداً
    "cin_max_jkg": 50.0,             # حد كبح منخفض لبدء/استمرار الحمل
    "shear_0_6km_ms": 20.0,          # قص رياح 0-6 كم لدعم تنظيم العواصف
    "pw_heavy_mm": 30.0,             # ماء قابل للتساقط / رطوبة عمودية عالية
    "mfc_pos_threshold": 0.0,        # تقارب رطوبة سطحي موجب
    "fog_spread_max_c": 2.5,         # تقارب الحرارة ونقطة الندى (T - Td <= 2.5°C)
    "fog_wind_max_ms": 4.0,          # رياح سطحية خفيفة للضباب (<= 4 m/s)
    "gust_high_ms": 14.0,            # هبات/رياح نشطة أو غبار مثار
}


def build_grid():
    lats = np.arange(LAT_MIN, LAT_MAX + 0.01, GRID_STEP)
    lons = np.arange(LON_MIN, LON_MAX + 0.01, GRID_STEP)
    lon2d, lat2d = np.meshgrid(lons, lats)
    return lats, lons, lon2d, lat2d


def fetch_open_meteo_grid(lats, lons):
    """جلب بيانات الساعة الحالية من Open-Meteo لنقاط الشبكة."""
    lat_pts = []
    lon_pts = []
    for la in lats:
        for lo in lons:
            lat_pts.append(round(float(la), 2))
            lon_pts.append(round(float(lo), 2))

    url = "https://api.open-meteo.com/v1/forecast"
    params = {
        "latitude": ",".join(str(x) for x in lat_pts),
        "longitude": ",".join(str(x) for x in lon_pts),
        "hourly": ",".join([
            "temperature_2m",
            "dew_point_2m",
            "relative_humidity_2m",
            "wind_speed_10m",
            "wind_direction_10m",
            "wind_gusts_10m",
            "wind_speed_80m",
            "wind_direction_80m",
            "wind_speed_120m",
            "wind_direction_120m",
            "cape",
            "convective_inhibition",
            "temperature_850hpa",
            "temperature_500hpa",
            "wind_speed_850hpa",
            "wind_direction_850hpa",
            "wind_speed_500hpa",
            "wind_direction_500hpa",
        ]),
        "wind_speed_unit": "ms",
        "timezone": "UTC",
        "forecast_days": 1,
    }
    resp = requests.get(url, params=params, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    if isinstance(payload, dict):
        payload = [payload]

    ny, nx = len(lats), len(lons)
    shape = (ny, nx)

    def extract_now(key, default=np.nan):
        arr = np.full(ny * nx, default, dtype=float)
        for idx, item in enumerate(payload):
            hourly = item.get("hourly", {})
            vals = hourly.get(key, [])
            if vals:
                # اختيار أقرب ساعة للحظة الحالية
                now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:00")
                times = hourly.get("time", [])
                pos = times.index(now_utc) if now_utc in times else 0
                v = vals[pos]
                arr[idx] = float(v) if v is not None else default
        return arr.reshape(shape)

    t2m = extract_now("temperature_2m")
    td2m = extract_now("dew_point_2m")
    rh2m = extract_now("relative_humidity_2m")
    w10 = extract_now("wind_speed_10m", 0.0)
    wd10 = extract_now("wind_direction_10m", 0.0)
    gust10 = extract_now("wind_gusts_10m", np.nan)
    w850 = extract_now("wind_speed_850hpa", 0.0)
    wd850 = extract_now("wind_direction_850hpa", 0.0)
    w500 = extract_now("wind_speed_500hpa", 0.0)
    wd500 = extract_now("wind_direction_500hpa", 0.0)
    t850 = extract_now("temperature_850hpa")
    t500 = extract_now("temperature_500hpa")
    cape = extract_now("cape", 0.0)
    cin = extract_now("convective_inhibition", 0.0)

    # حساب تقارب الحرارة ونقطة الندى
    spread_2m = t2m - td2m

    # تقدير قص الرياح العمودي بين 850 و500 hPa كبديل عملي متاح في Open-Meteo
    u850, v850 = mpcalc.wind_components(w850 * units("m/s"), wd850 * units.deg)
    u500, v500 = mpcalc.wind_components(w500 * units("m/s"), wd500 * units.deg)
    shear_850_500 = mpcalc.wind_speed(u500 - u850, v500 - v850).to("m/s").magnitude

    # حساب مركبات الرياح السطحية وتقارب الرياح السطحية (كمؤشر مبدئي لتقارب الرطوبة)
    u10, v10 = mpcalc.wind_components(w10 * units("m/s"), wd10 * units.deg)
    dx, dy = mpcalc.lat_lon_grid_deltas(lons * units.deg, lats * units.deg)
    # تقارب الرياح الأفقية (-div)
    conv_10m = (-mpcalc.divergence(u10, v10, dx=dx, dy=dy)).magnitude * 1e5  # *1e5 s^-1

    # تقدير معدل التناقص الحراري الرأسي بين 850 و500 hPa (تقريباً 4.1 كم)
    # ملاحظة: هذا استقرار رأسي/حملي وليس عدم استقرار أفقياً
    lapse_850_500 = ((t850 - t500) / 4.1)

    # تقدير مبدئي لـ PW من نقطة الندى السطحية (معادلة هان/تقريب عمودي مبدئي عند غياب TCWV المباشر)
    td_c = np.clip(td2m, -20.0, 35.0)
    pw_proxy_mm = np.exp(0.065 * td_c + 1.15)

    return {
        "t2m": t2m,
        "td2m": td2m,
        "spread_2m": spread_2m,
        "rh2m": rh2m,
        "w10": w10,
        "gust10": np.where(np.isnan(gust10), w10, gust10),
        "cape": cape,
        "cin": cin,
        "shear_850_500": shear_850_500,
        "conv_10m": conv_10m,
        "lapse_850_500": lapse_850_500,
        "pw_proxy_mm": pw_proxy_mm,
    }


def render_map(lons, lats, field, mask, title, cbar_label, cmap, levels, contour_val, contour_label, out_path, timestamp_str):
    fig, ax = plt.subplots(figsize=(12, 8.5), dpi=150)
    field_s = gaussian_filter(np.nan_to_num(field, nan=0.0), sigma=0.7)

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
    ax.set_title(f"{title}\nUpdated: {timestamp_str} (UTC+3) | Hatched/Red = Critical Condition Met", fontsize=11, fontweight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    os.makedirs("public/maps", exist_ok=True)
    now_ast = datetime.now(timezone(timedelta(hours=3)))
    ts_str = now_ast.strftime("%Y-%m-%d %H:%M")

    lats, lons, _, _ = build_grid()
    d = fetch_open_meteo_grid(lats, lons)

    # 1) الحمل الحراري النشط مع انخفاض CIN
    mask_cape = (d["cape"] >= THRESHOLDS["cape_active_jkg"]) & (d["cin"] <= THRESHOLDS["cin_max_jkg"])
    render_map(
        lons, lats, d["cape"], mask_cape,
        title=f"Convective CAPE (J/kg) & Low CIN (<= {THRESHOLDS['cin_max_jkg']:.0f} J/kg)",
        cbar_label="CAPE (J/kg)",
        cmap="YlOrRd",
        levels=np.linspace(0, 3000, 13),
        contour_val=THRESHOLDS["cape_active_jkg"],
        contour_label="CAPE %g",
        out_path="public/maps/cape_cin.png",
        timestamp_str=ts_str,
    )

    # 2) قص الرياح العمودي (850-500 hPa proxy) لدعم تنظيم العواصف
    mask_shear = (d["shear_850_500"] >= THRESHOLDS["shear_0_6km_ms"]) & (d["cape"] >= THRESHOLDS["cape_active_jkg"])
    render_map(
        lons, lats, d["shear_850_500"], mask_shear,
        title=f"Vertical Wind Shear Proxy 850-500 hPa (m/s) + CAPE >= {THRESHOLDS['cape_active_jkg']:.0f}",
        cbar_label="Shear (m/s)",
        cmap="PuBu",
        levels=np.linspace(0, 35, 15),
        contour_val=THRESHOLDS["shear_0_6km_ms"],
        contour_label="Shear %g",
        out_path="public/maps/shear_storm.png",
        timestamp_str=ts_str,
    )

    # 3) الرطوبة العمودية (PW Proxy) وتقارب الرياح السطحية
    mask_moisture = (d["pw_proxy_mm"] >= THRESHOLDS["pw_heavy_mm"]) & (d["conv_10m"] > THRESHOLDS["mfc_pos_threshold"])
    render_map(
        lons, lats, d["pw_proxy_mm"], mask_moisture,
        title=f"Precipitable Water Proxy (mm) + Surface Convergence > 0",
        cbar_label="PW Proxy (mm)",
        cmap="BuGn",
        levels=np.linspace(10, 60, 11),
        contour_val=THRESHOLDS["pw_heavy_mm"],
        contour_label="PW %g",
        out_path="public/maps/pw_moisture.png",
        timestamp_str=ts_str,
    )

    # 4) ملاءمة الضباب السطحي (T - Td <= 2.5°C ورياح سطحية <= 4 m/s)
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
        timestamp_str=ts_str,
    )

    # 5) عدم الاستقرار الرأسي/الحملي (850-500 hPa Lapse Rate) - مصحح كعدم استقرار رأسي وليس أفقياً
    mask_lapse = (d["lapse_850_500"] >= 7.0) & (d["cape"] > 250.0)
    render_map(
        lons, lats, d["lapse_850_500"], mask_lapse,
        title="Vertical/Convective Lapse Rate 850-500 hPa (°C/km) [Vertical Instability, Not Horizontal]",
        cbar_label="Lapse Rate (°C/km)",
        cmap="Oranges",
        levels=np.linspace(3, 10, 15),
        contour_val=7.0,
        contour_label="7.0 °C/km",
        out_path="public/maps/lapse_vertical.png",
        timestamp_str=ts_str,
    )

    # 6) هبات الرياح / الغبار المثار (10m Wind Gusts)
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
        timestamp_str=ts_str,
    )


if __name__ == "__main__":
    main()
