import argparse, math, csv
import numpy as np, xarray as xr, pandas as pd, matplotlib.pyplot as plt

# ---------- helpers ----------
def open_nc(path):
    try: return xr.open_dataset(path, engine="netcdf4")
    except: return xr.open_dataset(path, engine="h5netcdf")

def wrap_lon_to_180(ds):
    if "lon" in ds.coords and np.nanmax(ds["lon"]) > 180:
        ds = ds.assign_coords(lon=((ds.lon + 180) % 360) - 180).sortby("lon")
    return ds

def choose_var(ds, candidates):
    for n in candidates:
        if n in ds.variables: return ds[n].squeeze()
    # fallback: first data variable
    return ds[list(ds.data_vars)[0]].squeeze()

def robust_bounds(a, p=(2,98)):
    v = a[np.isfinite(a)]
    lo, hi = np.percentile(v, p)
    return float(lo), float(hi)

def norm01_clip(a, lo, hi):
    return np.clip((a - lo)/max(hi-lo, 1e-9), 0, 1)

def gaussian_suitability(T, Topt, sigma):
    return np.clip(np.exp(-0.5 * ((T - Topt)/(sigma+1e-9))**2), 0, 1)

def haversine_km(lat1, lon1, lat2, lon2):
    R=6371.0
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = np.radians(lat2-lat1); dlmb = np.radians(lon2-lon1)
    a = np.sin(dphi/2)**2 + np.cos(p1)*np.cos(p2)*np.sin(dlmb/2)**2
    return 2*R*np.arcsin(np.sqrt(a))

def nonmax_suppress(lat, lon, score, idxs_sorted, min_sep_km, max_pts):
    chosen=[]  # (lat,lon,score,i,j)
    for i,j in idxs_sorted:
        la, lo = float(lat[i]), float(lon[j])
        sc = float(score[i,j])
        ok=True
        for cla, clo, _, _, _ in chosen:
            if haversine_km(la, lo, cla, clo) < min_sep_km:
                ok=False; break
        if ok:
            chosen.append((la, lo, sc, int(i), int(j)))
            if len(chosen) >= max_pts: break
    return chosen

def align_to(chl_da, other_da):
    if not (np.array_equal(chl_da.lat, other_da.lat) and np.array_equal(chl_da.lon, other_da.lon)):
        other_da = other_da.interp(lat=chl_da.lat, lon=chl_da.lon)
    return other_da

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser(description="Predict shark lat/lon from CHL + daytime SST and write Excel.")
    ap.add_argument("--chl", required=True, help="L3 mapped chlorophyll .nc (e.g., MODIS/PACE)")
    ap.add_argument("--sst", required=True, help="L3 mapped daytime SST .nc (e.g., MODIS)")
    ap.add_argument("--chl-var", default="chlor_a", help="CHL variable name (default chlor_a)")
    ap.add_argument("--sst-var", default="sst", help="SST variable name (default sst)")
    ap.add_argument("--topt", type=float, default=21.0, help="Optimal SST (°C) for target species/region")
    ap.add_argument("--sigma", type=float, default=3.0, help="Width of suitable SST band (°C)")
    ap.add_argument("--use-fronts", action="store_true", help="Add fronts from SST gradient as a proxy")
    ap.add_argument("--use-warm-anom", action="store_true", help="Boost warm anomalies vs per-lat median")
    ap.add_argument("--w-chl", type=float, default=0.5, help="Weight for plankton suitability")
    ap.add_argument("--w-temp", type=float, default=0.4, help="Weight for thermal suitability")
    ap.add_argument("--w-front", type=float, default=0.1, help="Weight for fronts (only if --use-fronts)")
    ap.add_argument("--top-percent", type=float, default=1.0, help="Top %% of HSI cells considered (e.g., 1.0)")
    ap.add_argument("--min-sep-km", type=float, default=50.0, help="Minimum spacing between output points")
    ap.add_argument("--max-points", type=int, default=300, help="Maximum number of coordinates to export")
    ap.add_argument("--out-xlsx", default="predicted_sharks.xlsx", help="Excel filename")
    args = ap.parse_args()

    # Load & align grids
    ds_chl = wrap_lon_to_180(open_nc(args.chl))
    ds_sst = wrap_lon_to_180(open_nc(args.sst))
    chl_da = choose_var(ds_chl, [args.chl_var, "chlor_a", "CHL", "chl"])
    sst_da = choose_var(ds_sst, [args.sst_var, "sst", "SST", "sea_surface_temperature"])
    sst_da = align_to(chl_da, sst_da)

    lat = chl_da["lat"].values
    lon = chl_da["lon"].values
    CHL = chl_da.values.astype("float32")
    T   = sst_da.values.astype("float32")

    # 1) Plankton suitability (log-scaled & robust-normalized)
    CHL_log = np.log10(np.clip(CHL, 1e-6, None))
    clo, chi = robust_bounds(CHL_log); S_plank = norm01_clip(CHL_log, clo, chi)

    # 2) Thermal suitability (Gaussian around Topt); clip extremes robustly first
    Tlo, Thi = robust_bounds(T); Tclip = np.clip(T, Tlo, Thi)
    S_temp = gaussian_suitability(Tclip, args.topt, args.sigma)

    # Optional warm anomaly boost vs per-lat median
    if args.use_warm_anom:
        zonal_med = np.nanmedian(Tclip, axis=1, keepdims=True)
        anom = Tclip - zonal_med
        alo, ahi = robust_bounds(anom); S_anom = norm01_clip(anom, alo, ahi)
        S_temp = np.clip(0.8*S_temp + 0.2*S_anom, 0, 1)

    # 3) Fronts/eddies proxy from SST gradient magnitude
    if args.use_fronts:
        gy, gx = np.gradient(Tclip)
        grad = np.hypot(gx, gy)
        glo, ghi = robust_bounds(grad); S_front = norm01_clip(grad, glo, ghi)
        w_front = args.w_front
    else:
        S_front = np.zeros_like(S_temp); w_front = 0.0

    # Combine to HSI (normalize weights over used layers)
    w_chl, w_temp = args.w_chl, args.w_temp
    wsum = w_chl + w_temp + w_front
    if wsum <= 0: w_chl, w_temp, w_front, wsum = 1.0, 0.0, 0.0, 1.0
    HSI = (w_chl*S_plank + w_temp*S_temp + w_front*S_front) / wsum
    HSI = np.clip(HSI, 0, 1)

    # Choose candidate cells (top X%) and sort by score
    thr = np.nanpercentile(HSI, 100.0 - np.clip(args.top_percent, 0.1, 100.0))
    ii, jj = np.where(HSI >= thr)
    scores = HSI[ii, jj]
    order = np.argsort(-scores)
    idxs_sorted = np.stack([ii[order], jj[order]], axis=1)

    # Enforce spacing and build table
    chosen = nonmax_suppress(lat, lon, HSI, idxs_sorted, args.min_sep_km, args.max_points)

    rows = []
    for la, lo, sc, i, j in chosen:
        rows.append({
            "lat": round(la, 6),
            "lon": round(lo, 6),
            "score": round(sc, 4),
            "nCHL": round(float(S_plank[i, j]), 4),
            "nTEMP": round(float(S_temp[i, j]), 4),
            "nFRONT": round(float(S_front[i, j]), 4),
        })
    df = pd.DataFrame(rows)

    # Write Excel (points + README)
    with pd.ExcelWriter(args.out_xlsx, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="points")
        readme = pd.DataFrame({
            "Field": [
                "Model", "CHL suitability", "TEMP suitability",
                "Fronts proxy", "Weights", "Top percent", "Min spacing (km)",
                "Files"
            ],
            "Value": [
                "HSI = wCHL·S_plankton + wTEMP·S_temp (+ wFRONT·S_front)",
                "log10(CHL) robust 2–98% normalized → higher = more productive",
                f"Gaussian centered at Topt={args.topt}°C, sigma={args.sigma}°C; optional warm-anomaly boost",
                "SST gradient magnitude (front/eddy proxy), robust normalized",
                f"wCHL={w_chl/wsum:.2f}, wTEMP={w_temp/wsum:.2f}, wFRONT={w_front/wsum:.2f}",
                f"{args.top_percent}%",
                f"{args.min_sep_km}",
                f"CHL file={args.chl} | SST file={args.sst}"
            ]
        })
        readme.to_excel(xw, index=False, sheet_name="README")

    # Quick map for your report
    plt.figure(figsize=(12,6))
    plt.pcolormesh(lon, lat, HSI, shading="auto", cmap="turbo")
    plt.colorbar(label="Habitat Suitability (0–1)")
    plt.title("Predicted Shark Foraging Habitat (HSI)")
    plt.xlabel("Longitude (°)"); plt.ylabel("Latitude (°)")
    plt.tight_layout(); plt.savefig("HSI_map.png", dpi=220); plt.close()

    print(f"Saved {len(df)} points to {args.out_xlsx} and HSI_map.png")

if __name__ == "__main__":
    main()
