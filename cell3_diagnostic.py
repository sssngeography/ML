# ═══ CELL 3 (REPLACEMENT) — Pixel-Level Data Extraction with Diagnostics ════
# Drop-in replacement for the original Cell 3. Run Cells 1-2 first (unchanged),
# then run this block instead of the original Cell 3. It will print a per-layer
# table of valid pixels INSIDE the municipality mask, which pinpoints the
# raster causing "Too few valid pixels".

print(f"\n{SEP}\n  CELL 3 — PIXEL-LEVEL DATA EXTRACTION (diagnostic)\n{SEP}")
t0 = time.time()

with rasterio.open(LST_RASTER) as _r:
    REF_CRS = _r.crs; REF_TFM = _r.transform
    REF_W   = _r.width; REF_H = _r.height; REF_BND = _r.bounds
DATA_CRS = str(REF_CRS)
print(f"  Reference (LST):")
print(f"    size   : {REF_W} x {REF_H} = {REF_W*REF_H:,} px")
print(f"    CRS    : {DATA_CRS}")
print(f"    bounds : L={REF_BND.left:.2f}  B={REF_BND.bottom:.2f}  "
      f"R={REF_BND.right:.2f}  T={REF_BND.top:.2f}")

def robust_nodata_mask(arr, declared_nd):
    """Flag common sentinel values even when src.nodata is None/wrong."""
    m = ~np.isfinite(arr)
    if declared_nd is not None:
        m |= (arr == declared_nd)
    for s in (-9999.0, -3.4e38, 3.4028234663852886e+38, 32767, -32768):
        m |= np.isclose(arr, s, rtol=0, atol=1e-3)
    return m

ALIGNED = {}
print(f"\n  Per-layer alignment & validity on reference grid:")
print(f"    {'Layer':<18} {'src_CRS_same':>13} {'src_nd':>12} "
      f"{'src_valid':>12} {'ref_valid':>12} {'min':>10} {'max':>10}")
for name, path in {**ALL_PRED, "LST": LST_RASTER}.items():
    if not Path(path).exists():
        print(f"    {name:<18} MISSING FILE: {path}")
        ALIGNED[name] = np.full((REF_H, REF_W), np.nan, np.float32)
        continue
    with rasterio.open(path) as src:
        raw = src.read(1).astype(np.float32)
        declared_nd = src.nodata
        nd_mask = robust_nodata_mask(raw, declared_nd)
        raw = np.where(nd_mask, np.nan, raw)
        src_valid = int((~nd_mask).sum())
        same_crs  = (src.crs == REF_CRS)
        if src.width == REF_W and src.height == REF_H and same_crs:
            aligned = raw
        else:
            aligned = np.full((REF_H, REF_W), np.nan, np.float32)
            reproject(raw, aligned,
                      src_transform=src.transform, src_crs=src.crs,
                      dst_transform=REF_TFM, dst_crs=REF_CRS,
                      resampling=Resampling.bilinear,
                      src_nodata=np.nan, dst_nodata=np.nan)
        ALIGNED[name] = aligned
        ref_valid = int(np.isfinite(aligned).sum())
        finite = aligned[np.isfinite(aligned)]
        mn = float(finite.min()) if finite.size else float("nan")
        mx = float(finite.max()) if finite.size else float("nan")
        print(f"    {name:<18} {str(same_crs):>13} {str(declared_nd):>12} "
              f"{src_valid:>12,} {ref_valid:>12,} {mn:>10.3f} {mx:>10.3f}")

def shp_mask(p, tfm, h, w, crs):
    gdf = gpd.read_file(p).to_crs(crs)
    shps = [(mapping(g), 1) for g in gdf.geometry if g is not None]
    mask = (rasterize(shps, (h, w), transform=tfm, fill=0, dtype=np.uint8)
            if shps else np.zeros((h, w), np.uint8))
    return mask, gdf

MUNI_MASK, muni_gdf = shp_mask(MUNICIPALITY_SHP, REF_TFM, REF_H, REF_W, DATA_CRS)
orig_crs = gpd.read_file(MUNICIPALITY_SHP).crs
print(f"\n  Municipality shapefile:")
print(f"    original CRS     : {orig_crs}")
print(f"    reproj bounds    : {tuple(round(v,2) for v in muni_gdf.total_bounds)}")
print(f"    raster bounds    : "
      f"({REF_BND.left:.2f}, {REF_BND.bottom:.2f}, "
      f"{REF_BND.right:.2f}, {REF_BND.top:.2f})")
print(f"    pixels in mask   : {MUNI_MASK.sum():,}")

if MUNI_MASK.sum() == 0:
    raise RuntimeError(
        "Municipality mask is EMPTY after rasterization. The shapefile "
        "likely does not overlap the LST raster extent after CRS transform. "
        "Confirm both are in a matching projected CRS and compare the "
        "bounds printed above.")

WETL_MASK = (shp_mask(WETLAND_SHP, REF_TFM, REF_H, REF_W, DATA_CRS)[0]
             if WETLAND_SHP.exists() else np.zeros_like(MUNI_MASK))

for arr, p in [(MUNI_MASK, OUT_MASKS/"muni_mask.tif"),
               (WETL_MASK, OUT_MASKS/"wetl_mask.tif")]:
    with rasterio.open(p, "w", driver="GTiff", dtype="uint8",
                       width=REF_W, height=REF_H, count=1,
                       crs=REF_CRS, transform=REF_TFM,
                       nodata=0, compress="lzw") as d:
        d.write(arr, 1)

# ── Key diagnostic: per-layer valid pixels INSIDE the municipality mask ─────
mflat = MUNI_MASK.ravel() > 0
print(f"\n  Valid pixels INSIDE municipality mask "
      f"(mask size = {mflat.sum():,}):")
per_layer_valid = {}
for name in PRED_NAMES + ["LST"]:
    v = int(np.isfinite(ALIGNED[name].ravel()[mflat]).sum())
    per_layer_valid[name] = v
    pct = 100 * v / max(mflat.sum(), 1)
    flag = "  <-- bottleneck" if pct < 5 else ""
    print(f"    {name:<18} {v:>10,}  ({pct:5.1f} %){flag}")

valid_flat_idx = np.where(mflat)[0]
data_cols = {name: ALIGNED[name].ravel()[valid_flat_idx]
             for name in PRED_NAMES + ["LST"]}
DF_all = pd.DataFrame(data_cols)
all_ok = DF_all.notna().all(axis=1)
DF_all = DF_all[all_ok].reset_index(drop=True)
VALID_FLAT_IDX = valid_flat_idx[all_ok.values]
N_ALL = len(DF_all)
print(f"\n  Valid pixels with ALL layers finite: {N_ALL:,}")

if N_ALL < 50:
    worst = min(per_layer_valid, key=per_layer_valid.get)
    raise RuntimeError(
        f"Too few valid pixels ({N_ALL}). Bottleneck inside mask: "
        f"'{worst}' with only {per_layer_valid[worst]:,} finite pixels "
        f"out of {mflat.sum():,}. "
        f"Check CRS / extent / nodata handling for that raster.")

# ── Subsample for ML training (all pixels retained for raster outputs) ──────
if N_ALL > MAX_PIXELS:
    rng = np.random.default_rng(RANDOM_SEED)
    sub = np.sort(rng.choice(N_ALL, MAX_PIXELS, replace=False))
    DF  = DF_all.iloc[sub].reset_index(drop=True)
    print(f"  Subsampled to: {len(DF):,} pixels for ML training")
else:
    DF = DF_all.copy()
N_OBS = len(DF)

print(f"\n  {'Variable':<22} {'Min':>8} {'Mean':>8} {'Max':>8} {'SD':>8}")
print(f"  {'-'*56}")
for col in ALL_VARS:
    print(f"  {col:<22} {DF[col].min():8.3f} {DF[col].mean():8.3f}"
          f" {DF[col].max():8.3f} {DF[col].std():8.3f}")

DF.to_csv(OUT_TABLES/"T1_pixel_data.csv", index=False)
desc = DF.describe().T.round(4)
desc["CV_pct"] = (desc["std"]/desc["mean"].abs()*100).round(2)
desc.to_csv(OUT_TABLES/"T2_descriptive_stats.csv")

X_arr = DF[PRED_NAMES].values.copy()
y_arr = DF["LST"].values.copy()
X_all = DF_all[PRED_NAMES].values.copy()
y_all = DF_all["LST"].values.copy()

FUZZY_PARAMS = build_fuzzy_params(DF, PRED_NAMES, PRED_DIRECTION)
print(f"\n  Fuzzy parameters:")
for v, p in FUZZY_PARAMS.items():
    print(f"    {v:<22} c={p['center']:.4f} alpha={p['alpha']:.4f}"
          f" [{'incr' if p['increasing'] else 'decr'}]")
print(f"\n  Cell 3 complete ({time.time()-t0:.1f} s)")
