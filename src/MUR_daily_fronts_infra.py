#!/usr/bin/env python3
"""Build JUNO front maps from the regional NASA MUR archive, without downloading.

Place in JUNO/src alongside BOA.py and CayulaCornillon_xarray.py.
The default window is seven calendar days ending at the newest available analysis.
Requires data/atlantic_shapefile/aoi_atlantic_clip.shp or --shapefile OCEAN_POLYGON.
Use --dry-run to inspect the mask, --local-only to test, or --force to rebuild.
"""
import argparse
import fcntl
import filecmp
import hashlib
import logging
import os
import re
import shutil
import subprocess
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import xarray as xr
from scipy.ndimage import binary_erosion, distance_transform_edt, gaussian_filter, label

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import BOA
import CayulaCornillon_xarray as cca

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("JUNO_DATA_DIR", ROOT / "data"))
QNAP = Path("/mnt/qnap")
RAW = QNAP / "raw-data/eo/nasa/mur/temperature/portugal"
PUBLIC = QNAP / "products/public/marine/ocean-indicators/thermal-fronts/mur"
LAT = np.linspace(35, 45, 1001)
LON = np.linspace(-19, -5, 1401)
FIELDS = ("sst", "Canny", "BOA", "CCA")
LOG = logging.getLogger("juno.mur")
DAY = timedelta(days=1)


def check_mount(folder):
    """Allow systemd autofs with a live network mount, never a placeholder alone."""
    if not folder.is_relative_to(QNAP):
        return
    anchor = folder
    while True:
        try:
            anchor.stat()
            break
        except FileNotFoundError:
            anchor = anchor.parent
    info = subprocess.check_output(
        ["findmnt", "-rn", "-T", str(anchor), "-o", "TARGET,FSTYPE"], text=True)
    active = False
    for row in info.splitlines():
        target, kind = row.split()
        if kind == "autofs":
            continue
        if (kind not in {"nfs", "nfs4", "cifs", "smb3"}
                or not Path(target).is_relative_to(QNAP) or not anchor.is_relative_to(target)):
            raise RuntimeError(f"Unexpected filesystem for {folder}: {row}")
        active = True
    if not active:
        raise RuntimeError(f"No active network share for {folder}")


def discover(args):
    today = datetime.now(timezone.utc).date()
    files = {}
    for p in args.input_dir.iterdir():
        if not re.fullmatch(r"[0-9]{8}00\.nc", p.name) or not p.is_file():
            continue
        try:
            day = datetime.strptime(p.name[:8], "%Y%m%d").date()
        except ValueError:
            LOG.warning("Ignoring invalid filename %s", p.name)
            continue
        if day <= today:
            files[day] = p
    if not files:
        raise FileNotFoundError(f"No daily MUR inputs in {args.input_dir}")
    end = args.end_date or max(files)
    start = args.start_date or end - (args.lookback_days - 1) * DAY
    if not args.end_date and (today - end).days > 4:
        LOG.warning("Newest MUR input is %s. Check mur-downloader.service.", end)
    jobs = sorted((day, p) for day, p in files.items() if start <= day <= end)
    if not jobs:
        raise FileNotFoundError(f"No MUR inputs between {start} and {end}")
    expected = start
    for day, _ in jobs:
        if expected < day:
            LOG.warning("Missing SST from %s through %s", expected, day - DAY)
        expected = day + DAY
    if expected <= end:
        LOG.warning("Missing SST from %s through %s", expected, end)
    LOG.info("%d daily files selected, %s through %s", len(jobs), jobs[0][0], jobs[-1][0])
    return jobs


def read_day(path, day, ocean):
    """Check the regional downloader's date, time, units and native grid."""
    with xr.open_dataset(path, engine="netcdf4") as raw:
        a = raw.analysed_sst.rename({"latitude": "lat", "longitude": "lon"})
        a = a.transpose("time", "lat", "lon")
        if a.shape != (1, LAT.size, LON.size):
            raise ValueError(f"Unexpected MUR dimensions {a.shape}")
        if a.time.values[0] != np.datetime64(f"{day}T09:00:00"):
            raise ValueError(f"Expected {day} 09 UTC, found {a.time.values[0]}")
        for key, expected in (("lat", LAT), ("lon", LON)):
            if a[key].dims != (key,) or not np.allclose(a[key].values, expected, rtol=0, atol=1e-5):
                raise ValueError(f"Unexpected MUR {key} grid")
        units = str(a.attrs.get("units", "")).lower().replace("_", "").replace(" ", "")
        if units not in {"degreec", "degreesc", "degreecelsius", "degreescelsius",
                         "degc", "degcelsius", "c", "°c", "celsius"}:
            raise ValueError(f"Expected the downloader's Celsius SST, found {units!r}")
        ds = a.load().to_dataset(name="analysed_sst")
        for key in ("source", "granule_id", "cmr_updated"):
            if key in raw.attrs:
                ds.attrs[key] = raw.attrs[key]
    # Work in memory. A finite temperature can belong to a lake or river.
    sst = ds.analysed_sst.values[0]
    finite = np.isfinite(sst)
    valid = atlantic_component(ocean & finite)
    sst[~valid] = np.nan
    if np.nanmin(sst) < -5 or np.nanmax(sst) > 50:
        raise ValueError("Ocean temperatures outside -5 to 50 C")
    LOG.info("%s: %d ocean SST cells, %d finite cells excluded, %.2f to %.2f C",
             path.name, valid.sum(), (finite & ~valid).sum(), np.nanmin(sst), np.nanmax(sst))
    return ds


def atlantic_component(water):
    """Keep the main ocean body. Diagonal contact alone does not connect a lake."""
    components, n = label(water)  # 4-neighbour connectivity
    if n == 0:
        raise ValueError("No valid SST in the Atlantic polygon")
    # Identify the open Atlantic using the offshore portion of this fixed MUR grid.
    offshore = components[:, LON <= -12]
    counts = np.bincount(offshore.ravel(), minlength=n + 1)
    if not counts[1:].any():
        raise ValueError("No offshore Atlantic coverage west of 12 W. Check the ocean polygon.")
    return components == (1 + counts[1:].argmax())


def ocean_mask(shapefile):
    """Rasterize JUNO's open-ocean polygon at the native MUR cell centres."""
    import geopandas as gpd
    from rasterio.features import geometry_mask
    from rasterio.transform import from_origin

    if not shapefile.is_file():
        raise FileNotFoundError(
            f"Missing open-ocean mask {shapefile}. Supply JUNO's .shp, .shx, .dbf and .prj "
            "or use --shapefile PATH. Refusing unmasked processing.")
    area = gpd.read_file(shapefile)
    if (area.empty or area.crs is None or not area.is_valid.all() or area.is_empty.any()
            or not area.geom_type.isin(["Polygon", "MultiPolygon"]).all()):
        raise ValueError("Expected valid open-ocean polygons with a defined CRS")
    # The first MUR row is the southernmost row. Rasterio starts in the north.
    mask = geometry_mask(area.to_crs(4326).geometry, out_shape=(LAT.size, LON.size),
                         transform=from_origin(-19.005, 45.005, 0.01, 0.01),
                         all_touched=False, invert=True)
    mask = atlantic_component(np.flipud(mask))
    # Reject a bounding box or a land polygon covering inland Iberia.
    if mask[np.abs(LAT - 40).argmin(), np.abs(LON + 6.5).argmin()]:
        raise ValueError("Mask includes inland Iberia at 40 N, 6.5 W. Supply an ocean polygon.")
    LOG.info("Ocean mask %s: %d of %d grid cells", shapefile, mask.sum(), mask.size)
    return mask


def front_domain(valid):
    """Exclude the first ocean cell beside land or missing data, as in JUNO CMEMS."""
    return binary_erosion(valid, structure=np.ones((3, 3), dtype=bool), border_value=1)


def detect(ds):
    """The input SST has already been limited to connected Atlantic water."""
    sst = ds.analysed_sst.values[0]
    valid = np.isfinite(sst)
    low, high = np.nanmin(sst), np.nanmax(sst)
    if high == low:
        return [np.zeros(sst.shape, dtype=bool) for _ in range(3)]

    # Avoid introducing a false step to zero at the coastline. Only the temporary
    # OpenCV image is extended using the nearest valid ocean value. No inland SST
    # participates, and the extension is never saved or passed to BOA or CCA.
    scaled = (sst - low) * (1 / (high - low) * 255)
    if not valid.all():
        nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
        scaled[~valid] = scaled[tuple(nearest[:, ~valid])]
    image = np.flipud(scaled.astype("uint8"))
    edges = cv2.Canny(gaussian_filter(image, sigma=5), 120, 220,
                      apertureSize=5, L2gradient=False)
    canny = np.flipud(edges) == 255

    gradient = BOA.boa(lon=ds.lon.values.astype(float), lat=ds.lat.values.astype(float),
                       ingrid=sst.copy(), nodata=np.nan, direction=False)
    boa = np.flipud(gradient).T >= 0.05

    try:
        x, y = cca.CCA_SIED(ds)
    finally:
        plt.close("all")
    # Map from the same northwest origin as the original JUNO implementation.
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    if x.size != y.size or not (np.isfinite(x).all() and np.isfinite(y).all()):
        raise ValueError("Invalid CCA coordinates")
    cols = np.rint((19 + x) / 0.01).astype(int)
    rows = np.rint((45 - y) / 0.01).astype(int)
    if ((cols < 0) | (cols >= LON.size) | (rows < 0) | (rows >= LAT.size)).any():
        raise ValueError("CCA point outside the MUR grid")
    hits = np.zeros(sst.shape, dtype=bool)
    hits[rows, cols] = True
    return canny, boa, np.flipud(hits)


def processing_key(ocean):
    # Rebuild if the implementation or ocean mask changes.
    key = hashlib.sha256()
    for path in (__file__, BOA.__file__, cca.__file__):
        key.update(Path(path).read_bytes())
    key.update(ocean.tobytes())
    return key


def product_key(ds, day, base):
    # The downloader can replace a file with identical SST but a new download time.
    key = base.copy()
    key.update(day.isoformat().encode())
    for name in ("lat", "lon", "analysed_sst"):
        key.update(ds[name].values.astype("<f8", copy=False).tobytes())
    return key.hexdigest()


def build(ds, day, allowed, key):
    sst = ds.analysed_sst.values[0].astype("f4")
    layers = [np.where(allowed & hits, 1, np.nan).astype("f4") for hits in detect(ds)]
    arrays = [sst, *layers]
    product = xr.Dataset(
        {name: (("lat", "lon"), arr) for name, arr in zip(FIELDS, arrays)},
        coords={"lat": LAT.astype("f4"), "lon": LON.astype("f4")},
        attrs={**ds.attrs, "title": f"MUR {day:%Y%m%d} Fronts Arrays (Xarrays)",
               "analysis_time": f"{day}T09:00:00Z", "processing_key": key,
               "canny_ocean_mask": "yes",
               "ocean_mask": "Atlantic polygon and connected valid SST, 4-neighbour",
               "front_exclusion": "One cell bordering masked or missing SST"})
    product.lat.attrs["units"] = "degrees_north"
    product.lon.attrs["units"] = "degrees_east"
    product.sst.attrs.update(units="C", description="Sea surface temperature in Celsius")
    for name in FIELDS[1:]:
        product[name].attrs.update(units="1", description=f"{name} front = 1, otherwise NaN")
    return product


def matches(path, key, valid, allowed, expected=None):
    if not path.is_file():
        return False
    try:
        with xr.open_dataset(path, engine="netcdf4") as ds:
            if ds.attrs.get("processing_key") != key:
                return False
            for name, axis in (("lat", LAT), ("lon", LON)):
                if not np.array_equal(ds[name].values, axis.astype("f4")):
                    return False
            for name in FIELDS:
                if ds[name].dims != ("lat", "lon"):
                    return False
                values = ds[name].values
                if expected is not None and not np.array_equal(
                        values, expected[name].values, equal_nan=True):
                    return False
                if not np.isnan(values[~(valid if name == "sst" else allowed)]).all():
                    LOG.warning("%s contains %s outside its ocean mask", path, name)
                    return False
                if name == "sst":
                    if not np.isfinite(values[valid]).all() or np.nanmin(values) < -5 or np.nanmax(values) > 50:
                        return False
                elif not np.all(np.isnan(values) | (values == 1)):
                    return False
        return True
    except (OSError, ValueError, RuntimeError, KeyError) as exc:
        LOG.warning("Unreadable product %s: %s", path, exc)
        return False


def signature(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def atomic_save(target, writer, raw, before):
    """Replace a product only after the new NetCDF or copy passes verification."""
    check_mount(target.parent)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.",
                                     suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        writer(temp)
        temp.chmod(0o664)
        if signature(raw) != before:
            raise RuntimeError(f"SST changed during processing. Rerun {raw.name}.")
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def process(args, day, path, ocean, base):
    before = signature(path)
    ds = read_day(path, day, ocean)
    if signature(path) != before:
        raise RuntimeError("Input changed during read")
    valid = ocean & np.isfinite(ds.analysed_sst.values[0])
    allowed = front_domain(valid)
    key = product_key(ds, day, base)
    local = args.local_dir / path.name
    public = args.public_dir / path.name
    current = not args.force and matches(local, key, valid, allowed)
    if args.dry_run:
        LOG.info("%s: %s", day, "local product current" if current else "would compute fronts")
        return
    if not current:
        LOG.info("%s: running Canny, BOA and CCA", day)
        product = build(ds, day, allowed, key)

        def save(temp):
            encoding = {k: {"zlib": True, "complevel": 3, "fletcher32": True} for k in FIELDS}
            product.to_netcdf(temp, engine="netcdf4", format="NETCDF4", encoding=encoding)
            if not matches(temp, key, valid, allowed, product):
                raise ValueError("Local NetCDF verification failed")

        atomic_save(local, save, path, before)
        LOG.info("Saved %s (verified ocean mask for SST, Canny, BOA and CCA)", local)
    else:
        LOG.info("%s: reusing verified local product", day)
    if args.local_only:
        return
    check_mount(args.public_dir)
    if public.is_file() and filecmp.cmp(local, public, shallow=False):
        LOG.info("%s: public copy current", day)
        return

    def publish(temp):
        shutil.copyfile(local, temp)
        if not filecmp.cmp(local, temp, shallow=False):
            raise IOError("QNAP verification failed")

    atomic_save(public, publish, path, before)
    LOG.info("Published %s", public)


def run(args, jobs):
    ocean = ocean_mask(args.shapefile)
    base = processing_key(ocean)
    failures = 0
    for day, path in jobs:
        try:
            process(args, day, path, ocean, base)
        except (Exception, SystemExit):
            failures += 1
            LOG.exception("Failed %s", path)
    LOG.info("%s: %d succeeded, %d failed", "Dry run" if args.dry_run else "Run",
             len(jobs) - failures, failures)
    return int(failures > 0)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=RAW)
    parser.add_argument("--local-dir", type=Path, default=DATA / "MUR_daily_fronts_netcdf")
    parser.add_argument("--public-dir", type=Path, default=PUBLIC)
    parser.add_argument("--lookback-days", type=int, default=7,
                        help="Days ending at latest available SST or --end-date (default 7)")
    parser.add_argument("--start-date", type=date.fromisoformat, help="Override window start, YYYY-MM-DD")
    parser.add_argument("--end-date", type=date.fromisoformat, help="Inclusive end, YYYY-MM-DD")
    parser.add_argument("--shapefile", type=Path, default=DATA / "atlantic_shapefile/aoi_atlantic_clip.shp",
                        help="Open-ocean polygon for SST and all three detectors")
    parser.add_argument("--dry-run", action="store_true", help="Inspect inputs without detecting or writing")
    parser.add_argument("--local-only", action="store_true", help="Skip public QNAP output")
    parser.add_argument("--force", action="store_true", help="Recompute even if the local product is current")
    args = parser.parse_args(argv)
    if args.lookback_days < 1:
        parser.error("--lookback-days must be positive")
    if args.start_date and args.end_date and args.end_date < args.start_date:
        parser.error("--end-date must be on or after --start-date")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        args.input_dir = args.input_dir.absolute()
        args.local_dir = args.local_dir.absolute()
        args.public_dir = args.public_dir.absolute()
        check_mount(args.input_dir)
        jobs = discover(args)
        paths = [args.input_dir, args.local_dir]
        if not args.local_only:
            paths.append(args.public_dir)
        if len({p.resolve() for p in paths}) != len(paths):
            raise ValueError("Raw, local and public directories must be distinct")
        if args.dry_run:
            return run(args, jobs)
        check_mount(args.local_dir)
        args.local_dir.mkdir(parents=True, exist_ok=True)
        with (args.local_dir / ".mur.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run(args, jobs)
    except BlockingIOError:
        LOG.error("Another run holds the MUR lock")
        return 1
    except Exception:
        LOG.exception("MUR run failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
