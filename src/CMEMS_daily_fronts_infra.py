#!/usr/bin/env python3
"""Build JUNO thermal fronts from the daily CMEMS files already on QNAP."""
import argparse
import fcntl
import logging
import os
import re
import shutil
import subprocess
import tempfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import cv2
import geopandas as gpd
import matplotlib
import numpy as np
import rioxarray  # registers the .rio accessor
import xarray as xr
from scipy.ndimage import gaussian_filter

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import BOA
import CayulaCornillon_xarray

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ.get("JUNO_DATA_DIR", ROOT / "data"))
QNAP = Path("/mnt/qnap")
RAW = QNAP / "raw-data/models/copernicus/cmems/global-physics/temperature/atlantic"
PUBLIC = QNAP / "products/public/marine/ocean-indicators/thermal-fronts/cmems"
LOG = logging.getLogger("juno.cmems")
FIELDS = ("sst", "Canny", "BOA", "CCA")


def discover(folder, start, end):
    """Only accept daily 00 files with a real calendar date."""
    jobs = []
    for path in folder.iterdir():
        if not re.fullmatch(r"[0-9]{8}00\.nc", path.name) or not path.is_file():
            continue
        try:
            day = datetime.strptime(path.name[:8], "%Y%m%d").date()
        except ValueError:
            LOG.warning("Ignoring invalid date in %s", path)
            continue
        if start <= day and (end is None or day <= end):
            jobs.append((day, path))
    return sorted(jobs)


def select_surface(ds, day, variable):
    if variable not in ds:
        raise ValueError(f"Missing {variable}. Available variables: {list(ds.data_vars)}")
    a = ds[variable]
    rename = {"latitude": "lat", "longitude": "lon", "deptht": "depth", "time_counter": "time"}
    a = a.rename({k: v for k, v in rename.items() if k in a.dims or k in a.coords})
    for key in ("lat", "lon"):
        if key not in a.coords or a[key].dims != (key,):
            raise ValueError(f"Expected a one-dimensional {key} coordinate")
    if "time" in a.coords:
        days = np.atleast_1d(a.time.dt.strftime("%Y-%m-%d").values)
        idx = np.flatnonzero(days == day.isoformat())
        if len(idx) != 1:
            raise ValueError(f"Expected one time on {day}, found dates {days.tolist()}")
        if "time" in a.dims:
            a = a.isel(time=int(idx[0]), drop=True)
    elif "time" in a.dims:
        raise ValueError("Time dimension has no coordinate")
    else:
        LOG.warning("%s has no time coordinate. Using the filename date.", day)
    if "depth" in a.coords:
        depths = np.atleast_1d(a.depth.values).astype(float)
        index = int(np.nanargmin(np.abs(depths)))
        units = str(a.depth.attrs.get("units", "m")).lower()
        if units not in {"m", "meter", "meters", "metre", "metres"} or abs(depths[index]) > 1:
            raise ValueError(f"Expected a surface level within 1 m, found {depths[index]} {units}")
        if "depth" in a.dims:
            a = a.isel(depth=index, drop=True)
    elif "depth" in a.dims:
        if a.sizes["depth"] != 1:
            raise ValueError("Cannot identify the surface without depth coordinates")
        a = a.isel(depth=0, drop=True)
    a = a.reset_coords(drop=True).transpose("lat", "lon")
    if a.lon.max().item() > 180:
        a = a.assign_coords(lon=((a.lon.astype(float) + 180) % 360) - 180)
    for key in ("lat", "lon"):
        if np.any(np.diff(a[key].values) < 0):
            a = a.sortby(key)
        coords = a[key].values.astype(float)
        step = np.diff(coords)
        if (len(coords) < 49 or not np.all(np.isfinite(coords)) or np.any(step <= 0)
                or not np.allclose(step, step.mean(), atol=2e-5, rtol=1e-4)):
            raise ValueError(f"CCA needs a regular grid with at least 49 points along {key}")
    units = str(a.attrs.get("units", "")).lower().replace(" ", "").replace("_", "")
    if units in {"k", "kelvin", "degreekelvin", "degreeskelvin"}:
        a = a - 273.15
    elif units not in {"c", "°c", "degc", "degreec", "degreesc", "degreecelsius",
                       "degreescelsius", "celsius", "degcelsius"}:
        if units:
            raise ValueError(f"Unsupported temperature units: {units}")
        LOG.warning("No units for %s. Assuming Celsius and checking the range.", variable)
    a = a.load()
    sst = a.values
    if not np.isfinite(sst).any() or np.nanmin(sst) < -5 or np.nanmax(sst) > 50:
        raise ValueError("No usable SST or invalid temperature range in Celsius")
    a.attrs = {"units": "C"}
    return a.expand_dims(time=[np.datetime64(day, "ns")]).to_dataset(name="analysed_sst")


def detect(ds):
    """Use JUNO's original detector settings and one-cell coastal exclusion."""
    sst = ds.analysed_sst.values[0]
    lat, lon = ds.lat.values, ds.lon.values
    coast = cv2.dilate(np.isnan(sst).astype("uint8"), np.ones((3, 3), "uint8")).astype(bool)

    def layer(mask):
        return np.where(mask & ~coast, 1.0, np.nan).astype("float32")

    span = np.nanmax(sst) - np.nanmin(sst)
    if span == 0:
        empty = layer(np.zeros_like(coast))
        return sst, empty, empty, empty
    scaled = (sst - np.nanmin(sst)) * (1 / span * 255)
    image = np.flipud(np.nan_to_num(scaled).astype("uint8"))
    edges = cv2.Canny(gaussian_filter(image, sigma=3), 100, 150,
                      apertureSize=5, L2gradient=False)
    canny = layer(np.flipud(edges) == 255)

    gradient = BOA.boa(lon=lon.astype(float), lat=lat.astype(float),
                       ingrid=sst.copy(), nodata=np.nan, direction=False)
    # BOA returns the transposed gradient reversed along its first axis.
    boa = layer(np.flipud(gradient).T >= 0.6)

    try:
        x, y = CayulaCornillon_xarray.CCA_SIED(ds)
    finally:
        plt.close("all")  # CCA creates contour plots on each day
    dx = (float(lon[-1]) - float(lon[0])) / (len(lon) - 1)
    dy = (float(lat[-1]) - float(lat[0])) / (len(lat) - 1)
    cols = np.rint((np.asarray(x) - lon[0]) / dx).astype(int)
    rows = np.rint((lat[-1] - np.asarray(y)) / dy).astype(int)
    if ((cols < 0) | (cols >= len(lon)) | (rows < 0) | (rows >= len(lat))).any():
        raise ValueError("CCA returned a point outside the input grid")
    hits = np.zeros_like(coast)
    hits[rows, cols] = True
    return sst, canny, boa, layer(np.flipud(hits))


def build(ds, day, shapes):
    arrays = detect(ds)
    result = xr.Dataset(
        {name: (("lat", "lon"), arr.astype("float32")) for name, arr in zip(FIELDS, arrays)},
        coords={key: ds[key].values.astype("float32") for key in ("lat", "lon")},
        attrs={"title": f"CMEMS_ {day} Fronts Arrays (Xarrays)"})
    result.sst.attrs.update(units="C", description="Near-surface temperature in degrees Celsius")
    for key in FIELDS[1:]:
        result[key].attrs.update(units="1", description=f"{key} front = 1, otherwise NaN")
    result.lat.attrs["units"] = "degrees_north"
    result.lon.attrs["units"] = "degrees_east"
    result = result.rio.write_crs("EPSG:4326").rio.set_spatial_dims(x_dim="lon", y_dim="lat")
    result = result.rio.clip(shapes, crs="EPSG:4326", all_touched=True)
    if not np.isfinite(result.sst.values).any():
        raise ValueError("No valid ocean temperatures after clipping")
    result = result.expand_dims(time=[(day - date(1970, 1, 1)).days])
    result.time.attrs.update(units="days since 1970-01-01", calendar="gregorian")
    return result


def check_mount(folder):
    """Do not create a local substitute when a QNAP share is disconnected."""
    if not folder.is_relative_to(QNAP):
        return
    parent = folder
    while not parent.exists():
        parent = parent.parent
    mount = subprocess.check_output(
        ["findmnt", "-n", "-o", "TARGET", "-T", str(parent)], text=True).strip()
    if not Path(mount).is_relative_to(QNAP):
        raise RuntimeError(f"No QNAP mount covering {folder} (found {mount})")


def signature(path):
    stat = path.stat()
    return stat.st_ino, stat.st_size, stat.st_mtime_ns


def atomic_write(target, writer):
    """Stage in the destination directory so rename stays on the same filesystem."""
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.",
                                     suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        writer(temp)
        temp.chmod(0o664)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def process(args, day, path, shapes):
    before = signature(path)
    with xr.open_dataset(path, engine="netcdf4") as raw:
        ds = select_surface(raw, day, args.variable)
    if signature(path) != before:
        raise RuntimeError("Input changed during read")
    LOG.info("%s: %s, grid %s, SST %.2f to %.2f C", day, path.name,
             ds.analysed_sst.shape, ds.analysed_sst.min(), ds.analysed_sst.max())
    if args.dry_run:
        # Exercise the actual AOI and source without running the detectors.
        test = ds.analysed_sst.rio.write_crs("EPSG:4326").rio.set_spatial_dims(
            x_dim="lon", y_dim="lat").rio.clip(shapes, crs="EPSG:4326", all_touched=True)
        if not np.isfinite(test.values).any():
            raise ValueError("No usable SST inside the shapefile")
        return
    result = build(ds, day, shapes)
    local = args.local_dir / path.name

    def save(temp):
        result.to_netcdf(temp, engine="netcdf4", format="NETCDF4")
        with xr.open_dataset(temp, engine="netcdf4") as check:
            if check.sizes["time"] != 1 or str(check.time.values[0])[:10] != str(day):
                raise ValueError("Unexpected product date")
            for key in FIELDS:
                if check[key].dims != ("time", "lat", "lon") or not np.array_equal(
                        check[key].values, result[key].values, equal_nan=True):
                    raise ValueError(f"Failed output verification for {key}")
        if signature(path) != before:
            raise RuntimeError("Input was revised during processing. Rerun this date.")

    atomic_write(local, save)
    LOG.info("Saved %s", local)
    if not args.local_only:
        check_mount(args.public_dir)
        public = args.public_dir / path.name
        public.parent.mkdir(parents=True, exist_ok=True)
        atomic_write(public, lambda temp: shutil.copyfile(local, temp))
        LOG.info("Published %s", public)


def run(args):
    check_mount(args.input_dir)
    jobs = discover(args.input_dir, args.start_date, args.end_date)
    if not jobs:
        LOG.error("No daily inputs in %s from %s in the requested range",
                  args.input_dir, args.start_date)
        return 1
    LOG.info("%d daily files selected, %s through %s", len(jobs), jobs[0][0], jobs[-1][0])
    expected = args.start_date
    for day, path in jobs:
        if day > expected:
            LOG.warning("No inputs from %s through %s", expected, day - timedelta(days=1))
        expected = day + timedelta(days=1)
    if args.end_date and expected <= args.end_date:
        LOG.warning("No inputs from %s through %s", expected, args.end_date)
    for folder in [args.local_dir] + ([] if args.local_only else [args.public_dir]):
        if folder.resolve() == args.input_dir.resolve():
            raise ValueError("An output directory cannot be the raw input directory")
    if not args.local_only and args.public_dir.resolve() == args.local_dir.resolve():
        raise ValueError("Choose distinct output directories or use --local-only")
    frame = gpd.read_file(args.shapefile)
    if frame.empty or frame.crs is None or not frame.is_valid.all() or frame.is_empty.any():
        raise ValueError("Expected a non-empty valid study area with a defined CRS")
    shapes = list(frame.to_crs(4326).geometry)
    failures = 0
    for day, path in jobs:
        try:
            process(args, day, path, shapes)
        except (Exception, SystemExit):
            failures += 1
            LOG.exception("Failed %s", path)
    LOG.info("%s: %d succeeded, %d failed", "Dry run" if args.dry_run else "Run",
             len(jobs) - failures, failures)
    return int(failures > 0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=RAW)
    parser.add_argument("--local-dir", type=Path, default=DATA / "CMEMS_daily_fronts_netcdf")
    parser.add_argument("--public-dir", type=Path, default=PUBLIC)
    parser.add_argument("--shapefile", type=Path,
                        default=DATA / "atlantic_shapefile/aoi_atlantic_clip.shp")
    parser.add_argument("--variable", default="thetao")
    parser.add_argument("--start-date", type=date.fromisoformat,
                        default=datetime.now(timezone.utc).date(), help="YYYY-MM-DD (default today UTC)")
    parser.add_argument("--end-date", type=date.fromisoformat, help="Last date inclusive (default all)")
    parser.add_argument("--dry-run", action="store_true", help="Check inputs and clipping without writing")
    parser.add_argument("--local-only", action="store_true", help="Skip public QNAP output")
    args = parser.parse_args()
    if args.end_date and args.end_date < args.start_date:
        parser.error("--end-date must be on or after --start-date")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.dry_run:
            return run(args)
        check_mount(args.local_dir)
        args.local_dir.mkdir(parents=True, exist_ok=True)
        with (args.local_dir / ".cmems.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return run(args)
    except BlockingIOError:
        LOG.error("Another run holds the CMEMS lock")
        return 1
    except Exception:
        LOG.exception("CMEMS run failed")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
