#!/usr/bin/env python3
"""JUNO AVISO trajectory download, daily eddy maps and atomic QNAP publication.

Save this file in JUNO/src. Run once with --configure to test the AVISO
login and save it in ~/.config/juno/aviso.json (private plaintext, mode 0600).
Then run without arguments to fill gaps in data/AVISO_netcdf and publish to QNAP.
An empty archive starts at the latest date shared by both trajectory files.
"""
import argparse
import datetime as dt
import fcntl
import filecmp
import getpass
import json
import logging
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import netCDF4 as nc
import numpy as np
import requests
from shapely.geometry import Polygon

plt.rcParams.update({"figure.figsize": (12, 10), "figure.autolayout": True, "figure.dpi": 100})
LOG = logging.getLogger("juno.eddies")
DATA = Path(os.environ.get("JUNO_DATA_DIR") or Path(__file__).resolve().parents[1] / "data")
CONFIG = Path.home() / ".config" / "juno" / "aviso.json"
PUBLIC = Path("/mnt/qnap/products/public/marine/ocean-indicators/eddies")
BASE = "https://tds-odatis.aviso.altimetry.fr/thredds"
COLLECTION = "dataset-duacs-nrt-value-added-eddy-trajectory"
CATALOG = f"{BASE}/catalog/{COLLECTION}/catalog.xml"
REMOTE = re.compile(r"[A-Za-z0-9._-]+_(cyclonic|anticyclonic)_(\d{8})_(\d{8})\.nc", re.I)
KINDS = ("cyclonic", "anticyclonic")
FIELDS = ("cyc_shape", "cyc_centr", "anticyc_shape", "anticyc_centr")
DAY = dt.timedelta(days=1)


def check_login_file(config, info):
    """Validate the open file. Only a system service's own credential may use ACLs."""
    if not stat.S_ISREG(info.st_mode):
        raise PermissionError(f"Expected a regular login file at {config}")
    uid = os.geteuid()
    mode = stat.S_IMODE(info.st_mode)
    if info.st_uid == uid and not mode & 0o077:
        return

    # LoadCredential can grant the service read access via a named ACL.
    # The file can remain root-owned and the ACL mask appears as group read.
    directory = os.environ.get("CREDENTIALS_DIRECTORY")
    path = Path(config)
    if (directory and path == Path(directory) / "aviso.json"
            and path.parent.parent == Path("/run/credentials")
            and path.parent.name.endswith(".service")
            and path.resolve(strict=True) == path
            and info.st_uid in (0, uid) and mode in (0o400, 0o440, 0o600, 0o640)):
        return
    raise PermissionError(
        f"Unexpected AVISO credential permissions at {path} "
        f"(owner UID {info.st_uid}, mode {mode:04o}, process UID {uid}). "
        "Personal login files must be private and owned by the current user."
    )


def credentials(config, configure=False):
    """Read a private login or systemd credential, or prompt during configuration."""
    if configure:
        if not sys.stdin.isatty():
            raise ValueError("--configure requires an interactive terminal")
        user = getpass.getpass("AVISO username (hidden): ").strip()
        password = getpass.getpass("AVISO password (hidden): ")
    else:
        try:
            fd = os.open(config, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except FileNotFoundError:
            raise RuntimeError(f"No login at {config}. Run with --configure first.") from None
        with os.fdopen(fd, encoding="utf-8") as handle:
            check_login_file(config, os.fstat(handle.fileno()))
            try:
                values = json.load(handle)
                user, password = values["EDDIES_USER"], values["EDDIES_PASS"]
                if not isinstance(user, str) or not isinstance(password, str):
                    raise ValueError
            except (TypeError, KeyError, ValueError):
                raise ValueError(f"Invalid AVISO config at {config}. Run --configure again.") from None
    if not user or ":" in user or not password:
        raise ValueError("Invalid AVISO username or empty password")
    try:
        user.encode("latin-1")
        password.encode("latin-1")
    except UnicodeEncodeError:
        raise ValueError("AVISO Basic authentication requires Latin-1 credentials") from None
    return user, password


def save_login(config, auth):
    """Atomically replace only the AVISO login after a successful access test."""
    config.parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    if config.is_symlink() or (config.exists() and not config.is_file()):
        raise ValueError(f"Expected a regular config file at {config}")
    if config.exists():
        try:
            old = json.loads(config.read_text(encoding="utf-8"))
            if not isinstance(old, dict) or set(old) != {"EDDIES_USER", "EDDIES_PASS"}:
                raise ValueError
        except ValueError:
            raise ValueError(f"Refusing to overwrite an unrelated file at {config}") from None
    fd, name = tempfile.mkstemp(dir=config.parent, prefix=".aviso-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            os.fchmod(handle.fileno(), 0o600)
            json.dump({"EDDIES_USER": auth[0], "EDDIES_PASS": auth[1]}, handle)
            handle.write("\n")
        os.replace(name, config)
    finally:
        Path(name).unlink(missing_ok=True)
    LOG.info("Saved private AVISO login to %s (mode 600)", config)


def check_response(response, partial=False):
    if response.status_code in (401, 403):
        raise RuntimeError("AVISO denied access. Check credentials and dataset subscription.")
    if response.status_code not in ((200, 206) if partial else (200,)):
        raise RuntimeError(f"AVISO returned HTTP {response.status_code}. Check the THREDDS endpoint.")
    if "html" in response.headers.get("Content-Type", "").lower():
        raise RuntimeError("AVISO returned HTML. Check authentication and dataset permissions.")


def catalogue(session):
    with session.get(CATALOG, timeout=(20, 90), allow_redirects=False) as response:
        check_response(response)
        root = ET.fromstring(response.content)
    selected = {}
    for entry in root.iter():
        if entry.tag.split("}")[-1] != "dataset":
            continue
        name = entry.get("name", "").strip()
        match = REMOTE.fullmatch(name)
        if not match:
            continue
        kind, first, last = match.groups()
        start, end = dt.date.fromisoformat(first), dt.date.fromisoformat(last)
        if start > end:
            raise ValueError("Invalid AVISO catalogue date range")
        kind = kind.lower()
        record = (end, start, name)
        if kind not in selected or record > selected[kind]:
            selected[kind] = record
    if not all(k in selected for k in KINDS):
        raise ValueError("Expected cyclonic and anticyclonic trajectory files in AVISO catalogue")
    pair = [selected[k] for k in KINDS]
    start, end = max(r[1] for r in pair), min(r[0] for r in pair)
    if start > end:
        raise ValueError("AVISO trajectories have no common coverage")
    names = [r[2] for r in pair]
    for name in names:
        LOG.info("AVISO %s", name)
    LOG.info("Common trajectory coverage: %s to %s", start, end)
    return names, start, end


def transfer(session, name, target=None):
    """Probe only the header, or stream a full file into a private work directory."""
    if not REMOTE.fullmatch(name):
        raise ValueError("Invalid source filename")
    probe = target is None
    headers = {"Accept-Encoding": "identity"}
    if probe:
        headers["Range"] = "bytes=0-7"
    url = f"{BASE}/fileServer/{COLLECTION}/{name}"
    with session.get(url, headers=headers, stream=True, allow_redirects=False,
                     timeout=(30, 600)) as response:
        check_response(response, partial=probe)
        first = response.raw.read(8)
        if not (first.startswith(b"CDF") or first == b"\x89HDF\r\n\x1a\n"):
            raise ValueError("Invalid AVISO NetCDF header. Check login and dataset access.")
        if probe:
            return
        size = int(response.headers.get("Content-Length", 0))
        if size and shutil.disk_usage(target.parent).free < size + 64 * 1024**2:
            raise OSError("Insufficient local free space for AVISO trajectory file")
        with target.open("xb") as out:
            out.write(first)
            for block in response.iter_content(chunk_size=1024**2):
                out.write(block)
        if size and target.stat().st_size != size:
            raise OSError("Incomplete AVISO transfer")
        LOG.info("Downloaded %s (%d bytes)", name, target.stat().st_size)


def numeric(var, region):
    return np.ma.asarray(var[region], dtype="f8").filled(np.nan)


def region_records(path, start, end):
    """Read each global file in bounded blocks, retaining only regional contours.

    The legacy filter is 35 < latitude < 45 and 330 < longitude < 360.
    Store observations in date buckets instead of creating intermediate NetCDFs.
    """
    days = {}
    with nc.Dataset(path) as ds:
        t, lat, lon, track, xs, ys = (ds.variables[k] for k in (
            "time", "latitude", "longitude", "track",
            "effective_contour_longitude", "effective_contour_latitude"))
        if (t.ndim != 1 or any(v.dimensions != t.dimensions for v in (lat, lon, track))
                or xs.ndim != 2 or xs.dimensions != ys.dimensions or t.dimensions[0] not in xs.dimensions):
            raise ValueError("Unexpected AVISO observation dimensions")
        calendar = getattr(t, "calendar", "standard")
        bounds = [dt.datetime.combine(d, dt.time.min) for d in (start, end + DAY)]
        low, high = nc.date2num(bounds, t.units, calendar=calendar)
        seen = set()
        for i in range(0, t.size, 32768):
            block = slice(i, i + 32768)
            times = numeric(t, block)
            use = (times >= low) & (times < high)
            if not use.any():
                continue
            # Check global day coverage separately from regional absence of eddies.
            for stamp in nc.num2date(np.unique(times[use]), t.units, calendar=calendar):
                seen.add(dt.date(stamp.year, stamp.month, stamp.day))
            y = numeric(lat, block)
            x = numeric(lon, block)
            x[x > 180] -= 360
            idx = np.flatnonzero(use & (y > 35) & (y < 45) & (x > -30) & (x < 0))
            if not idx.size:
                continue
            ids = np.ma.asarray(track[block])[idx]
            if np.ma.is_masked(ids):
                raise ValueError("Missing regional track ID")
            def contours(var):
                if var.dimensions[0] == t.dimensions[0]:
                    return numeric(var, block)[idx]
                return numeric(var, (slice(None), block)).T[idx]
            xx, yy = contours(xs), contours(ys)
            xx[xx > 180] -= 360
            stamps = nc.num2date(times[idx], t.units, calendar=calendar)
            for pos, stamp in enumerate(stamps):
                d = dt.date(stamp.year, stamp.month, stamp.day)
                valid = np.isfinite(xx[pos]) & np.isfinite(yy[pos])
                px, py = xx[pos, valid], yy[pos, valid]
                if px.size < 3:
                    raise ValueError(f"Invalid contour for track {ids[pos]} on {d}")
                centre = Polygon(zip(px, py)).centroid
                if centre.is_empty or not np.isfinite([centre.x, centre.y]).all():
                    raise ValueError(f"Invalid centroid on {d}")
                record = (times[idx[pos]], int(ids[pos]), px, py, centre.x, centre.y)
                days.setdefault(d, []).append(record)
    LOG.info("%s: %d regional observations", path.name, sum(map(len, days.values())))
    return days, seen


def tracking(source, day, first):
    """Most recent outline per track plus all centroids in the inclusive window."""
    records, seen = source
    groups = {}
    for offset in range(7, -1, -1):
        d = day - offset * DAY
        if d < first:
            continue
        if d not in seen:
            raise ValueError(f"Missing global observations on {d}. Refusing a partial map.")
        for row in records.get(d, ()):
            groups.setdefault(row[1], []).append(row)
    lons, lats, cx, cy = [], [], [], []
    for track in sorted(groups):
        rows = sorted(groups[track], key=lambda r: r[0], reverse=True)
        lons.append(rows[0][2])
        lats.append(rows[0][3])
        for row in rows:
            cx.append(row[4])
            cy.append(row[5])
    return lons, lats, cx, cy


def _figure_to_binary_array(fig):
    """Convert a rendered Matplotlib figure to the existing 1/NaN mask."""
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())

    # Any non-white rendered pixel represents an eddy line or centroid.
    rendered_feature = np.any(rgba[:, :, :3] < 255, axis=2)
    result = np.full(rendered_feature.shape, np.nan, dtype=np.float32)
    result[rendered_feature] = 1.0

    # Preserve the orientation used by the former PNG/OpenCV workflow.
    return np.flipud(result)


def _new_eddy_figure():
    """Create a figure with the same size and geographic limits as before."""
    fig, axis = plt.subplots(figsize=(12, 10))
    axis.set_xlim(-20, -4)
    axis.set_ylim(33, 46)
    axis.axis("off")
    return fig, axis


def eddies_arrays(*tracks):
    """Render the original four masks in memory, without intermediate PNGs."""
    arrays = []
    for offset, colour in ((0, "green"), (4, "red")):
        lons, lats, cx, cy = tracks[offset:offset+4]
        fig, axis = _new_eddy_figure()
        for x, y in zip(lons, lats):
            axis.plot(x, y, color=colour)
        arrays.append(_figure_to_binary_array(fig))
        plt.close(fig)
        fig, axis = _new_eddy_figure()
        for x, y in zip(cx, cy):
            axis.scatter(x, y, marker=".", color="m", linewidths=0.1)
        arrays.append(_figure_to_binary_array(fig))
        plt.close(fig)
    return tuple(arrays)


def filename(day):
    return f"eddies_{day:%Y%m%d}.nc"


def create_product(path, day, arrays, names):
    height, width = arrays[0].shape
    with nc.Dataset(path, "w", format="NETCDF4") as ds:
        ds.title = f"Eddies Netcdf {day:%Y%m%d}"
        ds.product_date = day.isoformat()
        ds.source = "AVISO " + " ".join(names)
        for key, size, a, b, units in (("lat", height, 33, 46, "degrees_north"),
                                      ("lon", width, -20, -4, "degrees_east")):
            ds.createDimension(key, size)
            axis = ds.createVariable(key, "f4", (key,))
            axis.units = units
            axis[:] = np.linspace(a, b, size)
        for key, data in zip(FIELDS, arrays):
            v = ds.createVariable(key, "i1", ("lat", "lon"), fill_value=np.int8(-127),
                                  zlib=True, complevel=3, fletcher32=True)
            v.units = "1"
            kind = "anticyclonic" if key.startswith("anti") else "cyclonic"
            feature = "latest outline per track" if key.endswith("shape") else "centroids from D-7 through D"
            v.description = f"{kind} eddies, {feature}"
            v[:] = np.where(np.isfinite(data), 1, -127).astype("i1")


def valid_product(path, day, expected=None):
    if not path.is_file():
        return False
    try:
        with nc.Dataset(path) as ds:
            if getattr(ds, "product_date", day.isoformat()) != day.isoformat():
                return False
            for key, a, b in (("lat", 33, 46), ("lon", -20, -4)):
                axis = numeric(ds.variables[key], slice(None))
                if axis.size < 2 or not np.allclose(axis, np.linspace(a, b, axis.size)):
                    return False
            for i, key in enumerate(FIELDS):
                var = ds.variables[key]
                if var.dimensions != ("lat", "lon"):
                    return False
                arr = numeric(var, slice(None))
                if not np.all(np.isnan(arr) | (arr == 1)):
                    return False
                if expected is not None and not np.array_equal(arr, expected[i], equal_nan=True):
                    return False
        return True
    except (OSError, RuntimeError, ValueError, KeyError, IndexError):
        return False


def check_mount(folder):
    """Support the stacked autofs and NFS mounts on gen-prod."""
    if not folder.is_relative_to("/mnt/qnap"):
        return
    anchor = folder
    while not anchor.exists():
        anchor = anchor.parent
    info = subprocess.check_output(
        ["findmnt", "-rn", "-T", str(anchor), "-o", "TARGET,FSTYPE"], text=True)
    found = False
    for line in info.splitlines():
        target, kind = line.split()
        if kind == "autofs":
            continue
        if (kind not in {"nfs", "nfs4", "cifs", "smb3"} or
                not Path(target).is_relative_to("/mnt/qnap") or not anchor.is_relative_to(target)):
            raise OSError(f"Unexpected filesystem for {folder}: {line}")
        found = True
    if not found:
        raise OSError(f"No active network share for {folder}")


def atomic(target, write):
    check_mount(target.parent)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=f".{target.name}.",
                                     suffix=".tmp", delete=False) as handle:
        temp = Path(handle.name)
    try:
        write(temp)
        temp.chmod(0o664)
        check_mount(target.parent)
        temp.replace(target)
    finally:
        temp.unlink(missing_ok=True)


def signature(path):
    try:
        stat = path.stat()
        return [stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]
    except FileNotFoundError:
        return None


def sync_copy(local, public):
    if public.is_file() and filecmp.cmp(local, public, shallow=False):
        return
    def copy(temp):
        shutil.copyfile(local, temp)
        if not filecmp.cmp(local, temp, shallow=False):
            raise OSError("QNAP verification failed")
    atomic(public, copy)
    LOG.info("Published %s", public)


def scan(folder):
    existing = {}
    if folder.exists():
        for path in folder.glob("eddies_????????.nc"):
            match = re.fullmatch(r"eddies_(\d{8})\.nc", path.name)
            if match and path.is_file():
                try:
                    existing[dt.date.fromisoformat(match[1])] = path
                except ValueError:
                    LOG.warning("Skipping invalid date in %s", path)
    return existing


def check_storage(args):
    targets = [args.local_dir, args.work_dir]
    if not args.local_only:
        targets.append(args.public_dir)
    for folder in targets:
        check_mount(folder)
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=folder, prefix=".eddy-test-") as test:
            probe = Path(test) / "probe"
            probe.write_bytes(b"test")
            probe.chmod(0o664)
            probe.replace(probe.with_suffix(".done"))
        LOG.info("Storage test passed for %s", folder)


def run(args, session):
    existing = scan(args.local_dir)
    if args.publish_only:
        if not existing:
            raise ValueError("No local eddy products to publish")
        first, end = args.start_date or min(existing), args.end_date or max(existing)
        if not any(first <= d <= end for d in existing):
            raise ValueError("No local product exists in the requested date range")
    else:
        names, start, latest = catalogue(session)
        first = args.start_date or min(existing, default=args.end_date or latest)
        end = args.end_date or latest
        if end > latest:
            raise ValueError(f"Requested end is after the latest shared AVISO date {latest}")
    if first > end:
        raise ValueError(f"No common dates between {first} and {end}. Check the archive and catalogue.")
    LOG.info("Selected %s to %s", first, end)
    state = args.local_dir / ".eddies-verified.json"
    try:
        cache = json.loads(state.read_text())
        if not isinstance(cache, dict):
            cache = {}
    except (FileNotFoundError, ValueError):
        cache = {}
    failures = 0
    pending = []
    to_publish = 0
    can_publish = not args.local_only
    if can_publish:
        try:
            check_mount(args.public_dir)
        except (OSError, subprocess.SubprocessError) as exc:
            LOG.error("Public storage unavailable: %s. Local generation can continue.", exc)
            can_publish = False
            failures += 1

    def remember(day, local, previous):
        nonlocal failures, to_publish
        stamp = signature(local)
        public_stamp = None
        if can_publish:
            public = args.public_dir / local.name
            try:
                public_stamp = signature(public)
                if (args.force or not public_stamp or previous != [stamp, public_stamp]):
                    to_publish += 1
                    if not args.dry_run:
                        sync_copy(local, public)
                        public_stamp = signature(public)
                        if public_stamp is None:
                            raise OSError("No public file after copy")
            except (OSError, subprocess.SubprocessError) as exc:
                LOG.error("Publish failed for %s: %s. Local product retained.", day, exc)
                public_stamp = None
                failures += 1
        cache[local.name] = [stamp, public_stamp]

    for i in range((end - first).days + 1):
        day = first + i * DAY
        local = existing.get(day)
        previous = cache.get(filename(day))
        if local is not None:
            checked = (isinstance(previous, list) and len(previous) == 2 and
                       previous[0] is not None and previous[0] == signature(local))
            reuse = args.publish_only or not args.force
            if reuse and ((checked and not args.force) or valid_product(local, day)):
                remember(day, local, previous)
                continue
        if args.publish_only:
            if local is not None:
                LOG.error("Invalid local NetCDF %s", local)
                failures += 1
            continue
        if day < start:
            LOG.error("Missing %s precedes the AVISO file coverage. Restore from the old archive.", day)
            failures += 1
            continue
        pending.append(day)

    LOG.info("%d dates need processing, %d existing copies need checking", len(pending), to_publish)
    if args.dry_run:
        if pending:
            LOG.info("First and last missing dates: %s and %s", pending[0], pending[-1])
        return int(bool(failures))
    if pending:
        session.auth = credentials(args.config)
        check_mount(args.work_dir)
        args.work_dir.mkdir(parents=True, exist_ok=True)
        sources = []
        with tempfile.TemporaryDirectory(dir=args.work_dir, prefix="aviso-") as tmp:
            for name in names:
                target = Path(tmp) / name
                LOG.info("Downloading %s", name)
                transfer(session, name, target)
                sources.append(region_records(target, max(start, pending[0] - 7*DAY), pending[-1]))
                target.unlink()
        for day in pending:
            local = args.local_dir / filename(day)
            try:
                cyc, anti = [tracking(s, day, start) for s in sources]
                LOG.info("%s: %d cyclonic and %d anticyclonic tracks", day, len(cyc[0]), len(anti[0]))
                arrays = eddies_arrays(*cyc, *anti)
                def write(temp):
                    create_product(temp, day, arrays, names)
                    if not valid_product(temp, day, arrays):
                        raise ValueError("NetCDF validation failed")
                atomic(local, write)
                LOG.info("Saved %s", local)
                remember(day, local, None)
            except Exception:
                failures += 1
                LOG.exception("Failed date %s", day)
            finally:
                plt.close("all")
    atomic(state, lambda p: p.write_text(json.dumps(cache, sort_keys=True) + "\n"))
    LOG.info("Finished with %d error(s)", failures)
    return int(bool(failures))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--local-dir", type=Path, default=DATA / "AVISO_netcdf")
    p.add_argument("--work-dir", type=Path, default=DATA / "AVISO_data")
    p.add_argument("--public-dir", type=Path, default=PUBLIC)
    p.add_argument("--start-date", type=dt.date.fromisoformat, help="Inclusive YYYY-MM-DD")
    p.add_argument("--end-date", type=dt.date.fromisoformat, help="Inclusive YYYY-MM-DD")
    p.add_argument("--force", action="store_true", help="Regenerate selected dates, or recheck copies with --publish-only")
    p.add_argument("--config", type=Path, default=CONFIG, help="Private JSON path (default ~/.config/juno/aviso.json)")
    p.add_argument("--local-only", action="store_true", help="Do not access QNAP")
    p.add_argument("--publish-only", action="store_true", help="Sync valid local products without contacting AVISO")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--dry-run", action="store_true", help="Plan using public catalogue, without writes or credentials")
    group.add_argument("--configure", action="store_true", help="Prompt, test AVISO access and save the login")
    group.add_argument("--probe", action="store_true", help="Test authenticated access to both file headers only")
    group.add_argument("--check-storage", action="store_true", help="Check mounts, create folders and test writes")
    args = p.parse_args(argv)
    if args.publish_only and (args.local_only or args.probe or args.configure):
        p.error("--publish-only cannot be combined with --local-only, --configure or --probe")
    if args.start_date and args.end_date and args.start_date > args.end_date:
        p.error("Start date must be on or before end date")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        args.config = args.config.expanduser().absolute()
        if args.configure or args.probe:
            with requests.Session() as session:
                session.auth = credentials(args.config, args.configure)
                names, _, _ = catalogue(session)
                for name in names:
                    transfer(session, name)
                LOG.info("Access test passed for both AVISO files")
                if args.configure:
                    save_login(args.config, session.auth)
            return 0
        args.local_dir = args.local_dir.absolute()
        args.public_dir = args.public_dir.absolute()
        args.work_dir = args.work_dir.absolute()
        folders = [args.local_dir, args.work_dir] + ([] if args.local_only else [args.public_dir])
        if len(set(f.resolve() for f in folders)) != len(folders):
            raise ValueError("Select distinct local, temporary and public directories")
        if args.check_storage:
            check_storage(args)
            return 0
        with requests.Session() as session:
            session.headers["User-Agent"] = "JUNO-AVISO/1.0"
            check_mount(args.local_dir)
            if args.dry_run:
                return run(args, session)
            args.local_dir.mkdir(exist_ok=True, parents=True)
            with (args.local_dir / ".eddies.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                return run(args, session)
    except BlockingIOError:
        LOG.error("Another eddy job is running")
    except Exception as exc:
        LOG.error("AVISO operation failed: %s", exc)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
