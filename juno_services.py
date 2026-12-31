#!/usr/bin/python3 -I
"""Install or manage JUNO generation and FEUP delivery on gen-prod.

From a trusted checkout, as its operator:
  sudo /usr/bin/python3 -I juno_services.py install "$PWD" "$HOME/.config/juno/aviso.json"
  sudo /etc/juno/juno_services.py trust SHA256:...   # fingerprint confirmed by FEUP
  sudo /etc/juno/juno_services.py check
  sudo /etc/juno/juno_services.py enable

MUR and AVISO trigger delivery on success when enabled. Installation and checks
do not send products. Enabling persistent timers may run
missed jobs immediately. Run 'disable' before updating. See --help.
"""
import argparse
import base64
import datetime as dt
import fcntl
import grp
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import shlex
import shutil
import stat
import subprocess as sp
import sys
import tempfile
from zoneinfo import ZoneInfo

ROOT = Path("/data/production/workflows/JUNO")
DATA = ROOT / "data"
ETC = Path("/etc/juno")
UNITS = Path("/etc/systemd/system")
MANAGER = ETC / "juno_services.py"
PYTHON = "/data/envs/shared/juno/bin/python"
USER = "juno-runner"
HOST = "ripples.lsts.pt"
REMOTE = "ramp@" + HOST
KEY = ETC / "ripples_ed25519"
KNOWN = ETC / "ripples_known_hosts"
PASSWORD = ETC / "aviso.json"
MARK = "# Managed by juno_services.py"
JOBS = {
    "cmems": ("CMEMS_daily_fronts_infra.py", "CMEMS_daily_fronts_netcdf", "09:15"),
    "mur": ("MUR_daily_fronts_infra.py", "MUR_daily_fronts_netcdf", "09:15"),
    "eddies": ("eddies_daily_infra.py", "AVISO_netcdf", "08:00"),
}
SEND = {
    "mur": ("/home/ramp/colab/", ".mur.lock"),
    "eddies": ("/home/ramp/colab/eddies/", ".eddies.lock"),
}
PRODUCTS = Path("/mnt/qnap/products/public/marine/ocean-indicators")
PUBLIC = [PRODUCTS / s for s in ("thermal-fronts/cmems", "thermal-fronts/mur", "eddies")]
HELPERS = ["BOA.py", "CayulaCornillon_xarray.py"]
NAMES = list(JOBS) + ["ripples-" + k for k in SEND]
TIMERS = ["juno-" + k + ".timer" for k in JOBS]
LEGACY_TIMERS = [f"juno-ripples-{k}.timer" for k in SEND]
SCRIPT = f"/usr/bin/python3 -I -B {MANAGER}"


def run(*cmd, **kw):
    return sp.run([str(x) for x in cmd], check=True, **kw)


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def write(path, data, mode=0o644):
    """Atomic install. Existing secrets are never made world-readable."""
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(data if isinstance(data, bytes) else data.encode())
            os.fchmod(stream.fileno(), mode)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def job_cmd(kind, credential="%d/aviso.json"):
    argv = [PYTHON, "-s", "-B", "-u", str(ROOT / "src" / JOBS[kind][0])]
    if kind == "eddies":
        argv += ["--config", credential]
    return argv


def settings(name):
    """Used for both the actual service and the transient preflight."""
    send = name.startswith("ripples-")
    props = [
        f"User={USER}", "Group=dataadmin", "SupplementaryGroups=datausers",
        f"WorkingDirectory={ROOT}", "UMask=0002", "NoNewPrivileges=yes",
        "ProtectHome=yes", "PrivateTmp=yes", "ProtectSystem=full", "LimitCORE=0",
        "Environment=TZ=UTC", "Environment=MPLCONFIGDIR=/tmp/juno-mpl",
        f"Environment=JUNO_DATA_DIR={DATA}", "Environment=PYTHONNOUSERSITE=1",
    ]
    if send:
        props.append(f"LoadCredential=ripples_key:{KEY}")
    elif name == "eddies":
        props.append(f"LoadCredential=aviso.json:{PASSWORD}")
    return props


def units(zone="UTC"):
    need(bool(re.fullmatch(r"[a-zA-Z0-9_+/-]+", zone)), "Invalid timezone")
    ZoneInfo(zone)
    result = {}
    for name in NAMES:
        send = name.startswith("ripples-")
        kind = name.removeprefix("ripples-")
        unit = f"juno-{name}"
        ready = DATA / JOBS[kind][1] / ".complete"
        triggers = []
        after = "network-online.target"
        mounts = str(ROOT)
        if send:
            after += f" juno-{kind}.service"
            triggers = [f"ConditionPathExists={ETC}/ripples.enabled",
                        f"ConditionPathExists={ready}"]
            command = [f"ExecStart={SCRIPT} _send {kind}"]
        else:
            mounts += " /data/envs/shared/juno /mnt/qnap/products"
            if kind in ("mur", "cmems"):
                mounts += " /mnt/qnap/raw-data"
            if kind == "mur":
                after += " mur-downloader.service"
            if kind in SEND:
                triggers = [f"OnSuccess=juno-ripples-{kind}.service"]
            command = [
                f"ExecStartPre=/usr/bin/rm -f {ready}",
                f"ExecStartPre={SCRIPT} _mounts {kind}",
                "ExecStart=" + " ".join(job_cmd(kind)),
                f"ExecStartPost=/usr/bin/touch {ready}",
            ]
        lines = [MARK, "[Unit]", f"Description=JUNO {name}", "Wants=network-online.target",
                 "After=" + after, *triggers, "RequiresMountsFor=" + mounts, "StartLimitIntervalSec=6h",
                 "StartLimitBurst=4", "", "[Service]", "Type=oneshot", *settings(name),
                 *command, "TimeoutStartSec=90min" if send else "TimeoutStartSec=4h",
                 "Restart=on-failure", "RestartSec=20min", ""]
        result[unit + ".service"] = "\n".join(lines)
        if send:
            continue
        time = JOBS[kind][-1]
        result[unit + ".timer"] = "\n".join([
            MARK, "[Unit]", f"Description=JUNO {name} daily at {time} {zone}", "",
            "[Timer]", f"OnCalendar=*-*-* {time}:00 {zone}", "Persistent=true",
            "AccuracySec=1min", f"Unit={unit}.service", "", "[Install]",
            "WantedBy=timers.target", ""])
    return result


def mounts(kind):
    for path in (["products"] if kind == "eddies" else ["products", "raw-data"]):
        base = Path("/mnt/qnap") / path
        # Resolve a child to wake the systemd automount before consulting findmnt.
        child = base / ("public" if path == "products" else ("eo" if kind == "mur" else "models"))
        child.stat()
        rows = run("findmnt", "-rn", "-T", child, "-o", "TARGET,FSTYPE",
                   capture_output=True, text=True).stdout.splitlines()
        active = [r.split() for r in rows if not r.endswith(" autofs")]
        need(active and all(Path(t).is_relative_to("/mnt/qnap") and child.is_relative_to(t)
                            and fs in ("nfs", "nfs4", "cifs", "smb3") for t, fs in active),
             f"No active QNAP network mount at {child}")


def dated_files(kind, folder):
    pattern = r"eddies_([0-9]{8})\.nc" if kind == "eddies" else r"([0-9]{8})00\.nc"
    for p in sorted(folder.iterdir()):
        m = re.fullmatch(pattern, p.name)
        if not m or p.is_symlink() or not p.is_file():
            continue
        try:
            dt.datetime.strptime(m[1], "%Y%m%d")
        except ValueError:
            continue
        need(p.stat().st_size > 0, f"Empty file: {p}")
        yield p.name


def transfer(kind, preview):
    """Lock the same local archive as its writer. Never recurse, delete or send metadata."""
    dest, lock = SEND[kind]
    src = DATA / JOBS[kind][1]
    key = Path(os.environ["CREDENTIALS_DIRECTORY"]) / "ripples_key"
    need(key.is_file() and KNOWN.is_file(), "Missing Ripples SSH credential or pinned host key")
    ssh = ["/usr/bin/ssh", "-F", "/dev/null", "-i", str(key)]
    for opt in ("BatchMode=yes", "IdentitiesOnly=yes", "IdentityAgent=none",
                "StrictHostKeyChecking=yes", "UserKnownHostsFile=" + str(KNOWN),
                "GlobalKnownHostsFile=/dev/null", "UpdateHostKeys=no", "ConnectTimeout=20",
                "ServerAliveInterval=30", "ServerAliveCountMax=3", "ForwardAgent=no"):
        ssh += ["-o", opt]
    with (src / lock).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_SH)
        if not preview:
            if not (ETC / "ripples.enabled").is_file():
                print("Ripples delivery paused. Skipping transfer.")
                return
            need((src / ".complete").is_file(),
                 f"No successful {kind} run yet or the last run failed. Retry after generation.")
        files = list(dated_files(kind, src))
        need(preview or files, f"No dated products in {src}")
        print(f"{kind}: {len(files)} local files -> {REMOTE}:{dest} (dry run: {preview})", flush=True)
        args = ["rsync", "-tzv", "--itemize-changes", "--stats", "--timeout=300",
                "--no-links", "--no-specials", "--no-devices", "--from0", "--files-from=-",
                "-e", shlex.join(ssh)]
        if preview:
            args.append("--dry-run")
        # A trailing slash copies directory contents. No glob or directory recursion.
        run(*args, "--", str(src) + "/", f"{REMOTE}:{dest}",
            input=b"".join(n.encode("ascii") + b"\0" for n in files))


def pin(fingerprint):
    """Only trust a key matching a fingerprint obtained independently from FEUP."""
    need(re.fullmatch(r"SHA256:[a-zA-Z0-9+/]{43}", fingerprint),
         "Supply the complete SHA256:... SSH host fingerprint confirmed by FEUP.")
    result = sp.run(["ssh-keyscan", "-T", "10", "-t", "ed25519,ecdsa,rsa", HOST],
                    capture_output=True, text=True, timeout=45)
    for line in result.stdout.splitlines():
        bits = line.split()
        if len(bits) != 3 or bits[0] != HOST:
            continue
        digest = hashlib.sha256(base64.b64decode(bits[2], validate=True)).digest()
        if "SHA256:" + base64.b64encode(digest).decode().rstrip("=") == fingerprint:
            write(KNOWN, line + "\n")
            print("Pinned verified host key for", HOST)
            return
    raise RuntimeError("No matching host key. Check reachability and confirm the fingerprint with FEUP.")


def privileged_dir(path, owner=0, group=0, mode=0o755):
    if not path.exists():
        path.mkdir(mode=mode)
        path.chmod(mode)
        os.chown(path, owner, group)
    info = path.lstat()
    need(stat.S_ISDIR(info.st_mode) and info.st_uid == owner and not info.st_mode & 0o022,
         f"Unexpected owner or permissions on {path}. Check before proceeding.")


def read_login(path):
    info = path.lstat()
    need(stat.S_ISREG(info.st_mode) and info.st_uid in (0, int(os.environ.get("SUDO_UID", 0)))
         and not info.st_mode & 0o077, "AVISO JSON must be a private regular file owned by the operator")
    values = json.loads(path.read_text())
    need(isinstance(values, dict) and all(isinstance(values.get(k), str) and values[k]
         for k in ("EDDIES_USER", "EDDIES_PASS")), "Invalid AVISO JSON")
    return json.dumps({k: values[k] for k in ("EDDIES_USER", "EDDIES_PASS")})


def configure_aviso(verified):
    write(PASSWORD, verified, 0o600)
    print("Stored private AVISO configuration for the eddy unit.")


def install(repo, login, zone):
    planned = units(zone)
    version = run("systemctl", "--version", capture_output=True, text=True).stdout.split()
    need(len(version) > 1 and int(version[1]) >= 249, "systemd 249+ required for OnSuccess")
    verified = read_login(login)
    for tool in ("rsync", "ssh", "ssh-keygen", "ssh-keyscan", "systemd-run", "findmnt"):
        need(shutil.which(tool), f"Missing program: {tool}")
    need(Path(PYTHON).is_file(), f"Missing {PYTHON}")
    gid = grp.getgrnam("dataadmin").gr_gid
    grp.getgrnam("datausers")
    sources = {}
    for f in [v[0] for v in JOBS.values()] + HELPERS:
        file = repo / "src" / f
        need(file.is_file(), f"Missing {file}")
        sources[f] = file.read_bytes()
    need(b"--config" in sources[JOBS["eddies"][0]] and b"aviso.json" in sources[JOBS["eddies"][0]],
         "Use the standalone eddies_daily_infra.py with --config")
    masks = repo / "data/atlantic_shapefile"
    shape = "aoi_atlantic_clip"
    for ext in (".shp", ".shx", ".prj", ".dbf"):
        need((masks / (shape + ext)).is_file(), f"Missing {shape}{ext} in {masks}")
    legacy = [name for name in LEGACY_TIMERS if (UNITS / name).exists()
              or (UNITS / name).is_symlink()]
    for name in [*planned, *legacy]:
        target = UNITS / name
        need(not target.is_symlink() and (not target.exists() or
             target.read_text().startswith(MARK + "\n")), f"Existing unmanaged unit {target}")
        status = sp.run(["systemctl", "is-active", name], capture_output=True, text=True)
        need(status.stdout.strip() in ("inactive", "failed", "unknown"),
             f"Check {name}. Stop timers and let active jobs finish before installing.")
    need(ROOT.parent.is_dir(), f"Missing {ROOT.parent}")
    for path in (ETC, ROOT):
        need(not path.exists() or (path / ".juno-managed").is_file(),
             f"{path} exists and belongs to another installation. No files replaced.")
    with tempfile.TemporaryDirectory() as test:
        for unit, text in planned.items():
            (Path(test) / unit).write_text(text)
        run("systemd-analyze", "verify", *[Path(test) / k for k in planned])
    try:
        user = pwd.getpwnam(USER)
        need((ETC / ".juno-managed").is_file() and user.pw_shell.endswith("/nologin"),
             f"Existing {USER} is not managed by this installer")
    except KeyError:
        run("useradd", "--system", "--user-group", "--no-create-home",
            "--home-dir", "/nonexistent", "--shell", "/usr/sbin/nologin", USER)
        user = pwd.getpwnam(USER)
    for path in (ETC, ROOT):
        privileged_dir(path)
        write(path / ".juno-managed", MARK + "\n")
    # No previously enabled transfer schedule may survive the upgrade.
    (ETC / "ripples.enabled").unlink(missing_ok=True)
    if legacy:
        run("systemctl", "disable", "--now", *legacy)
        for name in legacy:
            (UNITS / name).unlink()
        print("Removed previous managed Ripples timers.")
    existing = [n for n in TIMERS if (UNITS / n).exists()]
    if existing:
        run("systemctl", "disable", "--now", *existing)
    privileged_dir(ROOT / "src")
    privileged_dir(DATA)
    for name in [v[1] for v in JOBS.values()] + ["AVISO_data"]:
        privileged_dir(DATA / name, user.pw_uid, gid, 0o2755)
    privileged_dir(DATA / "atlantic_shapefile")
    for f, data in sources.items():
        write(ROOT / "src" / f, data)
    for file in masks.glob(shape + ".*"):
        if file.is_file() and file.suffix.lower() in (".shp", ".shx", ".prj", ".dbf", ".cpg"):
            write(DATA / "atlantic_shapefile" / file.name, file.read_bytes())
    write(MANAGER, Path(__file__).read_bytes(), 0o755)
    configure_aviso(verified)
    if not KEY.exists():
        need(not Path(str(KEY) + ".pub").exists(), "Missing private key, existing public key. Inspect /etc/juno.")
        run("ssh-keygen", "-q", "-t", "ed25519", "-N", "", "-f", KEY, "-C", "juno@gen-prod")
    need(KEY.is_file() and not KEY.is_symlink() and not KEY.stat().st_mode & 0o077, "Unsafe SSH key")
    for name, text in planned.items():
        write(UNITS / name, text)
    run("systemctl", "daemon-reload")
    print("Installed without starting jobs. Give FEUP only this PUBLIC key for ramp:")
    print(Path(str(KEY) + ".pub").read_text().strip())


def preflight(name):
    """Run inside a transient service, including its real account and credentials."""
    if name.startswith("ripples-"):
        transfer(name.removeprefix("ripples-"), True)
        return
    mounts(name)
    for folder in (DATA / JOBS[name][1], PUBLIC[list(JOBS).index(name)]):
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=folder, prefix=".juno-write-test-"):
            pass
    if name == "eddies":
        cfg = Path(os.environ["CREDENTIALS_DIRECTORY"]) / "aviso.json"
        run(*job_cmd(name, str(cfg)), "--probe")
        run(*job_cmd(name, str(cfg)), "--dry-run")
    else:
        run(*job_cmd(name), "--dry-run")


def check(names):
    for name in names:
        print("Checking", name, flush=True)
        props = ["--property=" + p for p in settings(name)]
        run("systemd-run", "--quiet", "--wait", "--pipe", "--collect", *props,
            *shlex.split(SCRIPT), "_check", name)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    setup = sub.add_parser("install", help="Snapshot JUNO scripts and install inactive system units")
    setup.add_argument("repo", type=Path)
    setup.add_argument("aviso", type=Path)
    setup.add_argument("--timezone", default="UTC", help="UTC or Europe/Lisbon, for example")
    sub.add_parser("trust", help="Pin FEUP's independently verified host key").add_argument("fingerprint")
    sub.add_parser("aviso", help="Refresh the protected AVISO login").add_argument("file", type=Path)
    sub.add_parser("check", help="Storage, input, AVISO access and rsync dry runs").add_argument(
        "scope", choices=("all", "jobs", "ripples"), nargs="?", default="all")
    for action in ("enable", "disable"):
        sub.add_parser(action, help=f"{action.title()} generation timers, Ripples delivery, or both").add_argument(
            "scope", choices=("all", "jobs", "ripples"), nargs="?", default="all")
    sub.add_parser("status", help="Show JUNO timers and last job results")
    sub.add_parser("preview", help="Print all units without installing anything").add_argument("--timezone", default="UTC")
    for action in ("_mounts", "_send", "_check"):
        sub.add_parser(action).add_argument("kind", choices=NAMES)
    a = parser.parse_args()
    if a.action == "preview":
        for unit, text in units(a.timezone).items():
            print(f"# {unit}\n{text}")
        return
    if a.action == "status":
        enabled = (ETC / "ripples.enabled").is_file()
        print("Ripples delivery after successful MUR and AVISO runs:",
              "enabled" if enabled else "paused", flush=True)
        run("systemctl", "list-timers", "--all", "--no-pager", *TIMERS)
        for k in NAMES:
            run("systemctl", "show", "juno-" + k + ".service", "-p", "Id,Result,ExecMainStatus,ExecMainExitTimestamp")
        return
    if a.action.startswith("_"):
        need(os.geteuid() == pwd.getpwnam(USER).pw_uid, "Run this action through the service")
        if a.action == "_mounts":
            mounts(a.kind)
        elif a.action == "_send":
            transfer(a.kind, False)
        else:
            preflight(a.kind)
        return
    need(os.geteuid() == 0, "Use sudo for installation and management")
    os.umask(0o022)
    if a.action == "check":
        selected = [n for n in NAMES if a.scope == "all" or (n in JOBS) == (a.scope == "jobs")]
    if a.action == "install":
        install(a.repo.resolve(), a.aviso, a.timezone)
    elif a.action == "trust":
        pin(a.fingerprint)
    elif a.action == "aviso":
        configure_aviso(read_login(a.file))
    elif a.action == "check":
        check(selected)
    elif a.action in ("enable", "disable"):
        # Open the gate before enabling persistent timers that may fire immediately.
        if a.scope != "jobs":
            flag = ETC / "ripples.enabled"
            if a.action == "enable":
                need(KNOWN.is_file(), "Verify the Ripples SSH host fingerprint first")
                write(flag, MARK + "\n")
                print("Ripples delivery enabled for successful MUR and AVISO runs.")
            else:
                flag.unlink(missing_ok=True)
                print("Ripples delivery paused.")
        if a.scope != "ripples":
            run("systemctl", a.action, "--now", *TIMERS)


if __name__ == "__main__":
    try:
        main()
    except (OSError, RuntimeError, sp.SubprocessError, KeyError, ValueError) as exc:
        sys.exit(f"JUNO: {exc}")
