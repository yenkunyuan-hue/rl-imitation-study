"""Fetch archived public NOAA GEFS control forecasts (00 UTC run, 3-hourly, lead 3-54 h) for the grid point nearest to the site
(DESIGN4 addition, F24 cells). Only single GRIB messages are read by HTTP Range; one grid-point value per message is kept.
Years 2024-2025 are refused. Output: data/gefs/<part>.jsonl, one line per issue day, resumable.
usage: python -m rl1.gefs_fetch --part retroA|retroB|ops [--step 3] [--threads 10]
"""
import argparse, datetime as dt, json, pathlib, re, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "vendor" / "py"))
import eccodes as ec

LAT, LON = 55.0, 9.4
OUT = ROOT / "data" / "gefs"
RETRO = "https://noaa-gefs-retrospective.s3.amazonaws.com/GEFSv12/reforecast/{y}/{d}00/c00/Days%3A1-10/{v}_{d}00_c00.grib2"
OPS_B = "https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/00/atmos/pgrb2bp5/gec00.t00z.pgrb2b.0p50.f{h:03d}"
OPS_S = "https://noaa-gefs-pds.s3.amazonaws.com/gefs.{d}/00/atmos/pgrb2sp25/gec00.t00z.pgrb2s.0p25.f{h:03d}"
lock = threading.Lock()


def get(url, rng=None, tries=5):
    h = {"User-Agent": "python-urllib"}
    if rng:
        h["Range"] = f"bytes={rng[0]}-{'' if rng[1] is None else rng[1]}"
    for i in range(tries):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60).read()
        except urllib.error.HTTPError as e:
            if e.code in (403, 404):
                return None
            time.sleep(2 ** i)
        except Exception:
            time.sleep(2 ** i)
    return None


def index(url):
    t = get(url + ".idx")
    if t is None:
        return None
    L = [l.split(":") for l in t.decode().splitlines() if l.strip()]
    out = []
    for i, l in enumerate(L):
        end = int(L[i + 1][1]) - 1 if i + 1 < len(L) else None
        out.append((int(l[1]), end, l[3], l[4], l[5]))            # start, end, variable, level, forecast text
    return out


def value(buf):
    with lock:                                                      # eccodes handles are not used across threads at once
        gid = ec.codes_new_from_message(buf)
        try:
            n = ec.codes_grib_find_nearest(gid, LAT, LON)[0]
            return float(n["value"]), float(n["lat"]), float(n["lon"])
        finally:
            ec.codes_release(gid)


def lead(txt):
    m = re.match(r"(\d+) hour fcst", txt)
    if m:
        return int(m.group(1)), None
    m = re.match(r"(\d+)-(\d+) hour ave fcst", txt)
    if m:
        return int(m.group(2)), int(m.group(1))
    return None, None


def want(var, level, txt):
    h, h0 = lead(txt)
    if h is None or not 3 <= h <= 54:
        return None
    if var in ("UGRD", "VGRD") and level == "100 m above ground" and h0 is None:
        return f"{var[0].lower()}{h}"
    if var == "DSWRF" and level == "surface" and h0 is not None:
        return f"s{h0}-{h}"
    return None


def day_retro(d):
    rec = {"date": d}
    for v in ("ugrd_hgt", "vgrd_hgt", "dswrf_sfc"):
        url = RETRO.format(y=d[:4], d=d, v=v)
        ix = index(url)
        if ix is None:
            return {"date": d, "missing": v}
        for a, b, var, level, txt in ix:
            k = want(var, level, txt)
            if k:
                buf = get(url, (a, b))
                if buf is None:
                    return {"date": d, "failed": k}
                rec[k], rec["lat"], rec["lon"] = value(buf)
    return rec


def day_ops(d):
    rec = {"date": d}
    for h in range(3, 55, 3):
        for tpl in (OPS_B, OPS_S):
            url = tpl.format(d=d, h=h)
            ix = index(url)
            if ix is None:
                return {"date": d, "missing": f"{'b' if tpl is OPS_B else 's'}{h}"}
            for a, b, var, level, txt in ix:
                k = want(var, level, txt)
                if k:
                    buf = get(url, (a, b))
                    if buf is None:
                        return {"date": d, "failed": k}
                    val, la, lo = value(buf)
                    rec[k] = val
                    rec["lat_s" if tpl is OPS_S else "lat"], rec["lon_s" if tpl is OPS_S else "lon"] = la, lo
    return rec


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--part", required=True); ap.add_argument("--step", type=int, default=3)
    ap.add_argument("--offset", type=int, default=0); ap.add_argument("--threads", type=int, default=10); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    y0, y1 = {"retroA": (2005, 2012), "retroB": (2013, 2019), "ops": (2021, 2023)}[a.part]
    assert y1 <= 2023 and not (y0 <= 2020 <= y1)
    step = 1 if a.part == "ops" else a.step
    d0 = dt.date(2005, 1, 1)
    days = [d0 + dt.timedelta(n) for n in range((dt.date(y1, 12, 31) - d0).days + 1)]
    days = [d.strftime("%Y%m%d") for n, d in enumerate(days) if d.year >= y0 and (n - a.offset) % step == 0]
    OUT.mkdir(parents=True, exist_ok=True)
    f = OUT / f"{a.part}.jsonl"
    have = set()
    if f.exists():
        have = {json.loads(l)["date"] for l in open(f) if '"missing"' not in l and '"failed"' not in l}
    todo = [d for d in days if d not in have]
    if a.limit:
        todo = todo[:a.limit]
    print(f"{a.part}: {len(days)} issue days, {len(have)} present, {len(todo)} to fetch, {a.threads} threads", flush=True)
    fn = day_ops if a.part == "ops" else day_retro
    t0, n, bad = time.time(), 0, 0
    with ThreadPoolExecutor(a.threads) as ex, open(f, "a") as fo:
        for rec in ex.map(fn, todo):
            fo.write(json.dumps(rec) + "\n"); fo.flush()
            n += 1; bad += ("missing" in rec) or ("failed" in rec)
            if n % 50 == 0 or n == len(todo) or n == 1:
                print(f"   {n}/{len(todo)} days, {bad} without data, {time.time() - t0:.0f} s; last {rec['date']}: {len(rec) - 1} fields {json.dumps(rec)[:300] if n == 1 else ''}", flush=True)
    print("done", a.part, n, "days,", bad, "without data")


if __name__ == "__main__":
    main()
