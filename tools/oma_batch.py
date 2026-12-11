"""
oma_batch.py — FDD over many monitoring records -> one oma_shapes file per record.

    python tools/oma_batch.py <records_dir> --template cases/<c>/updating/oma_shapes.json
                              --out cases/<c>/updating/oma_hours [--only 2026_05_07_09,...]
                              [--skip-existing] [--bw 0.08]

records_dir holds one folder per record (e.g. Permenant/normal/2026_05_07_09_csv/),
each with one CSV per triaxial sensor, named <...>_<MAC12>.csv.

Processing = the published identification (Dynamic_Identification: load.py,
preprocess.py, fdd.py), reproduced here so the repository is self-contained:
  load      : CSV columns [.., .., time HH:MM:SS.mmm, X, Y, Z]; sensors mapped by
              the 12-hex MAC in the file name (SENSOR_MAP); axes X->T, Y->V, Z->R;
              all sensors cropped to the common time window (timestamps).
  clean     : despike (|d - median(d)| > 8 x MAD(d) -> linear interpolation),
              then linear detrend, per channel.
  FDD       : Welch cross-spectral matrix, Hann window, nperseg 8192
              (df = 0.0122 Hz at 100 Hz), 50 % overlap; SVD per frequency line;
              channels NS01..NS06 x (T, R, V) = 18.
  shape     : per template mode, SV1 peak within f_target +/- bw; SV1 vector
              phase-rotated (largest component real), real part, max-normalised,
              sign-aligned to the template (published) shape.

Output per record: <out>/oma_shapes_<record>.json with the template's channels
and mode ids, and per mode f_fdd_peak, mpc, sv1_sv2, mac_vs_template, shape —
directly usable as objective.oma_shapes for the updating tools.
A summary of all records goes to <out>/oma_batch_summary.csv.
"""

import argparse
import csv
import glob
import json
import os
import re
import sys

import numpy as np
from scipy.signal import csd, detrend

FS = 100.0
NPERSEG = 8192
SPIKE_K = 8
SENSOR_MAP = {"00800A0AFF24": 1, "0080ECE22F2D": 2, "008095C7D260": 3,
              "0080405179F5": 4, "00804B2D8F47": 5, "00804AC7EF59": 6}
AXES = ("T", "R", "V")


# ---- load (as Dynamic_Identification/load.py) --------------------------------
def _parse_time(s):
    m = re.match(r"\s*(\d{1,2}):(\d{2}):(\d{2})(?:[.,](\d+))?", s)
    if not m:
        return None
    h, mi, se, frac = m.groups()
    t = int(h) * 3600 + int(mi) * 60 + int(se)
    return t + float("0." + frac) if frac else float(t)


def load_file(path):
    with open(path, "r", errors="ignore") as fh:
        lines = fh.read().splitlines()
    header = lines[0]
    delim = ";" if header.count(";") >= header.count(",") else ","
    dec_comma = delim == ";"
    ts, xs, ys, zs = [], [], [], []
    for ln in lines[1:]:
        if not ln.strip():
            continue
        p = ln.split(delim)
        if len(p) < 6:
            continue
        tt = _parse_time(p[2])
        a, b, c = p[3], p[4], p[5]
        if dec_comma:
            a, b, c = a.replace(",", "."), b.replace(",", "."), c.replace(",", ".")
        try:
            xs.append(float(a)); ys.append(float(b)); zs.append(float(c))
            ts.append(tt if tt is not None else np.nan)
        except ValueError:
            continue
    return np.array(ts), np.array(xs), np.array(ys), np.array(zs)


def load_record(folder):
    raw, starts, ends, have_time = {}, {}, {}, True
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        m = re.search(r"([0-9A-Fa-f]{12})", os.path.basename(path))
        mac = m.group(1).upper() if m else None
        if mac not in SENSOR_MAP:
            continue
        s = SENSOR_MAP[mac]
        t, x, y, z = load_file(path)
        raw[s] = dict(t=t, T=x, V=y, R=z)
        if t.size == 0 or np.all(np.isnan(t)):
            have_time = False
        else:
            starts[s], ends[s] = np.nanmin(t), np.nanmax(t)
    present = sorted(raw)
    data, info = {}, {"present": present, "aligned": False}
    if have_time and len(present) > 1:
        t0, t1 = max(starts.values()), min(ends.values())
        if t1 > t0:
            for s in present:
                t = raw[s]["t"]
                keep = (t >= t0 - 0.5 / FS) & (t <= t1 + 0.5 / FS)
                data[s] = {ax: raw[s][ax][keep] for ax in ("T", "V", "R")}
            n = min(len(data[s]["T"]) for s in present)
            for s in present:
                for ax in ("T", "V", "R"):
                    data[s][ax] = data[s][ax][:n]
            info.update(aligned=True, window_s=float(t1 - t0))
    if not data:
        data = {s: {ax: raw[s][ax] for ax in ("T", "V", "R")} for s in present}
    return data, info


# ---- clean (as preprocess.py) -------------------------------------------------
def _mad(v):
    med = np.median(v)
    return np.median(np.abs(v - med)) * 1.4826


def despike(x, k=SPIKE_K):
    x = np.asarray(x, float)
    d = np.diff(x, prepend=x[0])
    s = _mad(d)
    if s == 0:
        return x.copy(), 0
    bad = np.abs(d - np.median(d)) > k * s
    idx = np.where(bad)[0]
    if idx.size == 0:
        return x.copy(), 0
    good = np.where(~bad)[0]
    if good.size < 2:
        return x.copy(), 0
    y = x.copy()
    y[idx] = np.interp(idx, good, x[good])
    return y, int(idx.size)


def clean(data):
    out, spikes = {}, 0
    for s in sorted(data):
        out[s] = {}
        for ax in ("T", "V", "R"):
            y, n = despike(data[s][ax])
            out[s][ax] = detrend(y, type="linear")
            spikes += n
    return out, spikes


# ---- FDD (as fdd.py) ------------------------------------------------------------
def fdd(data, sensors=(1, 2, 3, 4, 5, 6)):
    sensors = [s for s in sensors if s in data]
    n = min(len(data[s]["T"]) for s in sensors)
    X = np.array([data[s][ax][:n] for s in sensors for ax in AXES])
    chans = [(s, ax) for s in sensors for ax in AXES]
    f, _ = csd(X[0], X[0], FS, nperseg=NPERSEG, noverlap=NPERSEG // 2)
    G = np.zeros((len(f), len(chans), len(chans)), complex)
    for i in range(len(chans)):
        for j in range(len(chans)):
            _, G[:, i, j] = csd(X[i], X[j], FS, nperseg=NPERSEG,
                                noverlap=NPERSEG // 2, window="hann")
    U, S, _ = np.linalg.svd(G)
    return f, S, U, chans, n


def mode_at(f, S, U, f_target, bw):
    sel = np.where((f > f_target - bw) & (f < f_target + bw))[0]
    i = sel[np.argmax(S[sel, 0])]
    u = U[i, :, 0]
    u = u * np.exp(-1j * np.angle(u[np.argmax(np.abs(u))]))
    mpc = float(abs(np.sum(u ** 2)) ** 2 / np.sum(np.abs(u) ** 2) ** 2)
    shp = np.real(u) / np.max(np.abs(np.real(u)))
    return float(f[i]), shp, mpc, float(S[i, 0] / S[i, 1])


def _mac(a, b):
    return float((a @ b) ** 2 / ((a @ a) * (b @ b)))


def main(argv=None):
    ap = argparse.ArgumentParser(prog="oma_batch")
    ap.add_argument("records_dir")
    ap.add_argument("--template", required=True, help="published oma_shapes.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="comma-separated record names (prefix match)")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--bw", type=float, default=0.08, help="SV1 peak half-band [Hz]")
    a = ap.parse_args(argv)

    tpl = json.load(open(a.template, encoding="utf-8"))
    names = [c["name"] for c in tpl["channels"]]
    os.makedirs(a.out, exist_ok=True)
    recs = sorted(d for d in glob.glob(os.path.join(a.records_dir, "*")) if os.path.isdir(d))
    if a.only:
        keys = [k.strip() for k in a.only.split(",") if k.strip()]
        recs = [d for d in recs if any(os.path.basename(d).startswith(k) for k in keys)]
    if not recs:
        sys.exit(f"[oma_batch] no record folders in {a.records_dir}")
    print(f"[oma_batch] {len(recs)} records -> {a.out}")

    rows = []
    for k, d in enumerate(recs, 1):
        rec = os.path.basename(d).replace("_csv", "")
        dst = os.path.join(a.out, f"oma_shapes_{rec}.json")
        if a.skip_existing and os.path.isfile(dst):
            print(f"  [{k}/{len(recs)}] {rec}: exists, skipped")
            continue
        try:
            data, info = load_record(d)
            if len(info["present"]) < 6:
                print(f"  [{k}/{len(recs)}] {rec}: sensors {info['present']} — incomplete, skipped")
                continue
            data, nsp = clean(data)
            f, S, U, chans, n = fdd(data)
        except Exception as exc:                      # noqa: BLE001
            print(f"  [{k}/{len(recs)}] {rec}: FAILED {exc}")
            continue
        labels = [f"NS0{s}-{ax}" for s, ax in chans]
        if labels != names:
            sys.exit(f"[oma_batch] channel order {labels} != template {names}")
        modes = []
        for m in tpl["modes"]:
            fp, shp, mpc, r = mode_at(f, S, U, float(m["f_target"]), a.bw)
            ref = np.asarray(m["shape"], float)
            if shp @ ref < 0:
                shp = -shp
            modes.append({"id": m["id"], "f_target": m["f_target"], "f_fdd_peak": round(fp, 4),
                          "mpc": round(mpc, 3), "sv1_sv2": round(r, 1),
                          "mac_vs_template": round(_mac(shp, ref), 4),
                          "shape": [round(float(v), 5) for v in shp]})
        out = {"_note": f"FDD of record {rec} (tools/oma_batch.py; published settings). "
                        f"Channels and mode ids from {os.path.basename(a.template)}.",
               "record": rec, "n_samples": int(n), "window_s": info.get("window_s"),
               "spikes_fixed": nsp, "channels": tpl["channels"], "modes": modes}
        with open(dst, "w", encoding="utf-8") as fh:
            json.dump(out, fh, indent=1)
        rows.append([rec, n, nsp] + [x for m in modes for x in
                                     (m["f_fdd_peak"], m["mac_vs_template"], m["sv1_sv2"], m["mpc"])])
        print(f"  [{k}/{len(recs)}] {rec}: " + "  ".join(
            f"{m['id']} {m['f_fdd_peak']:.3f} Hz MAC {m['mac_vs_template']:.2f}" for m in modes))

    if rows:
        sp = os.path.join(a.out, "oma_batch_summary.csv")
        new = not os.path.isfile(sp)
        with open(sp, "a", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            if new:
                w.writerow(["record", "n_samples", "spikes"] + [
                    f"{m['id']}_{q}" for m in tpl["modes"]
                    for q in ("f", "mac_vs_template", "sv1_sv2", "mpc")])
            w.writerows(rows)
        print(f"-> {sp}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
