import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, signal

out = Path(__file__).resolve().parent
import argparse
from hashlib import sha256


def slow(z, name):
    with z.open(name + ".csv") as stream:
        start = float(stream.readline())
        assert float(stream.readline()) == 4
        return start, np.fromstring(stream.read(), sep="\n")


def clean(x, low, high, rate, cutoff):
    # Mark abrupt steps on both sides and use a five-second guard.
    jump = np.abs(np.diff(x)) * 4 > rate
    bad = (
        (~np.isfinite(x))
        | (x < low)
        | (x > high)
        | np.r_[False, jump]
        | np.r_[jump, False]
    )
    bad = ndimage.maximum_filter1d(bad, size=41)
    result = np.full(len(x), np.nan)
    sos = signal.butter(2, cutoff, fs=4, output="sos")
    for i, j in np.flatnonzero(np.diff(np.r_[False, ~bad, False])).reshape(-1, 2):
        if j - i >= 120:
            result[i:j] = signal.sosfiltfilt(sos, x[i:j])
    return result


def summarize(x, start, s):
    i = int(4 * (s - start))
    if i < 0 or i + 240 > len(x):
        return np.nan, 0
    a = x[i : i + 240]
    n = np.isfinite(a).sum()
    gap = max(np.diff(np.r_[-1, np.flatnonzero(np.isfinite(a)), 240])) - 1
    return (np.nanmedian(a) if n >= 216 and gap <= 20 else np.nan), n


def process(job):
    f, windows = job
    with zipfile.ZipFile(f) as z:
        ts, temp = slow(z, "TEMP")
        es, eda = slow(z, "EDA")
        temp = clean(temp, 25, 40, 1, 0.1)
        eda = clean(eda, 0.05, 60, 10, 0.05)
        with z.open("BVP.csv") as h:
            start = float(h.readline())
            fs = float(h.readline())
            assert fs == 64
            x = np.fromstring(h.read(), sep="\n")
        with z.open("HR.csv") as h:
            hs = float(h.readline())
            assert float(h.readline()) == 1
            hr = np.fromstring(h.read(), sep="\n")
    assert np.isfinite(x).all()
    stop = start + len(x) / fs
    y = signal.sosfiltfilt(
        signal.butter(3, [0.5, 5], fs=fs, btype="bandpass", output="sos"), x
    )
    scale = np.sqrt(np.maximum(0, ndimage.uniform_filter1d(y * y, 320)))
    p = signal.find_peaks(
        y, distance=21, prominence=np.maximum(0.01, scale * 0.85), wlen=97
    )[0]
    p = p[(p > 23) & (p < len(y) - 24)]
    waves = y[p[:, None] + np.arange(-20, 21)]
    waves -= waves.mean(1, keepdims=True)
    waves /= np.maximum(1e-8, np.linalg.norm(waves, axis=1, keepdims=True))
    corr = np.empty(len(p))
    for i in range(0, len(p), 40):
        template = np.median(waves[max(0, i - 20) : i + 60], axis=0)
        corr[i : i + 40] = (
            waves[i : i + 40] @ template / max(1e-8, np.linalg.norm(template))
        )
    offset = 0.5 * (y[p - 1] - y[p + 1]) / (y[p - 1] - 2 * y[p] + y[p + 1] + 1e-14)
    t = start + (p + offset) / fs
    rr = np.diff(t) * 1000
    valid = (
        (rr >= 333)
        & (rr <= 1500)
        & (abs(rr / ndimage.median_filter(rr, 11) - 1) <= 0.2)
        & (corr[:-1] >= 0.8)
        & (corr[1:] >= 0.8)
    )
    with zipfile.ZipFile(f) as z, z.open("IBI.csv") as h:
        origin = float(h.readline().split(b",")[0])
        raw = np.loadtxt(h, delimiter=",", ndmin=2)
    et = origin + raw[:, 0]
    ev = raw[:, 1] * 1000
    assert np.all(np.diff(et) > 0)
    # Remove a weak extra peak only when the two short intervals together match local rhythm.
    med = ndimage.median_filter(rr, 11)
    extra = (
        (rr[:-1] < 0.85 * med[:-1])
        & (rr[1:] < 0.85 * med[1:])
        & (abs((rr[:-1] + rr[1:]) / med[:-1] - 1) < 0.12)
        & (corr[1:-1] < 0.8)
    )
    keep = ~np.r_[False, extra, False]
    tt = t[keep]
    cc = corr[keep]
    r2 = np.diff(tt) * 1000
    dev = abs(r2 / ndimage.median_filter(r2, 11) - 1)
    shape = np.minimum(cc[:-1], cc[1:])
    good = (r2 >= 333) & (r2 <= 1500) & (dev <= 0.2)
    strict = good & (shape >= 0.8)
    adaptive = strict | (good & (shape >= 0.65) & (dev <= 0.12))
    rows = []
    for idx, s in windows:
        skin, nt = summarize(temp, ts, s)
        tonic, ne = summarize(eda, es, s)
        row = dict(
            row=idx,
            skin_c=skin,
            tonic_us=tonic if tonic > 0 else np.nan,
            temp_n=nt,
            eda_n=ne,
        )
        for length in (60, 120, 240):
            end = s + length
            if s < start or end > stop:
                continue
            i, j = et.searchsorted([s, end])
            e = et[i:j]
            v = ev[i:j]
            inside = (e - v / 1000 >= s) & (v >= 333) & (v <= 1500)
            adj = inside[1:] & inside[:-1] & (abs(np.diff(e) * 1000 - v[1:]) < 2)

            def rms(x):
                return np.sqrt(np.mean(x * x)) if x.size else np.nan

            l, h = tt.searchsorted([s, end])
            h = max(l, h - 1)
            ok = adaptive[l:h]
            zt = tt[l : h + 1]
            r = np.diff(zt) * 1000
            use = r[ok]
            delta = np.diff(r)[ok[:-1] & ok[1:]]
            ref = hr[max(0, int(s - hs)) : max(0, int(end - hs))]

            gap = np.diff(np.r_[0, zt[1:][ok] - s, length]).max()
            cov = use.sum() / (length * 1000)
            dc = v[inside].sum() / (length * 1000)
            hr_ok = (
                len(ref) == length
                and len(use) > 0
                and abs(ref.mean() - 60000 / use.mean()) <= 5
            )
            pairs = min(len(delta), adj.sum())
            ok_hrv = cov >= 0.85 and dc >= 0.8 and hr_ok and gap <= 10
            row["coverage_" + str(length)] = cov
            row["device_coverage_" + str(length)] = dc
            row["pairs_" + str(length)] = pairs
            row["gap_" + str(length)] = gap
            if length == 120 and ok_hrv and pairs >= 100:
                row["rmssd_ms"] = rms(delta)
            if ok_hrv and pairs >= length * 100 / 240 and gap <= length / 24:
                row["sensitivity_" + str(length)] = rms(delta)
            if length == 240:
                if cov >= 0.7 and hr_ok:
                    row["hr_bpm"] = 60000 / use.mean()
                if ok_hrv and gap <= 5 and pairs >= 100:
                    u = zt[1:][ok] - s
                    grid = np.arange(u[0], u[-1], 0.25)
                    freq, power = signal.welch(
                        np.interp(grid, u, use),
                        fs=4,
                        nperseg=512,
                        nfft=2048,
                        detrend="linear",
                    )

                    def band(lo, hi):
                        w = np.r_[lo, freq[(freq > lo) & (freq < hi)], hi]
                        return np.trapezoid(np.interp(w, freq, power), w)

                    lf, hf = band(0.04, 0.15), band(0.15, 0.4)
                    if hf > 0 and lf > 0:
                        row["lf_hf"] = lf / hf
        rows.append(row)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("archives", type=Path)
    parser.add_argument(
        "--source",
        type=Path,
        default=out.parent / "reproduction/inputs/00_SL2201_CombinedData.csv",
    )
    parser.add_argument("--output", type=Path, default=out.parent / "data/inputs/processed.csv")
    args = parser.parse_args()
    assert (
        sha256(args.source.read_bytes()).hexdigest()
        == "4ce989c1207f8094e14faf1a117f063fb6b7d6b3f9e672e34a2777d9a96a639a"
    )
    a = pd.read_csv(args.source, low_memory=False)
    files = {}
    for f in args.archives.rglob("*.zip"):
        with zipfile.ZipFile(f) as z, z.open("BVP.csv") as h:
            day = int(float(h.readline())) // 86400
        assert day not in files
        files[day] = f
    jobs = []
    for day, g in a.groupby(a.unix // 86400):
        assert g["part-id"].nunique() == 1
        jobs.append((files[day], list(g.unix.items())))
    assert len(jobs) == 44
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(process, jobs))
    q = (
        pd.DataFrame([r for group in results for r in group])
        .set_index("row")
        .sort_index()
        .sort_index(axis=1)
    )
    assert q.index.equals(a.index)
    print(q.count())
    q.to_csv(args.output, float_format="%.10g")
