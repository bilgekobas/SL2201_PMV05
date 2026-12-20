import os
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, signal

out = Path(__file__).resolve().parent
root = Path(os.environ["PMV_LOCAL_ROOT"])
d = root / "00_Backup" / "02 Data"


def process(job):
    f, windows = job
    with zipfile.ZipFile(f) as z:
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
        i, j = et.searchsorted([s, s + 240])
        e = et[i:j]
        v = ev[i:j]
        inside = (e - v / 1000 >= s) & (v >= 333) & (v <= 1500)
        adj = inside[1:] & inside[:-1] & (abs(np.diff(e) * 1000 - v[1:]) < 2)

        def rms(x):
            return np.sqrt(np.mean(x * x)) if x.size else np.nan

        ref = rms(np.diff(v)[adj])
        a = dict(
            idx=idx,
            device_rmssd=ref,
            device_cov=v[inside].sum() / 240000,
            device_pairs=adj.sum(),
        )
        for label, times, mask in [
            ("base", t, valid),
            ("merge", tt, strict),
            ("adaptive", tt, adaptive),
        ]:
            l, h = times.searchsorted([s, s + 240])
            h = max(l, h - 1)
            ok = mask[l:h]
            zt = times[l : h + 1]
            r = np.diff(zt) * 1000
            use = r[ok]
            delta = np.diff(r)[ok[:-1] & ok[1:]]
            cov = use.sum() / 240000
            k = label + "_"
            a[k + "cov"] = cov
            if cov < 0.75 or len(delta) < 100:
                continue
            a[k + "rmssd"] = rms(delta)
            a[k + "sdnn"] = use.std(ddof=1)
            a[k + "hr"] = 60000 / use.mean()
            a[k + "gap"] = np.diff(np.r_[0, zt[1:][ok] - s, 240]).max()
            a[k + "pairs"] = len(delta)
            # spectral comparison only on short gaps
            if a[k + "gap"] <= 5:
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

                a[k + "lf_hf"] = band(0.04, 0.15) / band(0.15, 0.4)
        rows.append(a)
    return rows


if __name__ == "__main__":
    a = pd.read_csv(out / "00_Filtered_combined_reprocessed.csv", low_memory=False)
    files = {f.name: f for f in (d / "02 Biosignal").rglob("*.zip")}
    jobs = [(files[name], list(g.unix.items())) for name, g in a.groupby("archive")]
    with ProcessPoolExecutor(3) as pool:
        results = list(pool.map(process, jobs))
    q = pd.DataFrame([r for group in results for r in group]).set_index("idx")
    m = a[
        [
            "session-id",
            "part_id",
            "scenario",
            "unix",
            "archive",
            "device_hr",
            "rmssd",
            "lf_hf",
        ]
    ].join(q)
    assert len(m) == len(q) == 14027 and np.allclose(m.base_cov, a.coverage)
    m.to_csv(out / "candidates.csv", index=False)
