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
    rows = []
    for idx, s in windows:
        if s < start or s + 240 > stop:
            continue
        i, j = t.searchsorted([s, s + 240])
        j = max(i, j - 1)
        mask = valid[i:j]
        r = rr[i:j]
        v = r[mask]
        u = t[i + 1 : j + 1][mask] - s
        coverage = v.sum() / 240000
        dif = np.diff(r)[mask[1:] & mask[:-1]]
        gap = np.diff(np.r_[0, u, 240]).max()
        ref = hr[max(0, int(s - hs)) : max(0, int(s + 240 - hs))]
        a = dict(
            row=idx,
            archive=f.name,
            coverage=coverage,
            max_gap_s=gap,
            accepted=len(v),
            detected=len(r),
            pairs=len(dif),
            device_hr=ref.mean() if len(ref) == 240 else np.nan,
            qc="low_coverage",
        )
        if coverage >= 0.7:
            a.update(hr_clean=60000 / v.mean(), ibi=v.mean(), qc="hr_only")
        if coverage >= 0.9 and len(dif) >= 100:
            a.update(
                sdnn=v.std(ddof=1),
                rmssd=np.sqrt(np.mean(dif**2)),
                sdsd=dif.std(ddof=1),
                pnn20=np.mean(abs(dif) > 20),
                pnn50=np.mean(abs(dif) > 50),
                qc="time_domain",
            )
            if gap <= 5:
                grid = np.arange(u[0], u[-1], 0.25)
                freq, power = signal.welch(
                    np.interp(grid, u, v),
                    fs=4,
                    nperseg=512,
                    nfft=2048,
                    detrend="linear",
                )

                def band(lo, hi):
                    k = (freq > lo) & (freq < hi)
                    w = np.r_[lo, freq[k], hi]
                    return np.trapezoid(np.interp(w, freq, power), w)

                lf, hf = band(0.04, 0.15), band(0.15, 0.4)
                if hf > 0:
                    a.update(
                        lf=lf,
                        hf=hf,
                        lf_hf=lf / hf,
                        lf_nu=100 * lf / (lf + hf),
                        hf_nu=100 * hf / (lf + hf),
                        qc="spectral",
                    )
        rows.append(a)
    print(f.name, len(rows), flush=True)
    return rows, dict(
        archive=f.name,
        lab=f.parent.parent.name,
        start=start,
        stop=stop,
        samples=len(x),
        windows=len(rows),
    )


if __name__ == "__main__":
    b = pd.read_csv(
        d / "00_PMV05Dataset.csv",
        usecols=[
            "Participant",
            "Lab",
            "device_id",
            "UNIX_start",
            "UNIX_end",
            "bpm",
            "rmssd",
            "lf/hf",
            "Datetime",
            "Scenario",
        ],
    )
    b = b.rename(columns={"bpm": "old_hr", "rmssd": "old_rmssd", "lf/hf": "old_lf_hf"})
    b["unix"] = b.UNIX_start.fillna(
        pd.to_datetime(b.Datetime, utc=True).astype("int64") / 1e6
    ).astype("int64")
    assert (b.unix.between(1650000000, 1670000000)).all()
    jobs = []
    for f in (d / "02 Biosignal").rglob("*.zip"):
        s = int(f.stem[:10])
        w = b[
            (b.Lab == f.parent.parent.name)
            & (b.device_id == f.stem[-6:])
            & b.unix.between(s, s + 86400)
        ]
        jobs.append((f, list(w.unix.items())))
    with ProcessPoolExecutor(4) as pool:
        results = list(pool.map(process, jobs))
    pd.DataFrame([m for _, m in results]).to_csv(out / "archives.csv", index=False)
    q = pd.DataFrame([a for rows, _ in results for a in rows]).set_index("row")
    assert q.index.is_unique
    b = b.join(q)
    b.qc = b.qc.fillna("no_full_window")
    b.to_csv(out / "all_windows.csv", index=False)
    print(b.groupby(["Lab", "qc"]).size())
