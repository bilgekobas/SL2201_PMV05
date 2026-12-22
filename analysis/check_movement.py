"""Independently recover the nine candidate intervals from the 44 E4 archives."""
from pathlib import Path
import pandas as pd
import numpy as np
import zipfile
from numpy.lib.stride_tricks import sliding_window_view as slide
root = Path(__file__).resolve().parents[1]
ledger = pd.read_csv(root / 'analysis/primary/breaks.csv')
sessions = pd.read_csv(root / 'metadata/sessions.csv')
d = pd.read_csv(root / 'data/minutes.csv').merge(sessions[['session_id', 'actual_start', 'session_date']], on='session_id', validate='many_to_one')
d['local_time'] = pd.to_datetime(d.session_date + ' ' + d.actual_start) + pd.to_timedelta(d.minute, unit='min')
d['valid_session'] = d.source_rows.gt(0).astype(int)
d['exclude_buffered'] = 1 - d.valid_session
for r in ledger.query("source=='recorded'").itertuples():
    d.loc[d.session_id.eq(r.session_id) & d.minute.between(r.first_min - 1, r.last_min + 2), 'exclude_buffered'] = 1
d['stamp'] = d.local_time.dt.tz_localize('Europe/Berlin').astype('datetime64[ns, Europe/Berlin]').astype('int64') // 10 ** 9
d['date'] = d.local_time.dt.strftime('%Y%m%d')
files = sorted((root / 'data/raw/empatica_e4').glob('SL2201_E4_*.zip'))
assert len(files) == d.date.nunique() == 44
out = []
for archive, (day, rows) in zip(files, d.groupby('date')):
    with zipfile.ZipFile(archive) as z:
        a = pd.read_csv(z.open('ACC.csv'), header=None, skipinitialspace=True).values
    assert a[1, 0] == 32
    mag = np.linalg.norm(a[2:], axis=1) / 64
    for sid, g in rows.groupby('session_id'):
        assert np.array_equal(g.minute, np.arange(180))
        n = int(g.stamp.iloc[0] - a[0, 0]) * 32
        y = np.full(10800 * 32, np.nan)
        lo = max(-n, 0)
        hi = min(len(y), len(mag) - n)
        y[lo:hi] = mag[n + lo:n + hi]
        amp = np.ptp(y.reshape(-1, 32), axis=1)
        active = slide(amp >= 0.3, 6).sum(axis=1)
        j = np.flatnonzero(active >= 4)
        x = slide(y, 192)[j * 32]
        x = x - x.mean(axis=1, keepdims=True)
        f = np.fft.rfftfreq(640, 1 / 32)
        p = abs(np.fft.rfft(x * np.hanning(192), n=640)) ** 2
        band = (f >= 1.4) & (f <= 2.3)
        peak = f[band][p[:, band].argmax(axis=1)]
        share = p[:, band].sum(axis=1) / p[:, f >= 0.5].sum(axis=1)
        ac = np.stack([(x[:, k:] * x[:, :-k]).sum(1) / np.sqrt((x[:, k:] ** 2).sum(1) * (x[:, :-k] ** 2).sum(1)) for k in range(14, 24)], axis=1).max(1)
        out.append(pd.DataFrame(dict(session_id=sid, sec=j, active=active[j], hz=peak, share=share, ac=ac)))
        d.loc[g.index, 'valid_sec'] = np.isfinite(amp).reshape(-1, 60).sum(axis=1)
        d.loc[g.index, 'active_sec'] = (amp >= 0.3).reshape(-1, 60).sum(axis=1)
w = pd.concat(out).dropna().reset_index(drop=True)

def detect(n=5, p=0.25, c=0.3):
    a = w[(w.active >= n) & (w.share >= p) & (w.ac >= c)].copy()
    a['bout'] = (a.session_id.ne(a.session_id.shift()) | a.sec.diff().gt(6)).cumsum()
    t = a.groupby(['session_id', 'bout']).agg(start=('sec', 'min'), end=('sec', 'max'), windows=('sec', 'size'), frequency=('hz', 'median'), power=('share', 'max'), autocorr=('ac', 'max')).reset_index()
    t.end += 6
    t['duration'] = t.end - t.start
    t['minute'] = t.start // 60
    t = t.merge(d[['session_id', 'minute', 'local_time', 'valid_session']], on=['session_id', 'minute'])
    t['time'] = pd.to_datetime(t.local_time) + pd.to_timedelta(t.start % 60, unit='s')
    return t
t = detect()

def screen(n):
    a = []
    for sid, g in t[t.windows >= n].groupby('session_id'):
        x = d[d.session_id == sid].reset_index()
        for i, r in g.iterrows():
            for j, s in g[(g.start >= r.end + 45) & (g.start <= r.start + 900)].iterrows():
                l = r.minute
                h = (s.end - 1) // 60
                if l < 5 or h > 174 or max(r.windows, s.windows) < 5:
                    continue
                y = x.loc[l:h]
                if not (y.exclude_buffered.eq(0).all() and x.loc[l - 2:h + 2].valid_session.eq(1).all() and y.valid_sec.eq(60).all() and (y.active_sec.mean() >= 20)):
                    continue
                a.append((sid, l, h, r.time, s.time + pd.Timedelta(seconds=s.duration), r.windows, s.windows, r.duration, s.duration, round(y.active_sec.mean(), 1), min(r.windows, s.windows), r.windows + s.windows))
    out = pd.DataFrame(a, columns='session_id first_min last_min start end_exclusive win1 win2 seconds1 seconds2 active_sec_per_min weaker total'.split())
    if not len(out):
        return out
    used = set()
    keep = []
    for i, r in out.sort_values(['weaker', 'total'], ascending=False).iterrows():
        keys = {(r.session_id, k) for k in range(r.first_min, r.last_min + 1)}
        if keys & used:
            continue
        keep.append(i)
        used.update(keys)
    return out.loc[sorted(keep)].reset_index(drop=True)
p = screen(3)
p['tier'] = np.where(p.weaker >= 5, 'paired', 'possible')
p['source'] = 'accelerometer_' + p.tier
cols = ['session_id', 'first_min', 'last_min', 'source']
pd.testing.assert_frame_equal(p[cols], ledger[ledger.source != 'recorded'][cols].reset_index(drop=True))
print('Verified all nine candidate intervals from raw ACC.')
