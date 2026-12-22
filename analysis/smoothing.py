"""Five-minute centered means within contiguous valid runs. Never fill gaps."""
import pandas as pd

SIGNALS = ["skin_c", "tonic_us", "hr_bpm"]


def smooth(frame, split=None):
    """Treat split as an additional time boundary for early-window analyses."""
    x = frame.copy()
    minute = x.minute.astype(int)
    assert not x.duplicated(["session_id","minute"]).any()
    assert x.groupby("session_id").minute.apply(lambda s:s.astype(int).is_monotonic_increasing).all()
    boundary = x.session_id.ne(x.session_id.shift()) | minute.diff().ne(1)
    if split is not None:
        boundary |= minute.eq(split)
    for k in SIGNALS:
        v = pd.to_numeric(x[k],errors="raise").astype(float)
        groups = (boundary | v.isna() | v.shift().isna()).cumsum()
        z = v.groupby(groups).rolling(5,center=True,min_periods=1).mean().droplevel(0)
        x[k] = z.reindex(x.index)
        assert v.isna().equals(x[k].isna())
    return x
