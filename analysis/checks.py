from paper import a, key, load, np, out, pd, phys, save, votes
from scipy.stats import t

d, q, fr = load()
rows = []
for k in phys:
    for variant in (
        ["pulse", "device"]
        if k == "hr-clean"
        else [1, 3, 5]
        if k == "rmssd"
        else ["exclude first", "heterogeneous"]
    ):
        sub = d.copy()
        if variant in ["device", "pulse"]:
            sub[k] = sub[variant]
        if k == "rmssd":
            sub = sub.join(fr.groupby(key)[k].count().rename("n"), on=key).query(
                "n>=@variant"
            )
        sub = sub.dropna(subset=[k])
        if variant == "exclude first":
            sub = sub[sub.order > 1]
        x = np.array(
            [
                a.mixed.row(s, h == "Afternoon", o, True)
                for s, h, o in zip(sub.scenario, sub.cluster, sub.order)
            ]
        )
        if variant == "exclude first":
            x = np.delete(x, 5, axis=1)
        assert np.linalg.matrix_rank(x) == x.shape[1]
        y = a.m.response_transform(k, sub[k].to_numpy())
        person = sub["part-id"].to_numpy()
        if variant == "heterogeneous":
            b, c, *_ = a.module(24).hetero(
                x, y, sub.scenario.to_numpy(), person, sub.visit.to_numpy()
            )
        else:
            b, c, _ = a.mixed.gaussian(x, y, person, sub.visit.to_numpy())
        for comp, pair, w in a.mixed.contrasts(True):
            if comp not in ["Scenario", "Time within scenario"]:
                continue
            if variant == "exclude first":
                w = np.delete(w, 5)
            v = a.m.effect(
                (b, c),
                w,
                np.exp if k in a.paired.LOG else np.asarray,
                t.ppf(0.975, len(np.unique(person)) - 1),
            )
            rows.append([k, variant, len(sub), comp, pair, *v])
save(
    pd.DataFrame(
        rows, columns=["key", "variant", "sessions", "comparison", "pair", "estimate", "low", "high"]
    ),
    "sensitivity",
)
r = pd.read_csv(out / "all_contrasts.csv")
assert len(r.query("Family=='Questionnaire' and Comparison=='Scenario'")) == 18
assert len(r.query("Family=='Physiology' and Comparison=='Scenario'")) == 24
assert set(r.Outcome) == set(phys.values()) | set(votes.values())
assert len(fr) == 14878 and fr.device.count() == 14875 and d.device.count() == 88
assert not q.duplicated(key).any()
counts = pd.read_csv(out / "vote_counts.csv")
assert counts.groupby("vote")["count"].sum().eq(83).all()
assert len(pd.read_csv(out / "categorical.csv")) == 1440
print(fr[list(phys) + ["device"]].count())
print(q.groupby("scenario").tpv.apply(lambda x: (x < 0).sum()))
print(d.groupby("scenario").size())
