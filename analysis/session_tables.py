"""Combine current model and paired results before PMV and figure checks."""
from paper import load, out, pd, save

model = pd.read_csv(out / "session_contrasts.csv")
paired = pd.read_csv(out / "session_effects.csv")
combined = model.merge(paired, on=["Family","Outcome","Comparison","Contrast"],
                       how="left", validate="one_to_one")
save(combined, "all_contrasts")
_, q, _ = load()
counts = q.melt(id_vars=["scenario"],value_vars=["tsv","tcv","tpv"],
                var_name="vote",value_name="score")
save(counts.groupby(["vote","scenario","score"]).size().reset_index(name="count"),"vote_counts")
