"""Check the unrestricted estimates and the three nested sensitivity subsets."""
from pathlib import Path
import numpy as np
import pandas as pd

base = Path(__file__).parent
out = base.parent / "results"
results = pd.read_csv(out / "pmv_contrasts.csv")
sizes = pd.read_csv(out / "pmv_sizes.csv")
pairs = pd.read_csv(out / "pmv_pairs.csv")
assert sizes.sessions.tolist() == [88,81,78,47]
assert sizes.votes.tolist() == [83,78,75,44]
assert pairs.loc[pairs.outcome == "Thermal preference vote","T24"].tolist() == [11,11,11,5]
assert len(results) == 168
assert not results.duplicated(["filter","Outcome","Contrast"]).any()
assert (results["95% CI low"] <= results["Model estimate"]).all()
assert (results["95% CI high"] >= results["Model estimate"]).all()
keys = ["Outcome","Comparison","Contrast"]
main = pd.read_csv(out / "session/all_contrasts.csv").set_index(keys)
full = results[results["filter"]=="all"].set_index(keys)
for col in ["Model estimate","95% CI low","95% CI high","Model Holm p"]:
    np.testing.assert_allclose(full[col], main.loc[full.index,col],atol=1e-6,rtol=1e-5)
print("Verified 168 contrasts including all 42 unrestricted estimates against the primary results.")
