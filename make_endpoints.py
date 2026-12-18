"""Table of observed matched differences at 27M and 125M on the Pile (endpoint_table.tex), from data/matched_input.csv.
Score: constrained minus the standard network of the same dataset, size and seed (settings of a mechanism averaged first),
then the mean over seeds and datasets. Perplexity ratio: exp of the mean difference in log perplexity on the reading texts."""
from pathlib import Path
import numpy as np, pandas as pd
H = Path(__file__).resolve().parent
m = pd.read_csv(H / "data/matched_input.csv"); m = m[m.corpus == "pile"]
assert (m[m.axis == "reading"].ppl_set == "common").all()
def delta(d, col):
    a = d.groupby(["dataset", "axis", "size", "seed", "ptype"])[col].mean().unstack("ptype")
    return a.drop(columns="vanilla").sub(a.vanilla, axis=0).stack().rename("d").reset_index()
s = delta(m, "score").groupby(["ptype", "axis", "size"]).d.mean()
p = np.exp(delta(m[m.axis == "reading"].assign(lp=lambda x: np.log(x.perplexity)), "lp").groupby(["ptype", "size"]).d.mean())
f = lambda v: f"${v:+.3f}$".replace("0.", ".")
rows = [f"{lab} & " + " & ".join([f(s[t, a, z]) for a in ("reading", "brain") for z in ("27M", "125M")] + [f"{p[t, z]:.2f}" for z in ("27M", "125M")]) + r" \\"
        for t, lab in (("alibi", "ALiBi"), ("forgetting", "Forgetting gate"), ("stickbreaking", "Stick-breaking"), ("noisy", "Noisy attention"), ("ngram", "Hard window"))]
(H / "endpoint_table.tex").write_text("\n".join(rows) + "\n"); print(*rows, sep="\n")
