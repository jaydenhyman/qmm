"""Test the |w| < tolerance band ("no change") of the pathway weight w across many models.

Run from this folder with the PR-branch environment (plain qmm, no edge priors):
    qmm-pathway-weight/.venv/bin/python threshold_check.py

Models: every executable model in qmm-validation's qpress-reference.json and paper-fixtures.json
(each matrix once, dashed-edge fixtures and maintainer-excluded drawings left out), the bundled
snowshoe_io and mesocosm models, and the CCZ thesis model (input -> output pairs only).
For each source, one simulation of a positive press (1,000 stable draws, uniform strengths,
seed 1) is shared by every target. Pairs with more than 300 simple paths are skipped and counted.
Writes threshold-pairs.csv, one row per source -> target pair, and prints the summary.
"""

import itertools
import json
import warnings
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from qmm import get_nodes, get_simulations, import_digraph, list_to_digraph, load_digraph, pathway_effects

warnings.filterwarnings("ignore")
HERE = Path(__file__).parent
VALID = Path.home() / "Desktop/working-memory/qmm-pubs/unified-framework/repos/qmm-validation/fixtures"
CCZ = Path.home() / "Documents/Code/phd/docs/models/ccz.json"
TOLERANCES = [0.0, 0.01, 0.02, 0.05, 0.1]
N_SIM, SEED, MAX_PATHS = 1000, 1, 300
EXCLUDED = {("amnat2003_fig2_ten_variable", name) for name in "STUV"}  # per paper-fixtures _about


def models():
    seen = set()

    def new(matrix):  # fixtures repeat matrices under other labels; keep the first
        key = json.dumps(matrix)
        return not (key in seen or seen.add(key))

    for name, model in json.loads((VALID / "qpress-reference.json").read_text()).items():
        if isinstance(model, dict) and "matrix" in model and "dashed_edges" not in model:
            if new(model["matrix"]):
                yield f"qpress/{name}", list_to_digraph(model["matrix"], model["labels"])
    for group, fixtures in json.loads((VALID / "paper-fixtures.json").read_text()).items():
        if group.startswith("_"):
            continue
        excluded = set(fixtures.get("excluded_models", []))
        for name, model in fixtures.get("models", {}).items():
            if "matrix" in model and name not in excluded and (group, name) not in EXCLUDED:
                if new(model["matrix"]):
                    yield f"{group}/{name}", list_to_digraph(model["matrix"], model.get("labels"))
    yield "bundled/snowshoe_io", load_digraph("snowshoe_io")
    yield "bundled/mesocosm", load_digraph("mesocosm")
    yield "thesis/ccz", import_digraph(CCZ)


rows, skipped = [], {"too many paths": 0, "no stable draws": 0, "no path or undefined": 0}
for model, G in models():
    state, inputs, outputs = (get_nodes(G, kind) for kind in ("state", "input", "output"))
    sources, targets = (inputs, outputs) if model == "thesis/ccz" else (state + inputs, state + outputs)
    for source in sources:
        pairs = [t for t in targets if t != source and nx.has_path(G, source, t)]
        counts = {t: sum(1 for _ in itertools.islice(nx.all_simple_paths(G, source, t), MAX_PATHS + 1)) for t in pairs}
        skipped["too many paths"] += sum(count > MAX_PATHS for count in counts.values())
        pairs = [t for t in pairs if counts[t] <= MAX_PATHS]
        if not pairs:
            continue
        try:
            sims = get_simulations(G, n_sim=N_SIM, seed=SEED, perturb=(source, 1), return_samples=True)
        except (RuntimeError, ValueError):
            skipped["no stable draws"] += len(pairs)
            continue
        response = {node: i for i, node in enumerate(state + outputs)}
        for target in pairs:
            draws = pathway_effects(G, source, target, sims=sims, draws=True)
            n = draws["Path"].nunique()
            w = draws["Pathway weight"].to_numpy()[::n]
            kept = draws["Draw"].to_numpy()[::n]
            defined = ~np.isnan(w)
            if not defined.any():
                skipped["no path or undefined"] += 1
                continue
            effect = np.array([sims["effects"][k][response[target]] for k in kept[defined]])
            w = w[defined]
            row = {"model": model, "states": len(state), "source": source, "target": target, "paths": n,
                   "draws": len(w), "mixed": bool((np.abs(w) < 1 - 1e-12).any()), "min_abs_w": np.abs(w).min(),
                   "sd_w": w.std(), "sign_matches_response": np.mean(np.sign(w) == np.sign(effect))}
            for tol in TOLERANCES:
                neg, pos = (np.mean(w < 0), np.mean(w > 0)) if tol == 0 else (np.mean(w <= -tol), np.mean(w >= tol))
                row[f"neg_{tol}"], row[f"none_{tol}"], row[f"pos_{tol}"] = neg, 1 - neg - pos, pos
            rows.append(row)
    print(f"{model}: {sum(r['model'] == model for r in rows)} pairs", flush=True)

table = pd.DataFrame(rows)
table.to_csv(HERE / "threshold-pairs.csv", index=False)
mixed = table[table["mixed"]]
print(f"\n{len(table)} pairs from {table['model'].nunique()} models; {len(mixed)} mixed-sign pairs; skipped {skipped}")
print(f"sign of w equals the simulated response sign in {table['sign_matches_response'].mean():.4%} of draws")
print(f"smallest |w| in any defined draw: {table['min_abs_w'].min():.2e}")
classes = ["neg", "none", "pos"]
base = mixed[[f"{c}_0.0" for c in classes]].to_numpy().argmax(axis=1)
base_determined = mixed[[f"{c}_0.0" for c in ("neg", "pos")]].max(axis=1) >= 0.95
print("\nmixed-sign pairs | median, 90th percentile and max no-change share | no-change share / (2 tol) | "
      "largest class changes | 95% sign-determined pairs")
for tol in TOLERANCES:
    share = mixed[f"none_{tol}"]
    largest = mixed[[f"{c}_{tol}" for c in classes]].to_numpy().argmax(axis=1)
    determined = mixed[[f"neg_{tol}", f"pos_{tol}"]].max(axis=1) >= 0.95
    density = (share / (2 * tol)).median() if tol else float("nan")
    print(f"tol {tol:<4} | {share.median():.3f}, {share.quantile(0.9):.3f}, {share.max():.3f} | {density:.2f} | "
          f"{(largest != base).sum()} of {len(mixed)} | {determined.sum()} (was {base_determined.sum()})")
size = mixed.groupby(pd.cut(mixed["paths"], [1, 3, 10, 30, 100, MAX_PATHS]), observed=True)
print("\nby number of paths (mixed pairs): pairs, median sd of w, median no-change share at 0.05")
print(size.agg(pairs=("sd_w", "size"), sd_w=("sd_w", "median"), none_05=("none_0.05", "median")).to_string())
