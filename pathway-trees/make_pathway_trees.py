"""Render the qmm-plotting pathway breakdown tree for three models with the pathway-weight branch of qmm.

Run from this folder with the worktree's environment:
    qmm-pathway-weight/.venv/bin/python make_pathway_trees.py [--two-panel | --cases] [name ...]

It runs the notebook's own code (cells 1, 5, 6, 10 and 12 of
~/Documents/Code/qmm-plotting/qmm-plotting.ipynb, read only) with the settings below.
qmm 0.7.0 removed the Contribution column the notebook reads, so two lines are adapted:
the no-effect check uses Undefined, and branches are ranked by table order, which is mean
absolute share. The bar chart in cell 10 is not drawn.

By default the right side is one panel of signed shares, s_p = e_p / sum_q |e_q| in [-1, 1],
with Remaining as the summed s_p of the omitted paths and Cumulative effect as the pathway
weight w from pathway_effects(..., draws=True). Boxes are coloured by the more frequent nonzero
sign (grey when always zero), and each row is labelled with its percent of draws positive,
negative and zero; files end in -signed. The tree on the left is
the notebook's code unchanged. --two-panel draws the notebook's Sign and Contribution panels.

--cases has five columns. Share: box plot of each pathway's signed share over the stable draws where
it is present. Magnitude: mean |share| over the same draws (bars; they need not add to 1). Sign: the
pathway's class from qmm's weighted_paths in every alternative model that holds it: Positive or
Negative when the weight is +1 or -1, Zero when the complementary subsystem has no feedback (absolute
feedback 0), Ambiguous otherwise or when models disagree. Presence: percent of pooled stable draws
whose sampled structure holds every link of the pathway. Branches are dashed from their first
uncertain link on. The last row is the pathway weight w over all draws as a stacked bar: Negative
(w <= -0.05, red), Neutral (|w| < 0.05, grey) and Positive (w >= 0.05, blue); its Sign is Positive
or Negative when every non-Zero pathway has that class, Zero when all are Zero, else Ambiguous.
Files end in -cases. demo-all is a small model built to show every case (demo-all-cases.json, beside
this script). Its dashed links set inclusion probabilities, which only qmm's edge-priors branch
honours, so run it with such a qmm first on PYTHONPATH; the script stops if qmm would ignore them.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

NOTEBOOK = Path.home() / "Documents/Code/qmm-plotting/qmm-plotting.ipynb"
OUT = Path(__file__).parent / "figures"
CCZ = Path.home() / "Documents/Code/phd/docs/models/ccz.json"
DEMO = Path(__file__).parent / "demo-all-cases.json"
TOLERANCE = 0.05  # |w| below this is Neutral in the --cases weight bar
SIGN_COLOURS = {"Negative": "#b2182b", "Neutral": "#bdbdbd", "Positive": "#2166ac"}
MODELS = {
    "snowshoe-io-Inp1-Out1": ('load_digraph("snowshoe_io")', "Inp1", "Out1"),
    "mesocosm-P-C1": ('load_digraph("mesocosm")', "P", "C1"),
    "ccz-P6-Xp": (f'import_digraph("{CCZ}")', "P6", "Xp"),
    "demo-all": (f'import_digraph("{DEMO}")', "I", "O"),
}
SETTINGS = """
G = {load}
press = [("{source}", 1)]
observe = []
n_sim, seed, dist = 10000, 1, "uniform"
pathway = "ensemble"
source, target = "{source}", "{target}"
paths_shown = 10
route_view = "tree"
route_names = "ids"
"""
SHARE_LABEL = """
def share_label(value):
    \"\"\"Percent of draws positive, negative and zero, largest first; a category at exactly 0% is left out.\"\"\"
    parts = [(np.mean(value > 0), "Positive"), (np.mean(value < 0), "Negative"), (np.mean(value == 0), "No effect")]
    parts = sorted([part for part in parts if part[0] > 0], key=lambda part: -part[0])
    text = lambda f: "<1%" if f < 0.005 else ">99%" if 0.995 <= f < 1 else f"{f:.0%}"
    return ", ".join(f"{text(f)} {name}" for f, name in parts)


"""
# Replaces everything in plot_pathways after the tree: one signed-share panel and a sign label per row.
SIGNED_PANEL = """    line = {"color": "black", "linewidth": 0.75}
    panel.axvline(0, color="0.6", linewidth=0.75, zorder=0)
    boxes = panel.boxplot(values, orientation="horizontal", positions=y, widths=0.5, whis=(5, 95), showfliers=False,
                          showcaps=False, manage_ticks=False, patch_artist=True, medianprops=dict(line),
                          boxprops={"edgecolor": "black", "linewidth": 0.75}, whiskerprops=dict(line))
    for box, kind, row in zip(boxes["boxes"], kinds, y):
        box.set_facecolor(colours[kind])
        if kind == "No effect":
            panel.add_patch(Rectangle((-0.03, row - 0.25), 0.06, 0.5, facecolor=grey, edgecolor="black", linewidth=0.75))
    for artist in panel.lines + panel.patches:
        artist.set_clip_on(False)
    if exact.any():
        panel.plot(np.full(exact.sum(), 1.07), y[exact], "*", color="black", markersize=6, markeredgewidth=0, clip_on=False)
    for text, row in zip(labels, y):
        panel.text(1.15, row, text, va="center")
    panel.set(xlim=(-1, 1), ylim=tree.get_ylim(), yticks=[], xticks=[-1, -0.5, 0, 0.5, 1],
              xlabel="Share of summed absolute effects")
    panel.spines[["top", "right", "left"]].set_visible(False)
    heading = (0.68 + height) / (height + 1.0)
    fig.text(0, heading, "Pathway", va="bottom")
    fig.text((panel_left + axis_width) / fig_width, heading, "Signed share", ha="center", va="bottom")
    fig.text((panel_left + 2.15 * axis_width) / fig_width, heading, "Sign across draws", va="bottom")
    entries = [("Positive", "Mostly positive"), ("Negative", "Mostly negative")]
    if "No effect" in kinds:
        entries.append(("No effect", "No effect"))
    if any(len(route) > 1 for route in routes):
        entries += [(">", "Positive link"), ("o", "Negative link")]
    if any(link in varying for route in routes for link in zip(route, route[1:])):
        entries.append(("--", "Uncertain link"))
    if exact.any():
        entries.append(("*", "Sign determined"))
    key(fig, entries, fig_width + 0.3, height + 0.6, "upper left")
    return route_width
"""
# Replaces everything in plot_pathways after the tree for --cases.
CASES_PANEL = """    from matplotlib.patches import Patch
    from matplotlib.transforms import blended_transform_factory
    line = {"color": "black", "linewidth": 0.75}
    panel.axvline(0, color="0.6", linewidth=0.75, zorder=0)
    panel.boxplot(values, orientation="horizontal", positions=y[:n], widths=0.5, whis=(5, 95), showfliers=False,
                  showcaps=False, manage_ticks=False, medianprops=line, boxprops=line, whiskerprops=line)
    for artist in panel.lines:
        artist.set_clip_on(False)
    panel.set(xlim=(-1, 1), xticks=[-1, -0.5, 0, 0.5, 1])
    top = 0.5 if max(magnitudes) <= 0.5 else 1
    magnitude.barh(y[:n], magnitudes, height=0.5, color="0.6", linewidth=0)
    magnitude.set(xlim=(0, top), xticks=[0, top / 2, top])
    for ax in (panel, magnitude):
        ax.set(ylim=(n - 0.5, -0.5), yticks=[])
        ax.spines[["top", "right", "left"]].set_visible(False)
    summary.set(xlim=(0, 1), ylim=tree.get_ylim())
    summary.axis("off")
    edge, span = 0, magnitude_left + axis_width - panel_left
    for (share, name, _), text in zip(bins, percents):
        summary.barh(y[-1], share, left=edge, height=0.6, color=sign_colours[name], linewidth=0)
        if share * span > width([text]) + 0.04:
            summary.text(edge + share / 2, y[-1], text, ha="center", va="center",
                         color="black" if name == "Neutral" else "white")
        elif share:
            summary.text(edge + share / 2, y[-1] - 0.35, text, ha="center", va="bottom")
        edge += share
    summary.legend(handles=[Patch(color=sign_colours[name], label=label) for _, name, label in bins], ncol=3,
                   loc="upper left", bbox_to_anchor=(0, y[-1] + 0.4), frameon=False, handlelength=1, handleheight=1,
                   handletextpad=0.4, columnspacing=1.2, borderaxespad=0,
                   bbox_transform=blended_transform_factory(summary.transAxes, summary.transData))
    columns = blended_transform_factory(fig.transFigure, summary.transData)
    for row, kind, text in zip(y, kinds, presence):
        summary.text(sign_left / fig_width, row, kind, va="center", transform=columns)
        summary.text((presence_left + width(presence + ["Presence"])) / fig_width, row, text, ha="right", va="center",
                     transform=columns)
    heading = (0.68 + height) / (height + 1.0)
    fig.text(0, heading, "Pathway", va="bottom")
    fig.text((panel_left + axis_width) / fig_width, heading, "Share", ha="center", va="bottom")
    fig.text((magnitude_left + axis_width / 2) / fig_width, heading, "Magnitude", ha="center", va="bottom")
    fig.text(sign_left / fig_width, heading, "Sign", va="bottom")
    fig.text(presence_left / fig_width, heading, "Presence", va="bottom")
    entries = [("Note", r"Share: $e_p\\,/\\,\\Sigma_q|e_q|$ in draws holding the pathway"),
               ("Note", "Magnitude: mean |share| in those draws"),
               ("Note", "Sign: from the model structure (weighted_paths)"),
               ("Note", "    Positive, Negative: same sign for all strengths"),
               ("Note", "    Ambiguous: sign depends on strengths"),
               ("Note", "    Zero: no feedback off the path, no effect"),
               ("Note", "Presence: percent of stable draws holding the pathway"),
               ("Note", "Weight: w = sum of shares in each draw")]
    if any(len(route) > 1 for route in routes):
        entries += [(">", "Positive link"), ("o", "Negative link")]
    if any(link in varying for route in routes for link in zip(route, route[1:])):
        entries.append(("--", "Uncertain link"))
    key(fig, entries, fig_width + 0.3, height + 0.6, "upper left")
    return route_width
"""


def patch(code, old, new):
    assert code.count(old) == 1, old
    return code.replace(old, new)


def sign_classes(G, source, target, paths):
    """Each path's sign class from weighted_paths in every alternative model that holds it (see --cases)."""
    import networkx as nx
    from qmm import path_metrics, weighted_paths
    from qmm.core.helper import get_dashed_alternatives
    found = {}
    for model in get_dashed_alternatives(G):
        if not nx.has_path(model, source, target):
            continue
        absolute = dict(path_metrics(model, source, target)[["Path", "Absolute feedback"]].values)
        for path, weight in weighted_paths(model, source, target)[["Path", "Weight"]].values:
            found.setdefault(tuple(path), set()).add("Zero" if absolute[path] == 0 else "Positive" if weight == 1
                                                     else "Negative" if weight == -1 else "Ambiguous")
    return [found[tuple(path)].pop() if len(found[tuple(path)]) == 1 else "Ambiguous" for path in paths]


def signed_rows(ns, source, target):
    """Rows of the signed panel, built from the notebook's terms and checked against pathway_effects(draws=True)."""
    np, paths, kept = ns["np"], ns["paths"], ns["population"]
    effects = ns["terms"][kept]
    shares = effects / np.abs(effects).sum(axis=1, keepdims=True)
    draws = ns["pathway_effects"](ns["graph"], source, target, observe=ns["observe_text"], sims=ns["sims"], draws=True)
    n = len(paths)
    assert (draws["Draw"].to_numpy()[::n] == np.flatnonzero(kept)).all()
    assert list(draws["Path"][:n]) == [tuple(path) for path in paths]
    weight = draws["Pathway weight"].to_numpy()[::n]
    assert not np.isnan(weight).any()
    share_gap = np.abs(shares - draws["Share"].to_numpy().reshape(-1, n)).max()
    weight_gap = np.abs(shares.sum(axis=1) - weight).max()
    present = draws["Present"].to_numpy().reshape(-1, n)
    assert (shares[~present] == 0).all()
    values = [shares[:, j] for j in ns["columns"]]
    here = [present[:, j] for j in ns["columns"]]
    names = [" → ".join(path) for path in ns["shown"]["Path"]]
    if ns["omitted"]:
        values.append(shares[:, ns["omitted"]].sum(axis=1))
        here.append(present[:, ns["omitted"]].any(axis=1))
        names.append(f"Remaining {len(ns['omitted'])} pathways")
    partition_gap = np.abs(np.sum(values, axis=0) - weight).max()
    values.append(weight)
    here.append(np.ones(len(weight), dtype=bool))
    names.append("Cumulative effect (pathway weight)")
    assert max(share_gap, weight_gap, partition_gap) <= 1e-9, (share_gap, weight_gap, partition_gap)
    assert np.all(np.abs(shares) <= 1) and all(np.all(np.abs(value) <= 1 + 1e-12) for value in values)
    print(f"  checks: max |s_p - Share| {share_gap:.1e}, max |sum s_p - w| {weight_gap:.1e}, "
          f"max |rows - w| {partition_gap:.1e}, all s_p in [-1, 1], absent paths exactly 0, {len(weight)} draws")
    return names, values, here


mode = "two-panel" if "--two-panel" in sys.argv else "cases" if "--cases" in sys.argv else "signed"
names = [arg for arg in sys.argv[1:] if not arg.startswith("--")] or ["snowshoe-io-Inp1-Out1", "mesocosm-P-C1", "ccz-P6-Xp"]
cells = ["".join(cell["source"]) for cell in json.loads(NOTEBOOK.read_text())["cells"]]
setup = patch(cells[1], "%matplotlib inline\n", "")
setup = patch(setup, "from matplotlib_inline.backend_inline import set_matplotlib_formats\n", "")
setup = patch(setup, 'set_matplotlib_formats("retina")\n', "")
press = patch(cells[10], "    plot_bars(signs, certain)", "    pass")
pathways = patch(cells[12], 'if not table["Contribution"].any():', 'if (table["Undefined"] == 1).all():')
pathways = patch(pathways, 'zip(shown["Path"], shown["Contribution"])', 'zip(shown["Path"], -np.arange(len(shown)))')
plotting = cells[6]
if mode == "cases":
    pathways = patch(pathways, "    plot_pathways(shown, shown_shares, total, path_certain, total_certain, varying, remaining)",
                     "    pass")
    plotting = patch(plotting, '        elif kind in ("+", "_", "*"):',
                     '        elif kind == "Note":\n'
                     '            pass\n'
                     '        elif kind in ("+", "_", "*"):')
    tree = plotting[plotting.index("def plot_pathways("):plotting.index("    summary_signs = ")]
    tree = patch(tree, "def plot_pathways(table, shares, total, certain, total_certain, varying, remaining=None):",
                 "def plot_cases(table, values, magnitudes, kinds, presence, bins, percents, sign_colours, varying):\n"
                 "    remaining = None")
    tree = patch(tree, '    summaries = ["Cumulative effect"]\n', '    summaries = ["Weight"]\n')
    # Leave room for the axes between the pathway rows and the weight bar.
    tree = patch(tree, "    y = np.append(np.arange(n), n + 0.25 + np.arange(len(summaries)))\n",
                 "    y = np.append(np.arange(n), n + 1.6 + np.arange(len(summaries)))\n")
    tree = patch(tree, "    sign_left = route_width + 0.25\n    contribution_left = sign_left + axis_width + 0.5\n"
                 "    fig_width = contribution_left + axis_width\n",
                 "    width = lambda texts: max(TextPath((0, 0), text, size=10).get_extents().width / 72 for text in texts if text)\n"
                 "    panel_left = route_width + 0.25\n"
                 "    magnitude_left = panel_left + 2 * axis_width + 0.45\n"
                 "    sign_left = magnitude_left + axis_width + 0.3\n"
                 "    presence_left = sign_left + width(kinds + [\"Sign\"]) + 0.3\n"
                 "    fig_width = presence_left + width(presence + [\"Presence\"]) + 0.1\n")
    tree = patch(tree, "    bars = fig.add_axes([sign_left / fig_width, bottom, axis_width / fig_width, tall])\n"
                 "    contribution = fig.add_axes([contribution_left / fig_width, bottom, axis_width / fig_width, tall])\n",
                 "    rows_bottom, rows_tall = bottom + (y[-1] + 1 - n) * row_height / (height + 1.0), n * row_height / (height + 1.0)\n"
                 "    panel = fig.add_axes([panel_left / fig_width, rows_bottom, 2 * axis_width / fig_width, rows_tall])\n"
                 "    magnitude = fig.add_axes([magnitude_left / fig_width, rows_bottom, axis_width / fig_width, rows_tall])\n"
                 "    summary = fig.add_axes([panel_left / fig_width, bottom, (magnitude_left + axis_width - panel_left) / fig_width,\n"
                 "                            tall])\n")
    # Dash every segment from the first uncertain link on.
    tree = patch(tree, 'linestyle="--" if link in varying else "-"))',
                 'linestyle="--" if set(zip(routes[first][:k], routes[first][1:k + 1])) & varying else "-"))')
    plotting += "\n\n" + tree + CASES_PANEL
elif mode == "signed":
    pathways = patch(pathways, "    plot_pathways(shown, shown_shares, total, path_certain, total_certain, varying, remaining)",
                     "    pass")
    tree = plotting[plotting.index("def plot_pathways("):plotting.index("    summary_signs = ")]
    tree = patch(tree, "def plot_pathways(table, shares, total, certain, total_certain, varying, remaining=None):",
                 "def plot_signed(table, values, kinds, exact, varying, remaining=None):")
    tree = patch(tree, "    sign_left = route_width + 0.25\n    contribution_left = sign_left + axis_width + 0.5\n"
                 "    fig_width = contribution_left + axis_width\n",
                 "    labels = [share_label(value) for value in values]\n"
                 "    label_width = max(TextPath((0, 0), text, size=10).get_extents().width / 72 for text in labels)\n"
                 "    panel_left = route_width + 0.25\n    fig_width = panel_left + 2.15 * axis_width + label_width + 0.1\n")
    tree = patch(tree, "    bars = fig.add_axes([sign_left / fig_width, bottom, axis_width / fig_width, tall])\n"
                 "    contribution = fig.add_axes([contribution_left / fig_width, bottom, axis_width / fig_width, tall])\n",
                 "    panel = fig.add_axes([panel_left / fig_width, bottom, 2 * axis_width / fig_width, tall])\n")
    plotting += "\n\n" + SHARE_LABEL + tree + SIGNED_PANEL

for name in names:
    load, source, target = MODELS[name]
    if name == "demo-all":
        import qmm.core.helper
        print(f"qmm from {Path(qmm.core.helper.__file__).parents[1]}")
        if not hasattr(qmm.core.helper, "_inclusion_probabilities"):
            sys.exit("demo-all sets edge inclusion probabilities; this qmm would ignore them (use qmm's edge-priors branch)")
    ns = {}
    for code in (setup, SETTINGS.format(load=load, source=source, target=target), cells[5], plotting, press, pathways):
        exec(code, ns)
    np = ns["np"]
    print(f"{name}: {source} -> {target}, {len(ns['table'])} paths")
    path = OUT / f"pathway-tree-{name}.png"
    if mode == "cases":
        rows, values, present = signed_rows(ns, source, target)
        assert not ns["omitted"]  # ponytail: --cases has no Remaining row; add one before using it on a model with more paths
        weight, values, present = values[-1], values[:-1], present[:-1]
        kinds = sign_classes(ns["G"], source, target, ns["shown"]["Path"])
        drawn = [("Zero" if not v[h].any() else "Positive" if (v[h] > 0).all() else "Negative" if (v[h] < 0).all()
                  else "Ambiguous") for v, h in zip(values, present)]
        assert drawn == kinds, (drawn, kinds)  # the draws agree with the structure
        signed = {kind for kind in kinds if kind != "Zero"}
        kinds.append("Zero" if not signed else signed.pop() if signed <= {"Positive"} or signed <= {"Negative"} else "Ambiguous")
        shown = [value[here] for value, here in zip(values, present)]
        magnitudes = [np.abs(value).mean() for value in shown]
        presence = [f"{here.mean():.0%}" for here in present] + [""]
        assert np.allclose([here.mean() for here in present], ns["shown"]["Present"])
        bins = [(np.mean(weight <= -TOLERANCE), "Negative", f"Negative, w ≤ −{TOLERANCE}"),
                (np.mean(np.abs(weight) < TOLERANCE), "Neutral", f"Neutral, |w| < {TOLERANCE}"),
                (np.mean(weight >= TOLERANCE), "Positive", f"Positive, w ≥ {TOLERANCE}")]
        percents = np.floor([100 * share for share, _, _ in bins]).astype(int)
        for i in np.argsort([int(100 * share) - 100 * share for share, _, _ in bins])[:100 - percents.sum()]:
            percents[i] += 1  # largest remainders, so the labels add up to 100
        assert percents.sum() == 100
        ns["plot_cases"](ns["shown"], shown, magnitudes, kinds, presence, bins, [f"{p}%" for p in percents],
                         SIGN_COLOURS, ns["varying"])
        if name == "demo-all":
            assert {"Positive", "Negative", "Zero", "Ambiguous"} <= set(kinds[:-1]), kinds
            assert any(0 < here.mean() < 1 for here in present) and (weight > 0).any() and (weight < 0).any()
        codes = np.array(ns["sims"]["structures"])[ns["population"]]
        for bit, group in enumerate(ns["sims"]["interactions"]):
            print(f"  {' and '.join(f'{u}→{v}' for u, v in group)}: inclusion {ns['G'].edges[group[0]].get('inclusion')}, "
                  f"present in {np.mean(codes >> bit & 1):.1%} of stable draws")
        print("  | Row | Sign | Presence | Magnitude | Median share | % positive | % negative |")
        for row, value, magnitude, kind, here in zip(rows, shown, magnitudes, kinds, present):
            print(f"  | {row} | {kind} | {100 * here.mean():.1f}% | {magnitude:.3f} | {np.median(value):.3f} | "
                  f"{100 * np.mean(value > 0):.1f} | {100 * np.mean(value < 0):.1f} |")
        print(f"  w: {kinds[-1]}, {100 * np.mean(weight > 0):.1f}% > 0, {100 * np.mean(weight < 0):.1f}% < 0; "
              + ", ".join(f"{100 * share:.1f}% {label}" for share, _, label in bins) + f" (labels {list(percents)})")
        path = path.with_name(path.stem + "-cases.png")
    elif mode == "signed":
        rows, values, _ = signed_rows(ns, source, target)
        kinds = ["No effect" if not value.any() else "Positive" if np.mean(value > 0) >= np.mean(value < 0)
                 else "Negative" for value in values]
        exact = np.array([path in ns["path_certain"] for path in ns["shown"]["Path"]]
                         + [False] * bool(ns["omitted"]) + [ns["total_certain"]])
        remaining = (None, len(ns["omitted"])) if ns["omitted"] else None
        route_width = ns["plot_signed"](ns["shown"], values, kinds, exact, ns["varying"], remaining)
        print(f"  route width {route_width:.4f} in")
        print("  | Row | Median s_p | % positive | % negative | % no effect | Box colour | Label |")
        for row, value, kind, star in zip(rows, values, kinds, exact):
            print(f"  | {row}{' ★' if star else ''} | {np.median(value):.3f} | {100 * np.mean(value > 0):.1f} | "
                  f"{100 * np.mean(value < 0):.1f} | {100 * np.mean(value == 0):.1f} | {kind} | {ns['share_label'](value)} |")
        path = path.with_name(path.stem + "-signed.png")
    ns["plt"].gcf().savefig(path, dpi=300, bbox_inches="tight")
    ns["plt"].close("all")
    print(f"  wrote {path}")
