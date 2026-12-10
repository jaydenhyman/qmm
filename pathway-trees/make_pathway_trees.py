r"""Render the qmm-plotting pathway breakdown tree for three models with the pathway-weight branch of qmm.

Run from this folder with the worktree's environment:
    qmm-pathway-weight/.venv/bin/python make_pathway_trees.py [--two-panel | --cases] [name ...]

It runs the notebook's own code (cells 1, 5, 6, 10 and 12 of
~/Documents/Code/qmm-plotting/qmm-plotting.ipynb, read only) with the settings below.
qmm 0.7.0 removed the Contribution column the notebook reads, so two lines are adapted:
the no-effect check uses Undefined, and branches are ranked by table order, which is mean
absolute weight. The bar chart in cell 10 is not drawn.

Notation (matrix order): i is the response node and j the pressed node. For one simple directed
pathway p from j to i, w_p = P_p F_{\bar p} / sum_{q : j -> i} |P_q F_{\bar q}|, where q runs over all
pathways from j to i, P_p is the product of the link coefficients along p, and F_{\bar p} is the
feedback of the subsystem \bar p of nodes not on p (Levins' complementary feedback with its sign built
in, det(-A) of those nodes, 1 when \bar p is empty). Weights add: a set of pathways weighs the sum of
their w_p, and all pathways give the All pathways weight w_ij, with the sign of (-A)^-1_ij.
pathway_effects(..., draws=True) gives w_p as Share and w_ij as Pathway weight.

By default the right side is one panel of pathway weights w_p in [-1, 1], with Remaining as the
sum of w_p over the omitted paths and Cumulative effect as w_ij from pathway_effects(..., draws=True). Boxes are coloured by the more frequent nonzero
sign (grey when always zero), and each row is labelled with its percent of draws positive,
negative and zero; files end in -signed. The tree on the left is
the notebook's code unchanged. --two-panel draws the notebook's Sign and Contribution panels.

--cases draws a box plot of each pathway's weight w_p (header "Effect",
x axis "Weight") over the stable draws where it is present, then Negative (%) and Positive (%), the
percent of those draws with each sign (0 and 0 for a silenced pathway, whose F_{\bar p} is 0), and Presence (%), the percent of pooled stable draws whose sampled structure holds
every link of the pathway. PRESENCE = "auto" keeps Presence (%) only when some pathway is missing
from some stable draws; True or False forces it. Nodes are named by the model's own label attribute
(its id when it has none), wrapped at WRAP characters, and rows are 1.5 times taller when a label
wraps. Branches are dashed from their first uncertain link on. Remaining sums the omitted pathways.
All pathways is the box plot of w_ij = sum_p w_p over all draws, on the same axis, with the same two
sign columns. There is no legend. The console also prints that row's sign-determinacy category from
the CCZ paper (Increase, Likely increase, Indeterminate, Likely decrease, Decrease: qmm's
table_of_predictions with its default cutoffs 0.8 and 0.95, applied to the proportion of draws with
the more frequent sign, as qmm's numerical_simulations does). Each pathway's class from qmm's
weighted_paths is checked against its draws: a 0 / 0 row must be silenced, and a determined sign
must hold in every draw.
TOLERANCE > 0 counts |w_ij| < TOLERANCE as neither sign in the All pathways columns (threshold_check.py found no
case for a band, so it is 0).
Timing, on the right, is a box plot of each row's relative timing tau / tau_sys (pathway_timing.py).
tau_p = -d/ds ln T_p(s) at s = 0 is the mean response time of the pathway's term T_p(s) =
P_p F_{\bar p}(s) / det(sI - A), and tau_sys = tr((-A)^-1); a pathway through every state node has timing 1.
Larger means the pathway acts later, so short direct pathways act first and long indirect ones later.
A row shows only the draws where its value is a time in [0, 1]: draws where the pathway is silenced,
its off-path subsystem is unstable, or its timing is negative are left out, and the grey note gives
the percent of present draws left out, so a row's Timing box can rest on fewer draws than its Effect
box. Remaining and All pathways take the same derivative of their summed T_p(s); for All pathways
that is the full response entry, (-A)^-2_ij / (-A)^-1_ij between state nodes.
Files end in -cases. demo-all is a small model built to show every case (demo-all-cases.json, beside
this script). Its dashed links set inclusion probabilities, which only qmm's edge-priors branch
honours, so run it with such a qmm first on PYTHONPATH; the script stops if qmm would ignore them.
"""

import json
import sys
from pathlib import Path
from textwrap import fill

from pathway_timing import relative_timing, shown_timing, timing_terms

import matplotlib

matplotlib.use("Agg")

NOTEBOOK = Path.home() / "Documents/Code/qmm-plotting/qmm-plotting.ipynb"
OUT = Path(__file__).parent / "figures"
CCZ = Path.home() / "Documents/Code/phd/docs/models/ccz.json"
CCZ_PAPER = Path.home() / "Documents/Code/ecosystem-assessment-ccz/data/ccz.json"  # has the activity nodes A1 to A3b
DEMO = Path(__file__).parent / "demo-all-cases.json"
TOLERANCE = 0  # |w| below this counts as neither sign in the --cases All pathways row; 0 gives the plain sign split
PRESENCE = "auto"  # --cases Presence (%) column: "auto" keeps it only when some pathway is missing from some draws
WRAP = 18  # --cases wraps node labels longer than this many characters
# Category names from the legend of the CCZ paper's supplementary notebook, keyed by qmm's prediction symbols.
CATEGORIES = {"+": "Increase", "(+)": "Likely increase", "?": "Indeterminate", "(−)": "Likely decrease",
              "−": "Decrease", "0": "No change"}
MODELS = {
    "snowshoe-io-Inp1-Out1": ('load_digraph("snowshoe_io")', "Inp1", "Out1"),
    "mesocosm-P-C1": ('load_digraph("mesocosm")', "P", "C1"),
    "ccz-P6-Xp": (f'import_digraph("{CCZ}")', "P6", "Xp"),
    "ccz-A3a-F6": (f'import_digraph("{CCZ_PAPER}")', "A3a", "F6"),  # collector vehicle (direct) to habitat heterogeneity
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
route_names = "{route_names}"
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
CASES_PANEL = """    from matplotlib.transforms import blended_transform_factory
    line = {"color": "black", "linewidth": 0.75}
    panel.axvline(0, color="0.6", linewidth=0.75, zorder=0)
    panel.boxplot(values, orientation="horizontal", positions=y, widths=0.5, whis=(5, 95), showfliers=False,
                  showcaps=False, manage_ticks=False, medianprops=line, boxprops=line, whiskerprops=line)
    for artist in panel.lines:
        artist.set_clip_on(False)
    panel.set(xlim=(-1, 1), ylim=tree.get_ylim(), yticks=[], xticks=[-1, -0.5, 0, 0.5, 1], xlabel="Weight")
    panel.spines[["top", "right", "left"]].set_visible(False)
    columns = blended_transform_factory(fig.transFigure, panel.transData)
    heading = (0.68 + height) / (height + 1.0)
    fig.text(0, heading, "Pathway", va="bottom")
    fig.text((panel_left + axis_width) / fig_width, heading, "Effect", ha="center", va="bottom")
    for left, title, texts in zip(lefts, titles, zip(*cells)):
        fig.text(left / fig_width, heading, title, va="bottom")
        for row, text in zip(y, texts):
            panel.text((left + width([title]) / 2) / fig_width, row, text, ha="center", va="center", transform=columns)
    timing_panel = fig.add_axes([timing_left / fig_width, bottom, axis_width / fig_width, tall])
    drawn = [(row, value) for row, value in zip(y, timing) if len(value)]
    timing_panel.boxplot([value for _, value in drawn], orientation="horizontal", positions=[row for row, _ in drawn],
                         widths=0.5, whis=(5, 95), showfliers=False, showcaps=False, manage_ticks=False,
                         medianprops=line, boxprops=line, whiskerprops=line)
    for artist in timing_panel.lines:
        artist.set_clip_on(False)
    timing_panel.set(xlim=(0, 1), ylim=tree.get_ylim(), yticks=[], xticks=[0, 0.5, 1], xlabel="Relative timing")
    timing_panel.spines[["top", "right", "left"]].set_visible(False)
    fig.text((timing_left + axis_width / 2) / fig_width, heading, "Timing", ha="center", va="bottom")
    beside = blended_transform_factory(timing_panel.transAxes, timing_panel.transData)
    for row, note in zip(y, notes):
        timing_panel.text(1.06, row, note, transform=beside, va="center", fontsize=8, color="0.45")
    return route_width
"""


def patch(code, old, new):
    assert code.count(old) == 1, old
    return code.replace(old, new)


def percent(f):
    """A fraction as a percent for the --cases columns; 0 and 100 mean exactly none and all."""
    return "0" if f == 0 else "100" if f == 1 else "<1" if f < 0.01 else ">99" if f > 0.99 else f"{100 * f:.0f}"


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
    ns["present_all"] = present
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
    print(f"  checks: max |w_p - Share| {share_gap:.1e}, max |sum_p w_p - w_ij| {weight_gap:.1e}, "
          f"max |rows - w_ij| {partition_gap:.1e}, all w_p in [-1, 1], absent paths exactly 0, {len(weight)} draws")
    return names, values, here


mode = "two-panel" if "--two-panel" in sys.argv else "cases" if "--cases" in sys.argv else "signed"
names = [arg for arg in sys.argv[1:] if not arg.startswith("--")] or ["snowshoe-io-Inp1-Out1", "mesocosm-P-C1",
                                                                     "ccz-A3a-F6" if mode == "cases" else "ccz-P6-Xp"]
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
                 "def plot_cases(table, values, cells, titles, varying, remaining=None, timing=(), notes=()):")
    tree = patch(tree, "    name = {node: label[node] if route_names == \"labels\" else node for route in routes for node in route}\n",
                 "    name = {node: fill(label[node], WRAP) if route_names == \"labels\" else node for route in routes for node in route}\n")
    tree = patch(tree, "    text_width = {node: TextPath((0, 0), name[node], size=10).get_extents().width / 72 for node in name}\n",
                 "    text_width = {node: max(TextPath((0, 0), line, size=10).get_extents().width / 72\n"
                 "                            for line in name[node].split(\"\\n\")) for node in name}\n")
    tree = patch(tree, '    summaries = ["Cumulative effect"]\n', '    summaries = ["All pathways"]\n')
    tree = patch(tree, "    sign_left = route_width + 0.25\n    contribution_left = sign_left + axis_width + 0.5\n"
                 "    fig_width = contribution_left + axis_width\n",
                 "    width = lambda texts, size=10: max(TextPath((0, 0), text, size=size).get_extents().width / 72 for text in texts)\n"
                 "    panel_left = route_width + 0.25\n"
                 "    lefts = [panel_left + 2 * axis_width + 0.4]\n"
                 "    for title in titles[:-1]:\n"
                 "        lefts.append(lefts[-1] + width([title]) + 0.25)\n"
                 "    timing_left = lefts[-1] + width(titles[-1:]) + 0.45\n"
                 "    fig_width = timing_left + axis_width + width([\"100% excluded\"], 8) + 0.25\n")
    tree = patch(tree, "    bars = fig.add_axes([sign_left / fig_width, bottom, axis_width / fig_width, tall])\n"
                 "    contribution = fig.add_axes([contribution_left / fig_width, bottom, axis_width / fig_width, tall])\n",
                 "    panel = fig.add_axes([panel_left / fig_width, bottom, 2 * axis_width / fig_width, tall])\n")
    # Dash every segment from the first uncertain link on.
    tree = patch(tree, 'linestyle="--" if link in varying else "-"))',
                 'linestyle="--" if set(zip(routes[first][:k], routes[first][1:k + 1])) & varying else "-"))')
    plotting += f"\n\nfrom textwrap import fill\nWRAP = {WRAP}\n\n" + tree + CASES_PANEL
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
    for code in (setup, SETTINGS.format(load=load, source=source, target=target, route_names="labels" if mode == "cases" else "ids"), cells[5], plotting, press, pathways):
        exec(code, ns)
    np = ns["np"]
    print(f"{name}: {source} -> {target}, {len(ns['table'])} paths")
    path = OUT / f"pathway-tree-{name}.png"
    if mode == "cases":
        from qmm import table_of_predictions
        rows, values, present = signed_rows(ns, source, target)
        weight, values, present = values[-1], values[:-1], present[:-1]
        paths, columns = ns["paths"], ns["columns"]
        assert [tuple(paths[j]) for j in columns] == [tuple(path) for path in ns["shown"]["Path"]]
        assert all(here.any() for here in present)
        assert np.allclose([here.mean() for here in present[:len(columns)]], ns["shown"]["Present"])
        shown = [value[here] for value, here in zip(values, present)]
        kinds = sign_classes(ns["G"], source, target, [paths[j] for j in columns])
        for kind, value in zip(kinds, shown):
            drawn = ("Zero" if not value.any() else "Positive" if (value > 0).all()
                     else "Negative" if (value < 0).all() else "Ambiguous")
            assert kind == drawn or (kind == "Ambiguous" and drawn != "Zero"), (kind, drawn)  # 0 / 0 only when silenced
        counts = [(percent(np.mean(value < 0)), percent(np.mean(value > 0)), percent(here.mean()))
                 for value, here in zip(shown, present)]
        counts.append((percent(np.mean(weight <= -TOLERANCE if TOLERANCE else weight < 0)),
                      percent(np.mean(weight >= TOLERANCE if TOLERANCE else weight > 0)), ""))
        positive, negative = np.mean(weight > 0), np.mean(weight < 0)
        dominant = -negative if negative > positive else positive  # as qmm's numerical_simulations(mode="dominant")
        category = CATEGORIES[table_of_predictions(np.array([[dominant]])).iat[0, 0]]
        # judge every pathway, not just the drawn rows: Remaining is present when any omitted pathway is
        show_presence = PRESENCE is True or (PRESENCE == "auto" and bool((ns["table"]["Present"] < 1).any()))
        titles = ["Negative (%)", "Positive (%)"] + ["Presence (%)"] * show_presence
        counts = [cell[:len(titles)] for cell in counts]
        if any("\n" in fill(ns["label"][node], WRAP) for path in ns["shown"]["Path"] for node in path):
            ns["row_height"] *= 1.5  # room for two-line node labels
        # Timing: tau / tau_sys on the same draws; a row shows only draws where it is a time in [0, 1] (see pathway_timing)
        kept, present_all, effects = ns["population"], ns["present_all"], ns["terms"][ns["population"]]
        terms = timing_terms(ns["graph"], {key: np.asarray(value)[kept] for key, value in ns["sims"]["samples"].items()}, paths)
        scale = np.abs(effects).sum(axis=1, keepdims=True)
        assert np.allclose(terms["P"] * terms["F0"] / terms["det"][:, None] / scale, effects / scale, atol=1e-9)
        silenced = present_all & (effects == 0)
        rel = np.column_stack([relative_timing(terms, j) for j in range(len(paths))])
        rows_timing = [shown_timing(rel[:, j], present_all[:, j], silenced[:, j], terms["unstable"][:, j]) for j in columns]
        if ns["omitted"]:
            rows_timing.append(shown_timing(relative_timing(terms, ns["omitted"]), present_all[:, ns["omitted"]].any(axis=1)))
        all_timing = relative_timing(terms)
        rows_timing.append(shown_timing(all_timing, np.ones(len(effects), bool)))
        timing = [value for value, _ in rows_timing]
        notes = [f"{percent(left)}% excluded" if left else "" for _, left in rows_timing]
        live = present_all & ~silenced
        stable = live & ~terms["unstable"]
        total = present_all.sum()
        tally = {"silenced": silenced, "unstable off-path": live & terms["unstable"], "negative": stable & (rel < 0),
                 "above 1": stable & (rel > 1)}
        print(f"  timing, {total} present pathway-draws: " + ", ".join(f"{key} {mask.sum()} ({mask.sum() / total:.1%})" for key, mask in tally.items())
              + f"; neutral off-path, kept: {(live & terms['neutral']).sum()}; All pathways outside 0 to 1: "
              f"{np.mean(~(np.isfinite(all_timing) & (all_timing >= 0) & (all_timing <= 1))):.1%} of draws")
        remaining = (None, len(ns["omitted"])) if ns["omitted"] else None
        ns["plot_cases"](ns["shown"], shown + [weight], counts, titles, ns["varying"], remaining, timing, notes)
        print(f"  Presence (%) column: {'kept' if show_presence else 'dropped'}")
        if name == "demo-all":
            assert {"Positive", "Negative", "Zero", "Ambiguous"} <= set(kinds), kinds
            assert any(0 < here.mean() < 1 for here in present) and (weight > 0).any() and (weight < 0).any()
        codes = np.array(ns["sims"]["structures"])[ns["population"]]
        for bit, group in enumerate(ns["sims"]["interactions"]):
            print(f"  {' and '.join(f'{u}→{v}' for u, v in group)}: inclusion {ns['G'].edges[group[0]].get('inclusion')}, "
                  f"present in {np.mean(codes >> bit & 1):.1%} of stable draws")
        print("  | Row | Class | Negative (%) | Positive (%) | Presence (%) | Median w_p | Median timing | Timing excluded |")
        for row, kind, cell, value, (times, note) in zip(rows, kinds + [""] * len(rows), counts, shown + [weight], zip(timing, notes)):
            print(f"  | {row} | {kind} | {' | '.join(cell)} | {np.median(value):.3f} | "
                  f"{np.median(times) if len(times) else float('nan'):.3f} | {note} |")
        print(f"  All pathways: {category}; dominant {dominant:.4f}; {100 * np.mean(weight > 0):.2f}% > 0, {100 * np.mean(weight < 0):.2f}% < 0, "
              f"{100 * np.mean(weight == 0):.2f}% exactly 0, median {np.median(weight):.3f}")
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
        print("  | Row | Median w_p | % positive | % negative | % no effect | Box colour | Label |")
        for row, value, kind, star in zip(rows, values, kinds, exact):
            print(f"  | {row}{' ★' if star else ''} | {np.median(value):.3f} | {100 * np.mean(value > 0):.1f} | "
                  f"{100 * np.mean(value < 0):.1f} | {100 * np.mean(value == 0):.1f} | {kind} | {ns['share_label'](value)} |")
        path = path.with_name(path.stem + "-signed.png")
    ns["plt"].gcf().savefig(path, dpi=300, bbox_inches="tight")
    ns["plt"].close("all")
    print(f"  wrote {path}")
