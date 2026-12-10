"""Check pathway_timing against finite differences of ln|T(s)| and the closed forms.

Run from the worktree: .venv/bin/python -m pytest pathway-trees/test_pathway_timing.py
"""
import networkx as nx
import numpy as np
import pytest
from qmm import get_simulations, load_digraph, pathway_effects
from qmm.core.helper import get_nodes

from pathway_timing import link_values, relative_timing, timing_terms

H = 1e-6
CASES = [("mesocosm", "P", "C1"), ("snowshoe_io", "Inp1", "Out1"), ("snowshoe_io", "R", "P")]


def draws(name, source, target, n_sim=40):
    G = load_digraph(name)
    sims = get_simulations(G, n_sim=n_sim, seed=7, perturb=(source, 1), return_samples=True)
    paths = [tuple(p) for p in nx.all_simple_paths(G, source, target)]
    state = get_nodes(G, "state")
    A = np.zeros((len(sims["effects"]), len(state), len(state)))
    for u, v in G.edges():
        if u in state and v in state:
            A[:, state.index(v), state.index(u)] = link_values(G, sims["samples"], u, v)
    return G, sims, paths, state, A


def transfer(A, state, paths, P, s):
    """T_p(s) = P_p det(sI - A) over the nodes off p / det(sI - A), per draw and pathway, from determinants."""
    B = s * np.eye(len(state)) - A
    out = np.empty(P.shape)
    for c, path in enumerate(paths):
        off = [state.index(x) for x in state if x not in path]
        out[:, c] = P[:, c] * (np.linalg.det(B[:, off][:, :, off]) if off else 1.0) / np.linalg.det(B)
    return out


def mean_time(T_plus, T_minus):
    return -(np.log(np.abs(T_plus)) - np.log(np.abs(T_minus))) / (2 * H)


@pytest.mark.parametrize("name, source, target", CASES)
def test_terms_give_the_pathway_effects(name, source, target):
    G, sims, paths, state, A = draws(name, source, target)
    terms = timing_terms(G, sims["samples"], paths)
    effect = pathway_effects(G, source, target, sims=sims, draws=True)["Effect"].to_numpy().reshape(len(A), -1)
    result = terms["P"] * terms["F0"] / terms["det"][:, None]
    assert np.allclose(result, effect, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("name, source, target", CASES)
def test_pathway_timing_matches_finite_difference_and_trace_form(name, source, target):
    G, sims, paths, state, A = draws(name, source, target)
    terms = timing_terms(G, sims["samples"], paths)
    plus, minus = transfer(A, state, paths, terms["P"], H), transfer(A, state, paths, terms["P"], -H)
    tau_sys = np.trace(np.linalg.inv(-A), axis1=1, axis2=2)
    for c, path in enumerate(paths):
        off = [state.index(x) for x in state if x not in path]
        live = np.abs(terms["F0"][:, c]) > 1e-9
        if not live.any():
            continue
        trace_off = np.trace(np.linalg.inv(-A[:, off][:, :, off]), axis1=1, axis2=2) if off else 0
        expected = mean_time(plus[:, c], minus[:, c])[live] / tau_sys[live]
        result = relative_timing(terms, c)[live]
        assert np.allclose(result, expected, rtol=1e-5, atol=1e-7)
        assert np.allclose(result, ((tau_sys - trace_off) / tau_sys)[live], rtol=1e-9)


@pytest.mark.parametrize("name, source, target", CASES)
def test_all_pathways_timing_is_the_full_inverse_entry(name, source, target):
    G, sims, paths, state, A = draws(name, source, target)
    terms = timing_terms(G, sims["samples"], paths)
    plus, minus = transfer(A, state, paths, terms["P"], H), transfer(A, state, paths, terms["P"], -H)
    result = relative_timing(terms)
    expected = mean_time(plus.sum(axis=1), minus.sum(axis=1)) / terms["tau_sys"]
    assert np.allclose(result, expected, rtol=1e-4, atol=1e-6)
    if source in state and target in state:
        inv = np.linalg.inv(-A)
        i, j = state.index(target), state.index(source)
        closed = (inv @ inv)[:, i, j] / inv[:, i, j] / terms["tau_sys"]
        assert np.allclose(result, closed, rtol=1e-8)


def test_silenced_pathways_move_the_full_entry_but_not_the_weighted_combination():
    G, sims, paths, state, A = draws("mesocosm", "P", "C1")
    terms = timing_terms(G, sims["samples"], paths)
    effect = terms["P"] * terms["F0"]
    live = np.abs(terms["F0"]) > 1e-9
    weights = np.where(live, effect, 0)
    taus =np.column_stack([np.where(live[:, c], relative_timing(terms, c), 0) for c in range(len(paths))])
    combination = (weights * taus).sum(axis=1) / weights.sum(axis=1)
    assert (~live).all(axis=0).sum() == 3  # three pathways silenced in every draw
    assert not np.allclose(combination, relative_timing(terms))


def test_neutral_off_path_pair_adds_no_time():
    G, sims, paths, state, A = draws("mesocosm", "P", "C1")
    terms = timing_terms(G, sims["samples"], paths)
    c = paths.index(("P", "A1", "H1", "C2", "C1"))  # off path: A2 and H2 without self-effects, and AP
    assert terms["neutral"][:, c].all() and not terms["unstable"][:, c].any()
    ap = state.index("AP")
    expected = 1 - (1 / -A[:, ap, ap]) / terms["tau_sys"]  # the A2-H2 pair has eigenvalues +-i w, so it adds 0
    assert np.allclose(relative_timing(terms, c), expected, rtol=1e-9)
