r"""Relative timing of pathways for the pathway-tree figures.

For a press on node j and the response of node i, pathway p has the transfer function
T_p(s) = P_p F_{\bar p}(s) / det(sI - A), with F_{\bar p}(s) = det(sI - A) over the state nodes not on p
(1 when there are none). At s = 0 it is the pathway's term of the press response. Its mean response
time is

    tau_p = -d/ds ln T_p(s) at s = 0 = tr((-A)^-1) - tr((-A_{\bar p})^-1),

and the figures show tau_p / tau_sys with tau_sys = tr((-A)^-1). A set of pathways (Remaining, All
pathways) uses -d/ds ln sum_p T_p(s) at s = 0, the same derivative of their summed transfer function, so
All pathways is the full inverse entry: (-A)^-2_ij / (-A)^-1_ij for state nodes. This equals the weighted
combination sum_p w_p tau_p / w_ij only when no pathway is silenced: a silenced pathway (F_{\bar p}(0) = 0)
adds nothing at s = 0, but its slope F_{\bar p}'(0) still moves the full entry.
"""
import numpy as np
from qmm.core.helper import _edge_prefix, get_nodes


def link_values(G, samples, u, v):
    """Signed strength of link u -> v in each draw, named as qmm names its samples."""
    return G[u][v].get("sign", 1) * np.asarray(samples[f"{_edge_prefix(G, u, v)}_{v},{u}"], dtype=float)


def timing_terms(G, samples, paths):
    r"""Per draw (rows) and pathway (columns): P_p, F_{\bar p}(0), F_{\bar p}'(0) and off-path stability.

    F_{\bar p}(s) = prod_n (s + mu_n) over the eigenvalues mu_n of -A_{\bar p}, so F(0) = prod mu_n and
    F'(0) = sum_n prod_{m != n} mu_m, which stays finite when the subsystem is singular. The off-path
    subsystem is unstable when some mu_n has a real part below -tol, neutral when the smallest real part
    is within tol of 0 (for example a predator-prey pair without self-effects).
    """
    state = get_nodes(G, "state")
    k = len(next(iter(samples.values())))
    A = np.zeros((k, len(state), len(state)))
    for u, v in G.edges():
        if u in state and v in state:
            A[:, state.index(v), state.index(u)] = link_values(G, samples, u, v)
    M = -A
    tau_sys = np.real(np.sum(1 / np.linalg.eigvals(M), axis=1))
    P = np.ones((k, len(paths)))
    F0, F1 = np.ones((k, len(paths))), np.zeros((k, len(paths)))
    unstable, neutral = np.zeros((k, len(paths)), bool), np.zeros((k, len(paths)), bool)
    for c, path in enumerate(paths):
        for u, v in zip(path, path[1:]):
            P[:, c] *= link_values(G, samples, u, v)
        off = [state.index(n) for n in state if n not in path]
        if not off:
            continue
        mu = np.linalg.eigvals(M[:, off][:, :, off])
        F0[:, c] = np.linalg.det(M[:, off][:, :, off])
        F1[:, c] = np.real(sum(np.prod(np.delete(mu, n, axis=1), axis=1) for n in range(len(off))))
        tol = 1e-9 * np.abs(mu).max(axis=1)
        low = mu.real.min(axis=1)
        unstable[:, c], neutral[:, c] = low < -tol, np.abs(low) <= tol
    return {"tau_sys": tau_sys, "det": np.linalg.det(M), "P": P, "F0": F0, "F1": F1,
            "unstable": unstable, "neutral": neutral}


def relative_timing(terms, columns=None):
    """tau / tau_sys of one pathway or, for a list of columns, of their summed transfer function."""
    P, F0, F1 = terms["P"], terms["F0"], terms["F1"]
    cols = slice(None) if columns is None else columns
    num, den = (P[:, cols] * F1[:, cols]), (P[:, cols] * F0[:, cols])
    if num.ndim == 2:
        num, den = num.sum(axis=1), den.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return 1 - num / den / terms["tau_sys"]


def shown_timing(rel, present, silenced=None, unstable=None):
    """Values shown in the Timing column: present, not silenced, off-path not unstable, and 0 <= rel <= 1.

    Returns the shown values and the share of present draws left out (NaN when never present).
    """
    keep = present & np.isfinite(rel) & (rel >= 0) & (rel <= 1)
    if silenced is not None:
        keep &= ~silenced & ~unstable
    return rel[keep], 1 - keep.sum() / present.sum() if present.any() else np.nan
