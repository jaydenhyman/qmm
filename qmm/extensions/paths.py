"""Analyse causal pathways, cycles and complementary feedback."""

import numpy as np
import pandas as pd
import networkx as nx
import sympy as sp
from typing import Optional, Literal, Tuple
from ..core.structure import create_matrix
from ..core.stability import system_feedback, net_feedback, absolute_feedback, weighted_feedback, _has_cycle_cover
from ..core.helper import (
    get_nodes,
    get_positive,
    get_negative,
    get_weight,
    _sign_string,
    _arrows,
    _edge_prefix,
    _parse_observations,
)
from .effects import get_simulations


def _sorted_cycles(G: nx.DiGraph) -> list:
    """State-node cycles, each rotated to start at its minimum, sorted by (length, nodes)."""
    state = G.subgraph(get_nodes(G, "state"))
    return sorted(
        [c[c.index(min(c)):] + c[:c.index(min(c))] for c in nx.simple_cycles(state)],
        key=lambda x: (len(x), x),
    )


def _check_source_target(G: nx.DiGraph, source: str, target: str) -> None:
    """Require an effects.py pair: source is state or input, target is state or output."""
    state = get_nodes(G, "state")
    sources = state + get_nodes(G, "input")
    targets = state + get_nodes(G, "output")
    if source not in sources:
        raise ValueError(f"Invalid source node '{source}'. Valid sources are state and input nodes.")
    if target not in targets:
        raise ValueError(f"Invalid target node '{target}'. Valid targets are state and output nodes.")


def get_cycles(G: nx.DiGraph) -> pd.DataFrame:
    """Find all feedback cycles in the signed digraph.

    Args:
        G: NetworkX DiGraph representing signed digraph model

    Returns:
        pd.DataFrame: Cycle nodes and the product of interactions along each cycle

    References:
        - Mason, S.J. (1953). Feedback Theory-Some Properties of Signal Flow Graphs. Proceedings of the IRE 41, 1144–1156.
        - Levins, R. (1974). The qualitative analysis of partially specified systems. Annals of the New York Academy of Sciences 231, 123–138.
        - Puccia, C.J., Levins, R. (1985). Qualitative Modeling of Complex Systems: An Introduction to Loop Analysis and Time Averaging. Harvard University Press.

    Examples:
        ```python
        from qmm import get_cycles, load_digraph
        get_cycles(load_digraph("snowshoe_rp"))
        #        Cycle            Product
        # 0       (P,)             -a_P,P
        # 1       (R,)             -a_R,R
        # 2     (C, P)       -a_C,P*a_P,C
        # 3     (C, R)       -a_C,R*a_R,C
        # 4  (C, R, P)  a_C,P*a_P,R*a_R,C
        ```
    """
    A = create_matrix(G, form="symbolic")
    nodes = get_nodes(G, "state")
    node_id = {n: i for i, n in enumerate(nodes)}
    cycle_nodes = _sorted_cycles(G)
    products = []
    for cycle in cycle_nodes:
        closed = cycle + [cycle[0]]
        products.append(sp.prod([A[node_id[closed[i + 1]], node_id[closed[i]]] for i in range(len(closed) - 1)]))
    return pd.DataFrame({"Cycle": [tuple(c) for c in cycle_nodes], "Product": products})

def cycles_table(G: nx.DiGraph, labels: bool = False) -> pd.DataFrame:
    """Tabulate all feedback cycles in the signed digraph.

    Each cycle is written as its nodes joined by $\\rightarrow$ for a positive link and
    $\\multimap$ for a negative link, closing on the starting node. Use get_cycles for the
    cycles as tuples of node ids.

    Args:
        G: NetworkX DiGraph representing signed digraph model
        labels: If True, write nodes by their label attribute instead of their id

    Returns:
        pd.DataFrame: Cycle length, cycle, and sign

    References:
        - Mason, S.J. (1953). Feedback Theory-Some Properties of Signal Flow Graphs. Proceedings of the IRE 41, 1144–1156.
        - Levins, R. (1974). The qualitative analysis of partially specified systems. Annals of the New York Academy of Sciences 231, 123–138.
        - Puccia, C.J., Levins, R. (1985). Qualitative Modeling of Complex Systems: An Introduction to Loop Analysis and Time Averaging. Harvard University Press.

    Examples:
        ```python
        from qmm import cycles_table, load_digraph
        cycles_table(load_digraph("snowshoe_rp"))
        #    Length                                          Cycle Sign
        # 0       1                                P $\\multimap$ P    −
        # 1       1                                R $\\multimap$ R    −
        # 2       2                C $\\rightarrow$ P $\\multimap$ C    −
        # 3       2                C $\\multimap$ R $\\rightarrow$ C    −
        # 4       3  C $\\multimap$ R $\\rightarrow$ P $\\multimap$ C    +
        ```
    """
    cycle_nodes = _sorted_cycles(G)
    closed = [cycle + [cycle[0]] for cycle in cycle_nodes]
    cycles_df = pd.DataFrame(
        {
            "Length": [len(nodes) for nodes in cycle_nodes],
            "Cycle": [_arrows(G, path, labels) for path in closed],
            "Sign": [_sign_string(G, path) for path in closed],
        }
    )
    return cycles_df

def get_paths(
    G: nx.DiGraph,
    source: str,
    target: str,
    form: Literal["symbolic", "signed", "binary"] = "symbolic",
) -> pd.DataFrame:
    """Find all causal pathways between two nodes.

    Args:
        G: NetworkX DiGraph representing signed digraph model
        source: Source node (state or input)
        target: Target node (state or output)
        form: Type of path products ('symbolic', 'signed', or 'binary')

    Returns:
        pd.DataFrame: Path nodes and the product of interactions along each path

    References:
        - Mason, S.J. (1953). Feedback Theory-Some Properties of Signal Flow Graphs. Proceedings of the IRE 41, 1144–1156.
        - Levins, R. (1974). The qualitative analysis of partially specified systems. Annals of the New York Academy of Sciences 231, 123–138.
        - Puccia, C.J., Levins, R. (1985). Qualitative Modeling of Complex Systems: An Introduction to Loop Analysis and Time Averaging. Harvard University Press.

    Examples:
        ```python
        from qmm import get_paths, load_digraph
        get_paths(load_digraph("snowshoe_io"), 'Inp1', 'Out1', form='symbolic')
        #                     Path                        Product
        # 0  (Inp1, R, C, P, Out1)  a_C,R*a_P,C*b_R,Inp1*c_Out1,P
        # 1     (Inp1, R, C, Out1)       -a_C,R*b_R,Inp1*c_Out1,C
        # 2     (Inp1, C, P, Out1)       -a_P,C*b_C,Inp1*c_Out1,P
        # 3        (Inp1, C, Out1)              b_C,Inp1*c_Out1,C

        get_paths(load_digraph("snowshoe_io"), 'Inp1', 'Out1', form='signed')
        #                     Path Product
        # 0  (Inp1, R, C, P, Out1)       1
        # 1     (Inp1, R, C, Out1)      -1
        # 2     (Inp1, C, P, Out1)      -1
        # 3        (Inp1, C, Out1)       1
        ```
    """
    _check_source_target(G, source, target)
    if source == target:
        return pd.DataFrame({"Path": [(source,)], "Product": [sp.Integer(1)]})
    if not nx.has_path(G, source, target):
        return pd.DataFrame(columns=["Path", "Product"])
    path_nodes = list(nx.all_simple_paths(G, source, target))
    products = []
    for p in path_nodes:
        if form == "binary":
            products.append(sp.Integer(1))
            continue
        effect = sp.Integer(1)
        for i in range(len(p) - 1):
            u, v = p[i], p[i + 1]
            s = G[u][v].get("sign", 1)
            if form == "signed":
                effect *= sp.Integer(s)
            else:
                effect *= sp.Symbol(f"{_edge_prefix(G, u, v)}_{v},{u}") * s
        products.append(effect)
    return pd.DataFrame({"Path": [tuple(p) for p in path_nodes], "Product": products})

def paths_table(G: nx.DiGraph, source: str, target: str, labels: bool = False) -> pd.DataFrame:
    """Tabulate the causal pathways between two nodes.

    Each path is written as its nodes joined by $\\rightarrow$ for a positive link and
    $\\multimap$ for a negative link. Use get_paths for the paths as tuples of node ids.

    Args:
        G: NetworkX DiGraph representing signed digraph model
        source: Source node (state or input)
        target: Target node (state or output)
        labels: If True, write nodes by their label attribute instead of their id

    Returns:
        pd.DataFrame: Path length, path, and sign; empty if no path exists

    References:
        - Mason, S.J. (1953). Feedback Theory-Some Properties of Signal Flow Graphs. Proceedings of the IRE 41, 1144–1156.
        - Levins, R. (1974). The qualitative analysis of partially specified systems. Annals of the New York Academy of Sciences 231, 123–138.
        - Puccia, C.J., Levins, R. (1985). Qualitative Modeling of Complex Systems: An Introduction to Loop Analysis and Time Averaging. Harvard University Press.

    Examples:
        ```python
        from qmm import paths_table, load_digraph
        paths_table(load_digraph("snowshoe_io"), 'Inp1', 'Out1')
        #    Length                                                                     Path Sign
        # 0       4  Inp1 $\\rightarrow$ R $\\rightarrow$ C $\\rightarrow$ P $\\rightarrow$ Out1    +
        # 1       3                    Inp1 $\\rightarrow$ R $\\rightarrow$ C $\\multimap$ Out1    −
        # 2       3                    Inp1 $\\multimap$ C $\\rightarrow$ P $\\rightarrow$ Out1    −
        # 3       2                                      Inp1 $\\multimap$ C $\\multimap$ Out1    +
        ```
    """
    _check_source_target(G, source, target)
    if not nx.has_path(G, source, target):
        return pd.DataFrame(columns=["Length", "Path", "Sign"])
    paths = [[source]] if source == target else list(nx.all_simple_paths(G, source, target))
    paths_df = pd.DataFrame(
        {
            "Length": [len(path) - 1 for path in paths],
            "Path": [_arrows(G, path, labels) for path in paths],
            "Sign": [_sign_string(G, path) for path in paths],
        }
    )
    return paths_df

def complementary_feedback(
    G: nx.DiGraph,
    source: str,
    target: str,
    form: Literal["symbolic", "signed", "binary"] = "symbolic",
) -> pd.DataFrame:
    """Calculate feedback from state nodes not on paths between source and target.

    Args:
        G: NetworkX DiGraph representing signed digraph model
        source: Source node (state or input)
        target: Target node (state or output)
        form: Type of feedback ('symbolic', 'signed', or 'binary')

    Returns:
        pd.DataFrame: Path nodes and complementary-subsystem feedback

    References:
        - Mason, S.J. (1953). Feedback Theory-Some Properties of Signal Flow Graphs. Proceedings of the IRE 41, 1144–1156.
        - Levins, R. (1974). The qualitative analysis of partially specified systems. Annals of the New York Academy of Sciences 231, 123–138.
        - Puccia, C.J., Levins, R. (1985). Qualitative Modeling of Complex Systems: An Introduction to Loop Analysis and Time Averaging. Harvard University Press.

    Examples:
        ```python
        from qmm import complementary_feedback, load_digraph
        complementary_feedback(load_digraph("snowshoe_io"), 'Inp1', 'Out1', form='symbolic')
        #                     Path      Feedback
        # 0  (Inp1, R, C, P, Out1)            -1
        # 1     (Inp1, R, C, Out1)        -a_P,P
        # 2     (Inp1, C, P, Out1)        -a_R,R
        # 3        (Inp1, C, Out1)  -a_P,P*a_R,R
        ```
    """
    _check_source_target(G, source, target)
    state_nodes = get_nodes(G, "state")
    feedback_funcs = {"symbolic": system_feedback, "signed": net_feedback, "binary": absolute_feedback}
    if form not in feedback_funcs:
        raise ValueError("Invalid form. Choose 'symbolic', 'signed', or 'binary'.")
    if source == target:
        paths = [[source]]
    elif not nx.has_path(G, source, target):
        return pd.DataFrame(columns=["Path", "Feedback"])
    else:
        paths = list(nx.all_simple_paths(G, source, target))

    feedback = []
    for path in paths:
        subsystem_nodes = [n for n in state_nodes if n not in path]
        if not subsystem_nodes:
            feedback.append(sp.Integer(1) if form == "binary" else sp.Integer(-1))
        else:
            subsystem = G.subgraph(subsystem_nodes).copy()
            feedback.append(feedback_funcs[form](subsystem, level=len(subsystem_nodes))[0])
    return pd.DataFrame(
        {
            "Path": [tuple(p) for p in paths],
            "Feedback": [sp.expand_mul(f) for f in feedback],
        }
    )

def system_paths(
    G: nx.DiGraph,
    source: str,
    target: str,
    form: Literal["symbolic", "signed", "binary"] = "symbolic",
) -> pd.DataFrame:
    """Calculate combined effect of paths and complementary feedback.

    The effects sum to the cumulative effect of source on target. This is an algebraic identity
    for any matrix, but reading it as a press response needs a stable equilibrium, which this
    function does not check. In the symbolic and signed forms each effect is $P_p F_{\\bar p}$, with
    $F_{\\bar p}$ as $\\det(-A)$ of the state nodes off the path, which is minus the value
    complementary_feedback returns. pathway_effects gives the weights $w_p$ and $w_{ij}$ over
    stable draws.

    Args:
        G: NetworkX DiGraph representing signed digraph model
        source: Source node (state or input)
        target: Target node (state or output)
        form: Type of computation ('symbolic', 'signed', or 'binary')

    Returns:
        pd.DataFrame: Path nodes and total effect including complementary feedback

    References:
        - Mason, S.J. (1953). Feedback Theory-Some Properties of Signal Flow Graphs. Proceedings of the IRE 41, 1144–1156.
        - Levins, R. (1974). The qualitative analysis of partially specified systems. Annals of the New York Academy of Sciences 231, 123–138.
        - Puccia, C.J., Levins, R. (1985). Qualitative Modeling of Complex Systems: An Introduction to Loop Analysis and Time Averaging. Harvard University Press.

    Examples:
        ```python
        from qmm import system_paths, load_digraph
        system_paths(load_digraph("snowshoe_io"), 'Inp1', 'Out1', form='symbolic')
        #                     Path                          Effect
        # 0  (Inp1, R, C, P, Out1)   a_C,R*a_P,C*b_R,Inp1*c_Out1,P
        # 1     (Inp1, R, C, Out1)  -a_C,R*a_P,P*b_R,Inp1*c_Out1,C
        # 2     (Inp1, C, P, Out1)  -a_P,C*a_R,R*b_C,Inp1*c_Out1,P
        # 3        (Inp1, C, Out1)   a_P,P*a_R,R*b_C,Inp1*c_Out1,C
        ```
    """
    path = get_paths(G, source, target, form=form)
    feedback = complementary_feedback(G, source, target, form=form)
    path_m = sp.Matrix(path["Product"].tolist())
    feedback_m = sp.Matrix(feedback["Feedback"].tolist())
    if form == "binary":
        effect = path_m.multiply_elementwise(feedback_m)
    else:
        effect = path_m.multiply_elementwise(feedback_m) / sp.Integer(-1)
    return pd.DataFrame(
        {
            "Path": list(path["Path"]),
            "Effect": [sp.expand_mul(e) for e in effect],
        }
    )

def weighted_paths(G: nx.DiGraph, source: str, target: str) -> pd.DataFrame:
    """Calculate ratio of net to total path effects.

    A path's weight is minus its sign times the weighted feedback of its complementary subsystem: a
    count of terms by sign within one pathway. It is not the weight $w_p$ of
    pathway_effects, which uses link strengths and nets each path before comparing paths.

    Args:
        G: NetworkX DiGraph representing signed digraph model
        source: Source node (state or input)
        target: Target node (state or output)

    Returns:
        pd.DataFrame: Path nodes and net-to-total ratios

    Examples:
        ```python
        from qmm import weighted_paths, load_digraph
        weighted_paths(load_digraph("snowshoe_io"), 'Inp1', 'Out1')
        #                     Path Weight
        # 0  (Inp1, R, C, P, Out1)      1
        # 1     (Inp1, R, C, Out1)     -1
        # 2     (Inp1, C, P, Out1)     -1
        # 3        (Inp1, C, Out1)      1
        ```
    """
    _check_source_target(G, source, target)
    state_nodes = get_nodes(G, "state")
    path_nodes = [[source]] if source == target else list(nx.all_simple_paths(G, source, target))
    wgt_effects = []
    for path in path_nodes:
        subsystem_nodes = [n for n in state_nodes if n not in path]
        if not subsystem_nodes:
            feedback = sp.Integer(-1)
        else:
            subsystem = G.subgraph(subsystem_nodes).copy()
            feedback = weighted_feedback(subsystem, level=len(subsystem_nodes))[0]
            if feedback == sp.nan:
                feedback = sp.Integer(0)
        sign = 1
        for i in range(len(path) - 1):
            sign *= G[path[i]][path[i + 1]].get('sign', 1)
        wgt_effect = sp.Integer(-1) * sign * feedback
        wgt_effects.append(wgt_effect)
    return pd.DataFrame({"Path": [tuple(p) for p in path_nodes], "Weight": wgt_effects})

def path_metrics(G: nx.DiGraph, source: str, target: str) -> pd.DataFrame:
    """Calculate comprehensive metrics for paths between nodes.

    Stability is not checked: the system paths sum to the cumulative effect for any matrix, but
    reading them as a press response needs a stable equilibrium.

    Args:
        G: NetworkX DiGraph representing signed digraph model
        source: Source node (state or input)
        target: Target node (state or output)

    Returns:
        pd.DataFrame: Metrics including path length, sign, and feedback

    Examples:
        ```python
        from qmm import path_metrics, load_digraph
        path_metrics(load_digraph("snowshoe_io"), 'Inp1', 'Out1')
        #    Length                   Path Sign Complementary subsystem Net feedback Absolute feedback Positive feedback Negative feedback Weighted feedback Weighted path System path
        # 0       4  (Inp1, R, C, P, Out1)    +                      ()           -1                 1                 0                 1                -1             1           1
        # 1       3     (Inp1, R, C, Out1)    −                    (P,)           -1                 1                 0                 1                -1            -1          -1
        # 2       3     (Inp1, C, P, Out1)    −                    (R,)           -1                 1                 0                 1                -1            -1          -1
        # 3       2        (Inp1, C, Out1)    +                 (R, P)           -1                 1                 0                 1                -1             1           1
        ```
    """
    _check_source_target(G, source, target)
    state_nodes = get_nodes(G, "state")
    if not nx.has_path(G, source, target):
        return pd.DataFrame(columns=["Length", "Path", "Sign", "Complementary subsystem", "Net feedback", "Absolute feedback",
                                     "Positive feedback", "Negative feedback", "Weighted feedback", "Weighted path", "System path"])
    net_fb = complementary_feedback(G, source=source, target=target, form="signed")
    absolute_fb = complementary_feedback(G, source=source, target=target, form="binary")
    path_signs = get_paths(G, source=source, target=target, form="signed")["Product"]
    paths = list(net_fb["Path"])
    subsystem_nodes = [[n for n in state_nodes if n not in set(path)] for path in paths]
    net_m = sp.Matrix(net_fb["Feedback"].tolist())
    abs_m = sp.Matrix(absolute_fb["Feedback"].tolist())
    weighted_fb = get_weight(net_m, abs_m, sp.Integer(0))
    positive_fb = get_positive(net_m, abs_m)
    negative_fb = get_negative(net_m, abs_m)
    n = len(paths)
    paths_df = pd.DataFrame(
        {
            "Length": [len(path) - 1 for path in paths],
            "Path": paths,
            "Sign": ["+" if sign == 1 else "−" for sign in path_signs],
            "Complementary subsystem": [tuple(nodes) for nodes in subsystem_nodes],
            "Net feedback": [net_m[i] for i in range(n)],
            "Absolute feedback": [abs_m[i] for i in range(n)],
            "Positive feedback": [positive_fb[i] for i in range(n)],
            "Negative feedback": [negative_fb[i] for i in range(n)],
            "Weighted feedback": [weighted_fb[i] for i in range(n)],
            "Weighted path": [-path_signs[i] * weighted_fb[i] for i in range(n)],
            "System path": [-path_signs[i] * net_m[i] for i in range(n)],
        }
    )
    return paths_df

_SHARE_STATS = ["Mean", "Standard deviation", "5th percentile", "Lower quartile", "Median", "Upper quartile", "95th percentile"]
_PATHWAY_COLUMNS = ["Length", "Path", "Sign", "Present", "Positive", "Negative", "Zero", *_SHARE_STATS, "Dominant", "Undefined"]
_DRAW_COLUMNS = ["Draw", "Structure", "Path", "Present", "Effect", "Share", "Pathway weight"]

def _simulate_pathway_effects(
    G: nx.DiGraph,
    source: str,
    target: str,
    n_sim: int,
    dist: str,
    seed: int,
    uncertain_interactions: str,
    pair_reciprocal: bool,
    observe: Optional[str] = None,
    sims: Optional[dict] = None,
) -> Tuple[list, np.ndarray, dict]:
    """Pathways from source to target and their effect in each stable simulation."""
    _check_source_target(G, source, target)
    state_nodes = get_nodes(G, "state")
    path_nodes = [[source]] if source == target else list(nx.all_simple_paths(G, source, target))
    if sims is None:
        sims = get_simulations(
            G,
            n_sim=n_sim,
            dist=dist,
            seed=seed,
            perturb=(source, 1),
            observe=_parse_observations(observe) if observe else None,
            return_samples=True,
            uncertain_interactions=uncertain_interactions,
            pair_reciprocal=pair_reciprocal,
        )
    if "samples" not in sims:
        raise ValueError("Simulations need return_samples=True.")
    presses = sims["perturb"]
    if len(presses) > 1 or any(node != source for node, _ in presses):
        raise ValueError(f"Simulations must press only {source}.")
    press_sign = presses[0][1] if presses else 1
    samples = sims["samples"]
    nodes = state_nodes + get_nodes(G, "input") + get_nodes(G, "output")
    if sims["all_nodes"] != nodes:
        differ = sorted(set(nodes) ^ set(sims["all_nodes"]), key=str) or [n for n, m in zip(nodes, sims["all_nodes"]) if n != m]
        raise ValueError(f"Simulations are for a different graph: {', '.join(map(str, differ))}.")
    signs = {(u, v): sign for u, v, sign in G.edges(data="sign", default=1)}
    changed = sorted({edge for edge, _ in signs.items() ^ sims["signs"].items()})
    if changed:
        raise ValueError(f"Simulations are for a different graph: {', '.join(f'{u} -> {v}' for u, v in changed)}.")
    n_stable = len(sims["effects"])
    if any(len(values) != n_stable for values in [sims["structures"], *samples.values()]):
        raise ValueError("Simulation arrays differ in length.")
    node_id = {n: i for i, n in enumerate(state_nodes)}
    A = np.zeros((n_stable, len(state_nodes), len(state_nodes)))
    for u, v in G.edges():
        if u in node_id and v in node_id:
            A[:, node_id[v], node_id[u]] = G[u][v].get("sign", 1) * samples[f"{_edge_prefix(G, u, v)}_{v},{u}"]
    det_system = np.linalg.det(-A)
    terms = np.empty((n_stable, len(path_nodes)))
    for j, path in enumerate(path_nodes):
        product = np.ones(n_stable)
        for u, v in zip(path, path[1:]):
            product = product * G[u][v].get("sign", 1) * samples[f"{_edge_prefix(G, u, v)}_{v},{u}"]
        complement = [node_id[n] for n in state_nodes if n not in path]
        block = -A[:, complement][:, :, complement]
        det_complement = np.linalg.det(block)
        if not np.diagonal(block, axis1=1, axis2=2).all():
            k = len(complement)
            patterns, pattern_of = np.unique(block.reshape(n_stable, -1) != 0, axis=0, return_inverse=True)
            matched = np.zeros(len(patterns), dtype=bool)
            for p, pattern in enumerate(patterns):
                matched[p] = _has_cycle_cover(pattern.reshape(k, k))
            det_complement[~matched[pattern_of]] = 0
        terms[:, j] = press_sign * product * det_complement / det_system
    return path_nodes, terms, sims

def pathway_effects(
    G: nx.DiGraph,
    source: str,
    target: str,
    n_sim: int = 10000,
    dist: Literal["uniform", "weak", "moderate", "strong", "uniform_two_oom"] = "uniform",
    seed: int = 42,
    uncertain_interactions: Literal["sample", "enumerate"] = "sample",
    pair_reciprocal: bool = True,
    observe: str = "",
    sims: Optional[dict] = None,
    draws: bool = False,
) -> pd.DataFrame:
    """Simulate the effect transmitted along each causal pathway from source to target.

    Indices follow Levins and Dambacher (matrix order): $A = [a_{uv}]$ is the community matrix,
    with $a_{uv}$ the direct effect of $v$ on $u$; $i$ is the response node, $j$ the pressed node,
    and $w_{ij}$ describes the response of $i$ to a positive press on $j$. Each pathway $p$ is one
    simple directed pathway from $j$ to $i$, and $q$ runs over all such pathways, including $p$.
    The signed weight of $p$ is
    $w_p = P_p F_{\\bar p} \\,/\\, \\sum_{q\\,:\\,j \\to i} |P_q F_{\\bar q}|$, in $[-1, 1]$,
    where $P_p$ is the product of the link coefficients along $p$, $\\bar p$ is the set of nodes
    not on $p$, and $F_{\\bar p}$ is the feedback of the subsystem $\\bar p$ (Levins'
    complementary feedback), 1 when $\\bar p$ is empty. $F_{\\bar p}$ has its sign built in, as
    $\\det(-A)$ of the nodes in $\\bar p$; complementary_feedback returns Levins' signed value,
    which is minus this (-1 when $\\bar p$ is empty). Weights add: any set of pathways, such as
    those not shown, has the sum of its $w_p$ as its weight, and summing over all pathways gives
    the All pathways weight $w_{ij}$, which has the same sign as $(-A)^{-1}_{ij}$ in a stable
    draw. $w_{ij}$ is $\\pm 1$ when every pathway has the same sign and near 0 when they cancel.
    Inputs and outputs are extra nodes of the augmented graph: their links are ordinary links of a
    pathway, and $\\bar p$ holds state nodes only, so a direct input-to-output pathway, which
    touches no state node, has the whole system as its complementary subsystem. Weights are
    computed per stable draw, then summarised.

    Unlike the count-based weighted prediction $W$ of Dambacher et al. (2002)
    (weighted_predictions_matrix), which counts the terms of the press response by sign with every
    strength set to 1, $w_{ij}$ uses link strengths and nets the terms within each pathway before
    taking absolute values, so it need not equal $W$ even at unit strengths. weighted_paths gives a
    counted weight within one pathway's complementary feedback. The decomposition is an algebraic
    identity for any matrix, but reading it as a press response needs a stable equilibrium, so
    only stable draws are used.

    Args:
        G: NetworkX DiGraph representing signed digraph model
        source: Source node (state or input)
        target: Target node (state or output)
        n_sim: Stable draws matching observe, per structure when uncertain_interactions='enumerate'.
        dist: Distribution for sampling interaction strengths
        seed: Random seed
        uncertain_interactions: Sample uncertain interactions, or average every structure equally.
        pair_reciprocal: Keep or drop reciprocal dashed edges together.
        observe: Observation string (node:sign, comma-separated allowed) to condition on
        sims: Stable draws from get_simulations with return_samples=True,
            pressing only source or nothing, used instead of new simulations; n_sim, dist, seed,
            uncertain_interactions and pair_reciprocal are then ignored, and observe keeps the
            draws whose responses match.
        draws: Return one row per draw and path instead of the summary table.

    Returns:
        pd.DataFrame: The summary table by default. A draw in which every path has zero effect
        has no weights. The table gives pathway length, sign, share of draws containing every
        link of the path, sign frequencies, the mean, standard deviation and 5th, 25th, 50th,
        75th and 95th percentiles of the path's weight $w_p$ over draws with weights,
        the share of those draws in which the path has the largest absolute effect (Dominant),
        and the share of draws without weights (Undefined), sorted by mean absolute weight.
        The same statistics of $w_{ij}$ are in table.attrs["Pathway weight"], a dict keyed by
        column name (NaN when no draw has weights).
        With draws=True, the table gives the draw's index in the stable simulations, the bit
        mask of its present uncertain interactions (Structure), the path, whether every link
        of the path is present, the path's effect $P_p F_{\\bar p} / \\det(-A)$ (its term of
        $(-A)^{-1}_{ij}$), its weight $w_p$ (Share), and the draw's $w_{ij}$
        (Pathway weight).

    References:
        - Levins, R. (1974). The qualitative analysis of partially specified systems. Annals of the New York Academy of Sciences 231, 123–138.
        - Puccia, C.J., Levins, R. (1985). Qualitative Modeling of Complex Systems: An Introduction to Loop Analysis and Time Averaging. Harvard University Press.
        - Dambacher, J.M., Li, H.W., Rossignol, P.A. (2002). Relevance of Community Structure in Assessing Indeterminacy of Ecological Predictions. Ecology 83, 1372–1385.
        - Dambacher, J.M., Li, H.W., Rossignol, P.A. (2003). Qualitative predictions in model ecosystems. Ecological Modelling 161, 79–93.

    Examples:
        ```python
        from qmm import pathway_effects, load_digraph
        pathway_effects(load_digraph("snowshoe_rp"), 'R', 'P', n_sim=1000)
        #    Length       Path Sign  Present  Positive  Negative  Zero  Mean  Standard deviation  5th percentile  Lower quartile  Median  Upper quartile  95th percentile  Dominant  Undefined
        # 0       2  (R, C, P)    +      1.0       1.0       0.0   0.0   1.0                 0.0             1.0             1.0     1.0             1.0              1.0       1.0        0.0
        # 1       1     (R, P)    +      1.0       0.0       0.0   1.0   0.0                 0.0             0.0             0.0     0.0             0.0              0.0       0.0        0.0

        pathway_effects(load_digraph("snowshoe_rp"), 'R', 'P', n_sim=1000).attrs["Pathway weight"]
        # {'Mean': 1.0, 'Standard deviation': 0.0, '5th percentile': 1.0, 'Lower quartile': 1.0, 'Median': 1.0,
        #  'Upper quartile': 1.0, '95th percentile': 1.0}
        ```
    """
    _check_source_target(G, source, target)
    if not nx.has_path(G, source, target):
        table = pd.DataFrame(columns=_DRAW_COLUMNS if draws else _PATHWAY_COLUMNS)
        if not draws:
            table.attrs["Pathway weight"] = dict.fromkeys(_SHARE_STATS, np.nan)
        return table
    path_nodes, terms, sims = _simulate_pathway_effects(G, source, target, n_sim, dist, seed, uncertain_interactions, pair_reciprocal, observe, sims)
    groups = {edge: i for i, group in enumerate(sims["interactions"]) for edge in group}
    structures = np.array(sims["structures"], dtype=object)
    present = np.empty(terms.shape, dtype=bool)
    for j, path in enumerate(path_nodes):
        bits = sum(1 << groups[edge] for edge in zip(path, path[1:]) if edge in groups)
        present[:, j] = (structures & bits) == bits
    index = np.arange(len(terms))
    if observe:
        effects = np.asarray(sims["effects"])
        if effects.ndim != 2:
            raise ValueError("Observations require a perturbation.")
        responders = get_nodes(G, "state") + get_nodes(G, "output")
        observed = _parse_observations(observe)
        unknown = [node for node, _ in observed if node not in responders]
        if unknown:
            raise ValueError(f"Unknown observation node(s): {unknown}. Valid response nodes: {responders}")
        mask = np.all([np.sign(effects[:, responders.index(node)]) == sign for node, sign in observed], axis=0)
        terms, present, index = terms[mask], present[mask], index[mask]
    if not len(terms):
        raise ValueError("No simulations match observe.")
    size = np.abs(terms)
    total = size.sum(axis=1)
    defined = total > 0
    shares = np.full(terms.shape, np.nan)
    shares[defined] = terms[defined] / total[defined, None]
    weight = shares.sum(axis=1)
    if draws:
        n_paths = len(path_nodes)
        return pd.DataFrame(
            {
                "Draw": np.repeat(index, n_paths),
                "Structure": np.repeat(structures[index], n_paths),
                "Path": [tuple(path) for path in path_nodes] * len(terms),
                "Present": present.ravel(),
                "Effect": terms.ravel(),
                "Share": shares.ravel(),
                "Pathway weight": np.repeat(weight, n_paths),
            }
        )
    signs = np.sign(terms)
    # The last column is the pathway weight, summarised like a path's share.
    defined_shares = np.column_stack([shares, weight])[defined]
    n_defined = len(defined_shares)
    n_columns = len(path_nodes) + 1
    if n_defined:
        quantiles = np.percentile(defined_shares, [5, 25, 50, 75, 95], axis=0)
        mean, magnitude = defined_shares.mean(axis=0), np.abs(defined_shares).mean(axis=0)
        dominant = np.bincount(size[defined].argmax(axis=1), minlength=len(path_nodes)) / n_defined
    else:
        quantiles = np.full((5, n_columns), np.nan)
        mean = magnitude = np.full(n_columns, np.nan)
        dominant = np.full(len(path_nodes), np.nan)
    sd = defined_shares.std(axis=0, ddof=1) if n_defined > 1 else np.full(n_columns, np.nan)
    stats = dict(zip(_SHARE_STATS, [mean, sd, *quantiles]))
    paths_df = pd.DataFrame(
        {
            "Length": [len(path) - 1 for path in path_nodes],
            "Path": [tuple(path) for path in path_nodes],
            "Sign": [_sign_string(G, path) for path in path_nodes],
            "Present": present.mean(axis=0),
            "Positive": (signs > 0).mean(axis=0),
            "Negative": (signs < 0).mean(axis=0),
            "Zero": (signs == 0).mean(axis=0),
            **{name: values[:-1] for name, values in stats.items()},
            "Dominant": dominant,
            "Undefined": 1 - n_defined / len(terms),
        }
    )
    order = np.argsort(-np.nan_to_num(magnitude[:-1]), kind="stable")
    paths_df = paths_df.iloc[order].reset_index(drop=True)
    paths_df.attrs["Pathway weight"] = {name: float(values[-1]) for name, values in stats.items()}
    return paths_df
