"""Structural diagnostics only. Edges are hypotheses, never specimen assignments."""

from collections import Counter
from pathlib import Path

import networkx as nx


def edge(a, b):
    return min(a, b), max(a, b)


def inspect_graph(photos, sift, support):
    graph = nx.Graph()
    graph.add_nodes_from(range(len(photos)))
    graph.add_edges_from(sorted(sift))
    groups, bridges, cuts, largest = [], {}, [], []
    components = sorted(nx.connected_components(graph), key=lambda g: (-len(g), min(g)))
    for nodes in components:
        if len(nodes) == 1:
            break
        sub = graph.subgraph(nodes)
        groups.append(sorted(nodes))
        points = sorted(nx.articulation_points(sub))
        cuts.extend(points)
        widths = []
        work = sub.copy()
        for a, b in nx.bridges(sub):
            work.remove_edge(a, b)
            n = len(nx.node_connected_component(work, a))
            work.add_edge(a, b)
            sides = sorted([n, len(nodes) - n])
            pair = edge(a, b)
            bridges[pair] = sides
            widths.append((sides, pair))
        if len(nodes) >= 30:
            examples = [dict(pair=[Path(photos[i][0]).stem for i in pair],
                             sides=sizes, inliers=support[pair])
                        for sizes, pair in sorted(widths, reverse=True)[:5]]
            strong = nx.Graph()
            strong.add_nodes_from(nodes)
            strong.add_edges_from((a, b) for a, b in sub.edges if support[edge(a, b)] >= 15)
            largest.append(dict(classes=dict(Counter(photos[i][0].split("/")[0] for i in nodes)),
                                size=len(nodes), bridges=len(widths), articulation=len(points),
                                strong_sizes=sorted(map(len, nx.connected_components(strong)), reverse=True),
                                examples=examples))
    return groups, bridges, cuts, largest
