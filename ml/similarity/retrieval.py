"""Exact retrieval, evidence priorities and a separate stratified audit sample."""

import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np

from .review_graph import edge, inspect_graph


def distribution(values):
    quantiles = np.quantile(values, [0.05, 0.5, 0.95, 0.99])
    return dict(pairs=len(values), quantiles=quantiles.round(6).tolist())


def neighbors(cosine, fruits):
    global_ids, fruit_ids, gaps = [], [], []
    for i, row in enumerate(cosine):
        order = np.argsort(-row, kind="stable")
        order = order[order != i]
        global_ids.append(order[:10].tolist())
        fruit_ids.append(order[fruits[order] == fruits[i]][:10].tolist())
        gaps.append(round(float(row[order[0]] - row[order[1]]), 6))
    return global_ids, fruit_ids, gaps


def sample_pairs(fruits, cosine, previous, controls, mutual):
    """Fixed sample per fruit. Reserve controls and both apple sequences."""
    rng = np.random.default_rng(42)
    audit = []
    excluded = {i for pair in controls for i in pair}
    for fruit in sorted(set(fruits)):
        indices = [i for i in np.flatnonzero(fruits == fruit).tolist() if i not in excluded]
        pools = {"new": [], "previous": [], "outside": []}
        for pos, i in enumerate(indices):
            for j in indices[pos + 1:]:
                pair = i, j
                if pair in previous:
                    if "file" not in previous[pair]:
                        pools["previous"].append(pair)
                elif pair in mutual:
                    pools["new"].append(pair)
                else:
                    pools["outside"].append(pair)
        for source, pairs in pools.items():
            pairs.sort(key=lambda pair: cosine[pair])
            for band, chunk in enumerate(np.array_split(np.arange(len(pairs)), 3)):
                if len(chunk):
                    i, j = pairs[rng.choice(chunk)]
                    audit.append([i, j, source, band])
    return audit


def rank(data, cosine, controls, directory):
    start = perf_counter()
    photos = data["photos"]
    labels = np.array([Path(p[0]).parent.name for p in photos])
    fruits = np.array([s.removeprefix("Fresh").removeprefix("Rotten") for s in labels])
    top, within, gaps = neighbors(cosine, fruits)
    mutual = {edge(i, ids[0]) for i, ids in enumerate(top) if top[ids[0]][0] == i}
    same_mutual = {edge(i, ids[0]) for i, ids in enumerate(within) if within[ids[0]][0] == i}
    previous = {(i, j): tags for i, j, tags in data["candidates"]}
    sift = {p for p, tags in previous.items() if "SIFT" in tags}
    support = {(i, j): n for i, j, n, *_ in data["scores"]}
    groups, bridges, cuts, largest = inspect_graph(photos, sift, support)
    significant = {p for p, sizes in bridges.items() if sizes[0] >= 2}
    additions = mutual - previous.keys()
    audit = sample_pairs(fruits, cosine, previous, controls, mutual)

    def category(pair):
        a, b = pair
        tags = previous.get(pair, [])
        if "file" in tags:
            return "copy"
        if labels[a] != labels[b]:
            return "cross"
        if pair in significant:
            return "bridge"
        if pair in sift and support[pair] >= 15:
            return "joint" if b in top[a] and a in top[b] else "strong"
        if pair in additions:
            return "new"
        return "time" if tags == ["time"] else "other"

    queue = sorted(previous.keys() | additions)
    priorities = Counter(category(p) for p in queue)
    evidence = set(queue) | {(i, j) for i, j, *_ in audit} | set(controls)
    for i, (global_ids, fruit_ids) in enumerate(zip(top, within)):
        evidence.update(edge(i, j) for j in global_ids + fruit_ids)
    payload = dict(
        inventory=[p[0] for p in photos], top=top, within=within, gaps=gaps,
        mutual=sorted(mutual), same_mutual=sorted(same_mutual),
        evidence=[[i, j, round(float(cosine[i, j]), 6)] for i, j in sorted(evidence)],
        queue=[[i, j, category((i, j))] for i, j in queue],
        groups=groups, bridges=[[i, j, *v] for (i, j), v in sorted(bridges.items())],
        cuts=cuts, audit=audit,
    )
    target = directory / "retrieval.json"
    target.write_text(json.dumps(payload, separators=(",", ":")))
    # Only the upper triangle contributes to pair statistics.
    i, j = np.triu_indices(len(photos), k=1)
    values = cosine[i, j]
    same = labels[i] == labels[j]
    same_fruit = fruits[i] == fruits[j]
    distant = sum(labels[a] == labels[b] and abs(
        int(Path(photos[a][0]).stem.split("(")[1][:-1]) -
        int(Path(photos[b][0]).stem.split("(")[1][:-1])) >= 50 for a, b in additions)
    return dict(
        mutual=len(mutual), fruit_mutual=len(same_mutual), new=len(additions),
        common=len(mutual & previous.keys()), common_sift=len(mutual & sift),
        distant_new=distant, priorities=priorities, audit=Counter(x[2] for x in audit),
        components=len(groups), bridges=len(bridges), inner_bridges=len(significant),
        articulation=len(cuts), largest=largest, quantile_levels=[0.05, 0.5, 0.95, 0.99],
        same_class=distribution(values[same]), cross_class=distribution(values[~same]),
        opposite_quality_same_fruit=distribution(values[~same & same_fruit]),
        ranking_and_graph_s=perf_counter() - start,
    )
