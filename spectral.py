"""Spectral clustering with an RBF affinity graph and deterministic k-means."""
from __future__ import annotations

import argparse
import csv
import math
import random
from pathlib import Path
from typing import Sequence


def squared_distance(left: Sequence[float], right: Sequence[float]) -> float:
    if len(left) != len(right): raise ValueError("vectors must have equal dimensions")
    return sum((a - b) ** 2 for a, b in zip(left, right))


def affinity_matrix(points: Sequence[Sequence[float]], gamma: float = 1.0) -> list[list[float]]:
    if not points or gamma <= 0: raise ValueError("points must be non-empty and gamma must be positive")
    size = len(points); matrix = [[0.0] * size for _ in range(size)]
    for i in range(size):
        for j in range(i + 1, size): matrix[i][j] = matrix[j][i] = math.exp(-gamma * squared_distance(points[i], points[j]))
    return matrix


def normalize(vector: list[float]) -> list[float]:
    length = math.sqrt(sum(value * value for value in vector))
    return [value / length for value in vector] if length else vector


def spectral_embedding(points: Sequence[Sequence[float]], dimensions: int = 2, iterations: int = 100, gamma: float = 0.1, seed: int = 7) -> list[list[float]]:
    if len(points) < dimensions or dimensions < 1 or iterations < 1: raise ValueError("invalid points, dimensions, or iterations")
    affinity = affinity_matrix(points, gamma); degrees = [sum(row) for row in affinity]
    normalized = [[affinity[i][j] / math.sqrt(degrees[i] * degrees[j]) if degrees[i] and degrees[j] else 0.0 for j in range(len(points))] for i in range(len(points))]
    rng = random.Random(seed); vectors: list[list[float]] = []
    for component in range(dimensions + 1):
        vector = normalize([rng.uniform(-1, 1) for _ in points])
        for _ in range(iterations):
            updated = [sum(normalized[i][j] * vector[j] for j in range(len(points))) for i in range(len(points))]
            for previous in vectors:
                projection = sum(a * b for a, b in zip(updated, previous)); updated = [value - projection * basis for value, basis in zip(updated, previous)]
            vector = normalize(updated)
        vectors.append(vector)
    return [[vectors[dimension][index] for dimension in range(1, dimensions + 1)] for index in range(len(points))]


def kmeans(points: Sequence[Sequence[float]], clusters: int = 2, iterations: int = 50) -> list[int]:
    if not points or clusters < 1 or clusters > len(points): raise ValueError("invalid points or cluster count")
    centroids = [list(points[index]) for index in range(clusters)]
    labels = [0] * len(points)
    for _ in range(iterations):
        new_labels = [min(range(clusters), key=lambda cluster: squared_distance(point, centroids[cluster])) for point in points]
        if new_labels == labels and _ > 0: break
        labels = new_labels
        for cluster in range(clusters):
            members = [point for point, label in zip(points, labels) if label == cluster]
            if members: centroids[cluster] = [sum(point[d] for point in members) / len(members) for d in range(len(points[0]))]
    return labels


def spectral_cluster(points: Sequence[Sequence[float]], clusters: int = 2, gamma: float = 0.1, seed: int = 7) -> list[int]:
    return kmeans(spectral_embedding(points, clusters, gamma=gamma, seed=seed), clusters)


def load_csv(path: str | Path) -> tuple[list[str], list[list[float]]]:
    with Path(path).open(encoding="utf-8", newline="") as handle: rows = list(csv.DictReader(handle))
    if not rows or not {"id", "x", "y"}.issubset(rows[0]): raise ValueError("CSV must contain id, x, and y columns")
    return [row["id"] for row in rows], [[float(row["x"]), float(row["y"])] for row in rows]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__); parser.add_argument("input", type=Path); parser.add_argument("--clusters", type=int, default=3); parser.add_argument("--gamma", type=float, default=0.1)
    args = parser.parse_args(); identifiers, points = load_csv(args.input); labels = spectral_cluster(points, args.clusters, args.gamma)
    print(f"Points: {len(points)} | clusters: {args.clusters} | gamma: {args.gamma}")
    for identifier, label in zip(identifiers, labels): print(f"  {identifier}: cluster={label}")
    return 0


if __name__ == "__main__": raise SystemExit(main())
