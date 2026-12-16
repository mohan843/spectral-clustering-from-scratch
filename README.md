# Spectral Clustering from Scratch

A dependency-free unsupervised-learning mini-project that builds an RBF similarity graph, computes a normalized spectral embedding, and applies k-means in the embedding space.

## Overview

Spectral clustering uses graph structure to find groups that may not be well represented by geometric centroids in the original feature space. Similar observations receive strong edges. Eigenvector-like directions of the normalized affinity matrix expose that graph structure to a simple clustering step.

## Problem statement

Group numeric observations by connectivity and local similarity, then expose the graph-based representation used to obtain the cluster labels.

## Features

- RBF affinity graph construction.
- Degree-normalized spectral embedding.
- Deterministic power iteration with seeded initialization.
- k-means clustering in the embedded space.
- CSV input, CLI output, sample data, and unit tests.
- Standard library only.

## Technology stack

- Python 3.10+
- Unsupervised machine learning
- Graph-based spectral clustering
- RBF similarity, power iteration, and k-means
- Python `math`, `random`, `csv`, and `argparse`

## Installation

```bash
git clone https://github.com/mohan843/spectral-clustering-from-scratch.git
cd spectral-clustering-from-scratch
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
```

No third-party dependencies are required.

## Input format

The CSV must contain an `id` column and numeric `x` and `y` columns:

```csv
id,x,y
A1,0.0,0.1
A2,0.2,-0.1
```

## Execution

```bash
python spectral.py data/points.csv --clusters 3 --gamma 0.1
```

## Sample output

```text
Points: 9 | clusters: 3 | gamma: 0.1
  A1: cluster=0
  A2: cluster=1
  A3: cluster=1
  B1: cluster=2
  B2: cluster=2
  B3: cluster=2
  C1: cluster=2
  C2: cluster=2
  C3: cluster=2
```

Cluster IDs are labels assigned by the embedding-space k-means step and have no intrinsic meaning.

## Testing

```bash
python -m unittest discover -s tests -v
```

## How it works

The RBF graph assigns weights using `exp(-gamma * squared_distance)`. The normalized affinity matrix reduces the effect of points with many neighbors. Power iteration extracts orthogonal directions from this matrix. A final k-means step groups rows of the resulting spectral embedding.

## Limitations and responsible use

The implementation is intended for small datasets and uses a simple power iteration procedure rather than a production eigensolver. Results depend on gamma, cluster count, initialization, and feature scale. Cluster labels are exploratory and should be checked for stability and domain meaning.

## Future improvements

- Add eigengap analysis for choosing the cluster count.
- Support arbitrary feature columns and standardization.
- Implement sparse graphs with nearest-neighbor affinities.
- Add normalized Laplacian variants and stronger eigensolvers.
- Report silhouette scores and graph connectivity diagnostics.
