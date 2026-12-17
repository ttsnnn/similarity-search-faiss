# Similarity Search with FAISS

## Overview

This project explores exact and approximate nearest neighbor search methods using the FAISS library. The experiments are performed on the Fashion-MNIST dataset, which contains 70,000 grayscale images of clothing items.

Each image is represented as a 784-dimensional vector, where each feature corresponds to a pixel intensity. The goal is to find the five most similar images for each query and compare the performance of different search algorithms.

## Technologies

- Python
- NumPy
- Pandas
- Matplotlib
- Scikit-learn
- FAISS (CPU)

## Features

- Loading and preprocessing the Fashion-MNIST dataset.
- Converting 28×28 images into 784-dimensional vectors.
- Exact nearest neighbor search using Euclidean distance.
- Approximate nearest neighbor search using HNSW and IVF.
- Measuring index construction time and average query time.
- Evaluating approximate search quality using Recall@5.
- Visualizing query images and their nearest neighbors.

## Dataset

**Fashion-MNIST** contains 70,000 grayscale images of clothing items, each with a resolution of 28×28 pixels.

The dataset is divided into two collections:

- **Main collection:** 60,000 images used to build the search indexes.
- **Query collection:** 1,000 images used to test the search methods.

Each image is flattened into a 784-dimensional `float32` vector. Feature scaling is not applied because all pixel values have the same range (0–255).

## Search Methods

The project compares three nearest neighbor search approaches.

### 1. Exact Search — IndexFlatL2

The exact search method calculates the Euclidean distance between a query vector and every vector in the main collection.

It guarantees that the nearest neighbors are found, making it a reference for evaluating approximate methods. However, its query time increases with the size of the collection.

### 2. HNSW — Hierarchical Navigable Small World

HNSW is a graph-based approximate nearest neighbor search algorithm. It organizes data points into multiple graph layers, allowing the search to start at a sparse upper layer and progressively move toward closer neighbors in lower layers.

The implementation uses:
- `M = 32` — maximum number of connections per layer.
- `efConstruction = 40` — controls the quality of the graph during index construction.
- `efSearch = 16` — controls the search effort during querying.

### 3. IVF — Inverted File Index

IVF divides the vector collection into clusters using K-means. During a query, the algorithm identifies the nearest cluster centroids and searches only within the selected clusters.

The implementation uses:
- `nlist = 256` — number of clusters.
- `nprobe = 10` — number of clusters examined during a query.

The number of searched clusters affects the trade-off between search speed and recall.

## Results and Observations

The average query time, index construction time, and Recall@5 are used to compare the methods.

### Performance Comparison

| Method | Index Construction Time | Average Query Time | Recall@5 |
|---|---:|---:|---:|
| Exact Search | — | 8.553 ms | — |
| HNSW | 3.34 s | 0.109 ms | 0.992 |
| IVF | 1.07 s | 0.553 ms | 0.995 |

*The reported values were obtained during the experiment and may vary depending on hardware and execution conditions.*

### Key Observations

- **Exact Search** guarantees the correct nearest neighbors but has the longest query time.
- **HNSW** provides the fastest approximate search, reducing the average query time significantly while maintaining a Recall@5 of 0.992. Its main drawback is the longer index construction time and additional memory required for the graph.
- **IVF** builds its index faster than HNSW and achieves the highest Recall@5 of 0.995. However, its query time is higher than HNSW's.

### Individual Query Visualization

The project also allows the user to select an image from the query collection and compare the five nearest neighbors returned by all three methods.

The tested queries (indices 0, 10, 100, and 999) produced identical nearest neighbors across all methods, with Recall@5 = 1.0 for each tested query.

This demonstrates that both approximate methods can return results identical to the exact search for individual queries, although their overall recall values are slightly below 1.0.

## Running the Project

### 1. Clone the repository

```bash
git clone https://github.com/ttsnnn/similarity-search-faiss.git
cd similarity-search-faiss
```

### 2. Install dependencies

```bash
pip install numpy pandas matplotlib scikit-learn faiss-cpu
```

### 3. Run the notebook

Open the Jupyter Notebook and execute the cells sequentially. The Fashion-MNIST dataset is downloaded automatically through `fetch_openml`.

## Academic Context

This project was completed as Laboratory Work 4 for the course **Technologies for Data Structure Discovery**.

**Author:** Tetiana Matviichuk  
**Group:** PT-23-1

**Topic:** Similarity Search

**Objective:** To study exact and approximate similarity search methods based on vector representations and compare their performance in terms of query time, index construction time, and search accuracy.
