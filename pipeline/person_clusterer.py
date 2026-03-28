"""Cluster face embeddings with DBSCAN to identify unique individuals."""

from __future__ import annotations

import numpy as np

from config.settings import CLUSTER_EPS, CLUSTER_MIN_SAMPLES
from pipeline.aggregator import AggregatedResults


def cluster_persons(results: AggregatedResults) -> None:
    """
    Run DBSCAN over all face embeddings, write cluster IDs back into
    det.meta['cluster_id'], and set results.unique_person_count /
    results.person_clusters.
    """
    # Collect qualifying (img_result, detection, embedding) triples
    triples = []
    for img_result in results.image_results:
        for det in img_result.face_detections:
            emb = det.meta.get("embedding")
            if emb is not None:
                triples.append((img_result, det, emb))

    if not triples:
        results.unique_person_count = 0
        results.person_clusters = {}
        return

    matrix = np.stack([t[2] for t in triples])  # (N, 512)

    from sklearn.cluster import DBSCAN

    labels = DBSCAN(
        eps=CLUSTER_EPS,
        min_samples=CLUSTER_MIN_SAMPLES,
        metric="cosine",
    ).fit_predict(matrix)

    # Write cluster IDs back and build per-cluster image lists
    clusters: dict[int, list] = {}
    for (img_result, det, _), label in zip(triples, labels):
        det.meta["cluster_id"] = int(label)
        clusters.setdefault(int(label), [])
        if img_result.path not in clusters[int(label)]:
            clusters[int(label)].append(img_result.path)

    results.unique_person_count = len(set(int(l) for l in labels if l != -1))
    # If min_samples=1 there should be no -1, but handle it gracefully
    if -1 in clusters:
        results.unique_person_count = len(clusters) - 1
    else:
        results.unique_person_count = len(clusters)

    results.person_clusters = clusters
