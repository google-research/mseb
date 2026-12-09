# FSD50K Clustering

Evaluates how well embeddings group by sound event categories on FSD50K after
stripping propagated AudioSet Ontology ancestor labels:

-   **`FSD50KTestClustering`:** Retains only clips with a single unpropagated
    leaf label and evaluates hard `MiniBatchKMeans` clustering with `VMeasure`.
-   **`FSD50KMultiLabelTestClustering`:** Evaluates all clips with one or more
    unpropagated leaf labels using Simplex / Convex-Hull Soft K-Means and
    `SoftVMeasure` (primary), `ExtendedBCubedF1`, and `ONMI`.

-   **Goal:** Cluster audio clips such that clips sharing AudioSet leaf
    categories are grouped together.
