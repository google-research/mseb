# FSD50K Clustering

Evaluates how well embeddings group by sound event categories on the
single-label subset of FSD50K (propagated AudioSet Ontology ancestor labels are
stripped, retaining only clips with a single unpropagated leaf label).

-   **Goal:** Cluster audio clips such that clips belonging to the same AudioSet
    leaf class are grouped together.
