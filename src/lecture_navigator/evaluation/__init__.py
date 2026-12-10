"""OWNER: Abhishek -- evaluation framework.

TODO: Boundary F1 / Pk / WindowDiff, ROUGE-L / BERTScore, Recall@{1,3,5} / MRR with the
+/-15 s tolerance rule, 95% bootstrap CIs, ablation tables, Cohen's kappa.
Evaluate any retriever through the `Retriever` protocol in retrieval/base.py, and any
segmenter through segmentation.predict (BoundaryPredictor + pick_boundaries).
"""
