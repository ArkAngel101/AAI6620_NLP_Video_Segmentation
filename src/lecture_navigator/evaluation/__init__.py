"""Evaluation framework (OWNER: Abhishek).

* ``segmentation`` -- boundary P/R/F1 (strict and +/-tolerance), Pk, WindowDiff, per-doc scores
* ``retrieval``    -- +/-15 s hit rule, Hit@{1,3,5}, MRR, latency, paired system comparisons
* ``titles``       -- ROUGE-L, BERTScore, blinded manual rating sheets
* ``agreement``    -- query-range inter-annotator agreement (binned Cohen's kappa, IoU, rule)
* ``stats``        -- bootstrap CIs, paired bootstrap tests, Holm correction, Cohen's kappa
* ``tables``       -- Markdown / CSV / LaTeX tables with CIs and best-in-column bolding

Any retriever is evaluated through the ``Retriever`` protocol (retrieval/base.py); any segmenter
through the ``Segmenter`` protocol (segmentation/baselines/base.py), including Bijay's model via
``LearnedSegmenter``.
"""
