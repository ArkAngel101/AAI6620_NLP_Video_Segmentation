"""Data layer (OWNER: Abhishek).

* ``ytseg``    -- YTSeg download/normalisation, boundary labels, windowing, title pairs
* ``eda``      -- descriptive statistics + derived hyper-parameters (train split only)
* ``eval_set`` -- MIT OCW evaluation set: lecture manifest, licence audit, queries,
                  dev/test split, peer-annotation agreement (Cohen's kappa)

On-disk formats are specified in docs/interfaces.md.
"""
