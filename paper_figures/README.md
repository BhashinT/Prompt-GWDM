# Published figures

The figures of Thakore & Ando (2026), [arXiv:2609.28626](https://arxiv.org/abs/2609.28626),
exactly as they appear in the paper. They are kept here unchanged as a reference:
the scripts write to `figures/`, so re-running them never overwrites these.

| Paper figure | Files | Produced by |
|---|---|---|
| Fig. 1, ensemble `F(f)` statistics | `ensemble_{6,10,20,40,80,100}keV.pdf` | `scripts/run_ensemble.py` |
| Fig. 2, minimum-subhalo-mass sweep | `msub_sweep_{6,10,20,40,80,100}keV.pdf` | `scripts/run_msub_sweep.py` |
| Fig. 3, prompt-cusp comparison | `cusp_comparison_40keV.pdf` | `scripts/run_cusp_comparison.py` |
| Fig. 4, abundance vs cusp mass share | `cusp_window.pdf` | `scripts/run_cusp_window.py` |

The ensembles are statistical. A rerun with the same seeds and settings reproduces them,
apart from styling details introduced when the plotting code was consolidated.
