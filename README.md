# Prompt-G(W)DM

Wave-optics imprints of warm-dark-matter subhalos with prompt cusps on strongly
lensed gravitational waves.

Prompt-G(W)DM computes the frequency-dependent GW amplification factor `F(f)` for
a source strongly lensed by a galaxy-scale halo. The wave-optics subhalo
population near the macro image is drawn from
[SASHIMI-W](https://github.com/shinichiroando/sashimi-w), and each subhalo carries
a prompt `rho ~ r^-3/2` cusp assigned through the
[cusp–halo relation](https://github.com/delos/cusp-halo-relation) of Delos (2025).
It extends the CDM wave-optics framework of Ando (2026) to warm dark matter, and
is the reference implementation for Thakore & Ando,
[*Wave-Optics Imprints of Warm Dark Matter Subhalos with Prompt Cusps on Strongly
Lensed Gravitational Waves*](https://arxiv.org/abs/2609.28626) (2026,
arXiv:2609.28626).

## What it does

A strongly lensed GW passing near a macro-critical curve has its small
Fermat-potential perturbations amplified by the macro magnification. Subhalos
whose Fresnel scale falls in the detector band then imprint frequency-dependent
interference on `F(f)`. The code asks whether that imprint is sensitive to the
*inner* density profile of those subhalos, or only to their abundance.

The short answer: percent-level modulations appear in the LISA band for
`m_chi >~ 40 keV`, but prompt cusps enhance them only by a few tens of per cent,
so a detection constrains substructure abundance on Fresnel scales without
diagnosing the inner profile.

## Installation

[GLoW](https://github.com/glow-astro/GLoW) provides the macro-image solver. It is
a C extension, is not on PyPI, and must be built from source. Everything else is
ordinary pip.

```bash
git clone https://github.com/BhashinT/Prompt-GWDM.git
cd Prompt-GWDM

conda env create -f environment.yml
conda activate glow_env

# GLoW (see its README for build prerequisites)
git clone https://github.com/glow-astro/GLoW.git ../GLoW
(cd ../GLoW && pip install -e .)

# this package, editable
pip install -e .
```

Verify:

```bash
python -c "import glow, prompt_gwdm; print(prompt_gwdm.__version__)"
pytest -q
```

Stock GLoW is sufficient. The brute-force solver builds its own `psi(u)` tables for
cusped subhalos, so no patched GLoW lens is required.

## Reproducing the paper figures

The published versions are in [`paper_figures/`](paper_figures/) for comparison.
Each script writes PDF and PNG into `figures/`. Runtimes are for 8 workers on an
M-series laptop; the ensembles are the expensive part.

| Script | Figure | Output | Rough cost |
|---|---|---|---|
| `scripts/run_ensemble.py` | Ensemble `F(f)` statistics per `m_chi` | `ensemble_<m>keV.pdf` | hours (500 realisations x 6 masses) |
| `scripts/run_msub_sweep.py` | `\|F(f)\|` vs minimum subhalo mass | `msub_sweep_<m>keV.pdf` | ~1 h (3 seeds x 6 masses x 5 offsets) |
| `scripts/run_cusp_comparison.py` | Cusped vs cusp-free, matched pairs | `cusp_comparison_40keV.pdf` | hours (500 realisations x 2 passes) |
| `scripts/run_cusp_window.py` | Abundance vs cusp mass share | `cusp_window.pdf` | ~4 min, then cached |
| `scripts/run_subhalo_maps.py` | Subhalo maps with and without cusps | `subhalo_map_<m>keV_<case>_seed<s>.pdf` | a few minutes |

```bash
python scripts/run_ensemble.py        --n-real 500 --n-workers 8
python scripts/run_msub_sweep.py      --seeds 42 43 44 --n-workers 3
python scripts/run_cusp_comparison.py --m-chi 40 --n-real 500 --n-workers 8
python scripts/run_cusp_window.py
python scripts/run_subhalo_maps.py    --seed 51 --m-chi 6 40 100
```

Every script takes `--help`. To check a change quickly, drop the resolution rather
than the statistics:

```bash
python scripts/run_cusp_comparison.py --n-real 4 --n-freq 16 --n-grid 256
```

### Two reproducibility traps

**Draw order.** All six `m_chi` values draw their subhalo catalogs from the same
per-seed RNG stream, in the fixed order of `prompt_gwdm.config.M_CHI_KEV`. Each
draw advances that stream, so subsetting or reordering the *draw* changes the
catalogs of every later mass. `--m-chi` therefore filters only which figures are
written; every script always draws all six. Do not edit `M_CHI_KEV` if you want the
published figures back.

**Matched pairs.** In `run_cusp_comparison.py` the cusped and cusp-free passes must
see bit-identical catalogs, which is achieved by restoring
`macro.rng.bit_generator.state` between them. If that breaks, `R` silently stops
measuring the cusp and starts measuring catalog scatter.
`tests/test_matched_pairs.py` guards the invariant.

## Layout

```
prompt_gwdm/
  __init__.py          public API
  config.py            fiducial lens/cosmology parameters and constructors
  pipeline.py          MacroLens, MicroLens, WDMMicroLens, BruteForce2DWaveOpticsMicroLens
  wdm.py               half-mode mass, mass-function suppression, cusp amplitudes and mass share
  plotting.py          figure styling and the percentile-band helper
  ensemble.py          parallel driver over realisations, strength metrics
  catalogs.py          SASHIMI-W, ported to Planck 2018   (third-party, modified)
  sashimi_c.py         SASHIMI-C CDM base and unit system (third-party)
  cusp_halo_relation/  Delos (2025) cusp-halo relation   (third-party)
scripts/               one script per figure
paper_figures/         the figures exactly as published in arXiv:2609.28626
tests/                 smoke tests and the matched-pair invariant
```

## Method

`F(f)` is evaluated by direct 2D Fresnel integration,

```
F(w) = (w / 2*pi*i) * integral d^2u  W(u) exp[ i w ( u^T A_min u / 2 - dpsi(u) ) ]
```

on a 2048^2 cell-centred grid, with a Gaussian apodisation window of width
`sigma(w) ~ w^-1/2` to suppress aliasing from outer cells, and a ratio normalisation
`F = F_GO * F_full / F_0` that cancels the smooth macro contribution, so any
residual frequency dependence is a subhalo signature. Each subhalo enters through a
tabulated 1D potential `psi(u)`. Cusped subhalos use a numerically integrated
cusp-NFW convergence, plain NFW subhalos an analytic table, and a negative NFW
counter-term imposes tidal truncation.

## Credits

Prompt-G(W)DM is written by Bhashin Thakore and Shin'ichiro Ando. It builds directly
on the following work, which should be credited alongside it:

- **Ando (2026)**, the strongly lensed CDM wave-optics framework this code extends.
  The macrolens construction and subhalo placement in `pipeline.py` follow that
  paper's reference implementation.
- **SASHIMI-W** (Dekker, Ando, Correa & Ng 2022), the semi-analytic WDM subhalo
  model, built on **SASHIMI** (Hiroshima, Ando & Ishiyama 2018; Ando, Ishiyama &
  Hiroshima 2019) and the Ludlow et al. (2016) concentration–mass relation.
  Vendored here under the MIT licence; `catalogs.py` is modified to use Planck 2018
  cosmology.
- **cusp-halo-relation** (Delos 2025), the prompt-cusp amplitude model, vendored
  under the MIT licence.
- **GLoW** (Villarrubia-Rojo et al. 2025), the wave-optics lensing package used for
  the macrolens. It is a separate install under GPL-3.0 and is not bundled.

Licences and copyright notices for the bundled code are in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## Citation

If you use Prompt-G(W)DM, please cite the software (GitHub's "Cite this repository"
button reads [CITATION.cff](CITATION.cff)), the paper it accompanies, and the papers
it relies on:

```bibtex
@article{Thakore2026,
  author        = {Thakore, Bhashin A. and Ando, Shin'ichiro},
  title         = {Wave-Optics Imprints of Warm Dark Matter Subhalos with Prompt Cusps
                   on Strongly Lensed Gravitational Waves},
  year          = {2026},
  eprint        = {2609.28626},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.CO}
}

@article{Ando2026,
  author        = {Ando, Shin'ichiro},
  title         = {Wave-Optics Imprints of Dark Matter Subhalos on Strongly
                   Lensed Gravitational Waves},
  year          = {2026},
  eprint        = {2603.04267},
  archivePrefix = {arXiv},
  primaryClass  = {astro-ph.CO}
}

@article{Dekker2022,
  author  = {Dekker, Ariane and Ando, Shin'ichiro and Correa, Camila A. and Ng, Kenny C. Y.},
  title   = {Warm Dark Matter Constraints Using Milky-Way Satellite Observations
             and Subhalo Evolution Modeling},
  journal = {Phys. Rev. D},
  volume  = {106},
  pages   = {123026},
  year    = {2022},
  doi     = {10.1103/PhysRevD.106.123026},
  eprint  = {2111.13137},
  archivePrefix = {arXiv}
}

@article{Hiroshima2018,
  author  = {Hiroshima, Nagisa and Ando, Shin'ichiro and Ishiyama, Tomoaki},
  title   = {Modeling evolution of dark matter substructure and annihilation boost},
  journal = {Phys. Rev. D},
  volume  = {97},
  pages   = {123002},
  year    = {2018},
  doi     = {10.1103/PhysRevD.97.123002},
  eprint  = {1803.07691},
  archivePrefix = {arXiv}
}

@article{Ando2019,
  author  = {Ando, Shin'ichiro and Ishiyama, Tomoaki and Hiroshima, Nagisa},
  title   = {Halo Substructure Boosts to the Signatures of Dark Matter Annihilation},
  journal = {Galaxies},
  volume  = {7},
  pages   = {68},
  year    = {2019},
  doi     = {10.3390/galaxies7030068},
  eprint  = {1903.11427},
  archivePrefix = {arXiv}
}

@article{Ludlow2016,
  author  = {Ludlow, Aaron D. and Bose, Sownak and Angulo, Raul E. and Wang, Lan and
             Hellwing, Wojciech A. and Navarro, Julio F. and Cole, Shaun and Frenk, Carlos S.},
  title   = {The mass--concentration--redshift relation of cold and warm dark matter haloes},
  journal = {Mon. Not. R. Astron. Soc.},
  volume  = {460},
  pages   = {1214--1232},
  year    = {2016},
  doi     = {10.1093/mnras/stw1046},
  eprint  = {1601.02624},
  archivePrefix = {arXiv}
}

@article{Delos2025,
  author  = {Delos, M. Sten},
  title   = {The cusp-halo relation},
  journal = {Astrophys. J.},
  volume  = {993},
  pages   = {93},
  year    = {2025},
  doi     = {10.3847/1538-4357/ae0625},
  eprint  = {2506.03240},
  archivePrefix = {arXiv}
}

@article{VillarrubiaRojo2025,
  author  = {Villarrubia-Rojo, Hector and Savastano, Stefano and Zumalac{\'a}rregui, Miguel and
             Choi, Lyla and Goyal, Srashti and Dai, Liang and Tambalo, Giovanni},
  title   = {{GLoW}: novel methods for wave-optics phenomena in gravitational lensing},
  journal = {Phys. Rev. D},
  volume  = {111},
  pages   = {103539},
  year    = {2025},
  doi     = {10.1103/PhysRevD.111.103539},
  eprint  = {2409.04606},
  archivePrefix = {arXiv}
}
```

## Licence

MIT, see [LICENSE](LICENSE). Bundled third-party components keep their own licences;
see [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
