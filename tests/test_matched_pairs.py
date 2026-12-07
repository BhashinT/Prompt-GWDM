"""The matched-pair invariant behind the R = s_cusp / s_no-cusp statistic.

The cusp comparison is only meaningful if restoring the RNG state makes the
cusped and cusp-free passes draw *identical* subhalo catalogs, so that the sole
difference between them is the cusp amplitude. If that ever silently breaks,
R stops measuring the cusp and starts measuring catalog scatter -- which would
not show up as an error anywhere else.

Needs GLoW (MacroLens) and builds real SASHIMI-W catalogs, so it is slower than
the other tests but still well under a minute.
"""

import numpy as np
import pytest

pytest.importorskip("glow", reason="GLoW not installed")

from prompt_gwdm.config import make_macro, make_micro, positive_image_index

M_CHI = 40.0
SEED = 0

# Fields that must be bit-identical between the two passes.
CATALOG_FIELDS = ("rs_sub", "rhos_sub", "rt_sub", "x1_offset_sub", "x2_offset_sub")


@pytest.fixture(scope="module")
def pair():
    """Build the cusped and cusp-free subhalo catalogs exactly as the script does."""
    macro = make_macro(SEED)
    image_index = positive_image_index(macro)
    rng_state = macro.rng.bit_generator.state

    out = []
    for zero_cusp in (False, True):
        macro.rng.bit_generator.state = rng_state
        micro = make_micro(macro, image_index=image_index, m_chi_keV=M_CHI)
        if zero_cusp and "cusp_A" in micro.subs:
            micro.subs["cusp_A"] = np.zeros_like(micro.subs["cusp_A"])
        out.append(micro)
    return out


def test_rng_reset_yields_identical_catalogs(pair):
    cusp, nocusp = pair
    for field in CATALOG_FIELDS:
        a, b = cusp.subs.get(field), nocusp.subs.get(field)
        if a is None:
            pytest.skip(f"field {field} absent from this catalog")
        assert np.array_equal(np.asarray(a), np.asarray(b)), (
            f"{field} differs between the cusped and cusp-free pass: the matched-pair "
            "statistic is invalid"
        )


def test_subhalo_count_matches(pair):
    cusp, nocusp = pair
    assert len(cusp.subs["rs_sub"]) == len(nocusp.subs["rs_sub"])


def test_only_the_cusp_amplitude_differs(pair):
    """The cusped pass must actually have cusps; the other must have none."""
    cusp, nocusp = pair
    if "cusp_A" not in cusp.subs:
        pytest.skip("no cusp_A in catalog")
    A_cusp = np.asarray(cusp.subs["cusp_A"])
    A_none = np.asarray(nocusp.subs["cusp_A"])

    assert np.all(A_none == 0.0)
    assert np.all(np.isfinite(A_cusp)) and np.all(A_cusp >= 0.0)
    if len(A_cusp):
        assert np.any(A_cusp > 0.0), (
            "no subhalo received a prompt cusp, so the comparison is degenerate"
        )
