"""skysim builds the brightness in the MS's own feed basis, read from POLARIZATION.CORR_TYPE.

The regression these guard: the basis came from ``--pol-basis``, which defaulted to
``linear`` whatever the MS said, so a circular MS silently received a linear coherency
(``XX = I + Q`` written into ``RR``) unless the flag was also given.
"""

import logging

import numpy as np
import pytest
from daskms import xds_from_ms

from simms.apps import skysim
from simms.apps.skysim import _ms_pol_basis, _resolve_pol_basis
from simms.telescope.generate_ms import create_ms

from . import InitTest, skysim_opts

I, Q, U, V = 1.0, 0.5, 0.2, 0.1  # noqa: E741 -- the Stokes names


@pytest.mark.parametrize(
    "codes, basis",
    [
        ([9, 10, 11, 12], "linear"),
        ([9, 12], "linear"),
        ([9], "linear"),
        ([5, 6, 7, 8], "circular"),
        ([5, 8], "circular"),
        ([8], "circular"),
        ([1, 2, 3, 4], None),  # Stokes I, Q, U, V
        ([5, 12], None),  # mixed feeds
        ([], None),
    ],
)
def test_basis_from_corr_type(codes, basis):
    assert _ms_pol_basis(codes) == basis


def test_ms_basis_wins_when_unset():
    assert _resolve_pol_basis([5, 6, 7, 8], None) == "circular"
    assert _resolve_pol_basis([9, 10, 11, 12], None) == "linear"


def test_matching_pol_basis_is_accepted():
    assert _resolve_pol_basis([5, 6, 7, 8], "circular") == "circular"


def test_contradicting_pol_basis_is_an_error():
    with pytest.raises(RuntimeError, match="contradicts the MS"):
        _resolve_pol_basis([5, 6, 7, 8], "linear")
    with pytest.raises(RuntimeError, match="contradicts the MS"):
        _resolve_pol_basis([9, 12], "circular")


def test_pol_basis_fills_in_for_a_silent_corr_type(caplog):
    assert _resolve_pol_basis([1, 2, 3, 4], "circular") == "circular"
    with caplog.at_level(logging.WARNING):
        assert _resolve_pol_basis([1, 2, 3, 4], None) == "linear"
    assert "assuming linear" in caplog.text


class _PolMS(InitTest):
    def __init__(self, correlations):
        self.test_files = []
        self.ms = self.random_named_directory(suffix=".ms")
        create_ms(
            self.ms,
            telescope_name="meerkat",
            pointing_direction=["J2000", "0deg", "-30deg"],
            dtime=8,
            ntimes=2,
            start_freq="1420MHz",
            dfreq="1MHz",
            nchan=2,
            correlations=correlations,
            row_chunks=100000,
            sefd=None,
            column="DATA",
            start_time="2025-03-06T20:00:00",
            smooth=None,
            fit_order=None,
            subarray_range=[0, 3],
        )
        # A polarised source at the phase centre: every visibility is its coherency.
        self.sky = self.random_named_file(suffix=".txt")
        with open(self.sky, "w") as fh:
            fh.write(f"#format: name ra dec stokes_i stokes_q stokes_u stokes_v\nS 0h0m0s -30d0m0s {I} {Q} {U} {V}\n")


def _predict(correlations, **overrides):
    pm = _PolMS(correlations)
    skysim.runit(skysim_opts(pm.ms, ascii_sky=pm.sky, polarisation=True, smearing="none", **overrides))
    data = xds_from_ms(pm.ms)[0].DATA.data.compute()
    return pm, data


def test_circular_ms_gets_a_circular_coherency_by_default():
    _, data = _predict(["RR", "RL", "LR", "LL"])
    want = np.array([I + V, Q + 1j * U, Q - 1j * U, I - V])
    np.testing.assert_allclose(data, np.broadcast_to(want, data.shape), atol=1e-6)


def test_linear_ms_gets_a_linear_coherency_by_default():
    _, data = _predict(["XX", "XY", "YX", "YY"])
    want = np.array([I + Q, U + 1j * V, U - 1j * V, I - Q])
    np.testing.assert_allclose(data, np.broadcast_to(want, data.shape), atol=1e-6)


def test_pol_basis_contradicting_the_ms_is_rejected():
    with pytest.raises(RuntimeError, match="contradicts the MS"):
        _predict(["RR", "RL", "LR", "LL"], pol_basis="linear")
