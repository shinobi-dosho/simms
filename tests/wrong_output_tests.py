"""Regressions for inputs that used to produce wrong output while exiting 0.

Each case here ran to completion and wrote something plausible-looking: NaN noise, rows
that were flagged in name only, a Jy/beam image read as Jy/pixel, or a prediction at
another spectral window's frequencies.
"""

from types import SimpleNamespace

import numpy as np
import pytest
from casacore.tables import table

from simms.apps import skysim
from simms.skymodel.fits_skies import _jy_per_pixel
from simms.skymodel.mstools import vis_noise_from_sefd_and_ms
from simms.telescope.generate_ms import create_ms
from simms.utilities import get_noise

from . import InitTest, skysim_opts


class _MS(InitTest):
    def __init__(self, **over):
        self.test_files = []
        self.ms = self.random_named_directory(suffix=".ms")
        kwargs = dict(
            telescope_name="meerkat",
            pointing_direction=["J2000", "0deg", "-30deg"],
            dtime=8,
            ntimes=4,
            start_freq="1420MHz",
            dfreq="1MHz",
            nchan=3,
            correlations=["XX", "YY"],
            row_chunks=100000,
            sefd=None,
            column="DATA",
            start_time="2025-03-06T20:00:00",
            smooth=None,
            fit_order=None,
            subarray_range=[0, 3],
        )
        kwargs.update(over)
        create_ms(self.ms, **kwargs)


def _col(ms, name):
    with table(ms, ack=False) as t:
        return t.getcol(name)


# ----------------------------------------------------------------- negative channel width


def test_noise_depends_on_the_magnitude_of_a_negative_channel_width():
    assert get_noise(420.0, 8, -1e6) == get_noise(420.0, 8, 1e6)
    np.testing.assert_allclose(get_noise([420.0, 500.0], 8, -1e6), get_noise([420.0, 500.0], 8, 1e6))


def test_skysim_noise_on_a_downward_spectral_window_is_finite():
    down, up = _MS(dfreq="-1MHz", start_freq="1422MHz"), _MS()
    assert vis_noise_from_sefd_and_ms(down.ms, 420.0) == pytest.approx(vis_noise_from_sefd_and_ms(up.ms, 420.0))


def test_telsim_noise_on_a_downward_spectral_window_is_finite():
    noisy = _MS(dfreq="-1MHz", start_freq="1422MHz", sefd=420.0)
    data = _col(noisy.ms, "DATA")
    assert np.isfinite(data).all() and np.abs(data).max() > 0


# ----------------------------------------------------------------- elevation limits


def test_elevation_limits_flag_the_data_not_just_the_row():
    """Imagers read FLAG; flagging only FLAG_ROW left the rows in use."""
    # HA -3h .. 0h at dec -30 from MeerKAT: elevation climbs from ~45 deg to ~89 deg.
    mt = _MS(dtime=1800, ntimes=7, start_ha=-3.0, low_source_limit=60.0)  # keep: InitTest deletes on __del__
    ms = mt.ms
    flag_row, flag = _col(ms, "FLAG_ROW"), _col(ms, "FLAG")
    assert flag_row.any() and not flag_row.all()  # the limit cuts through the track
    assert flag[flag_row].all()
    assert not flag[~flag_row].any()


# ----------------------------------------------------------------- sensitivity file


def _sensitivity_file(helper):
    path = helper.random_named_file(suffix=".yaml")
    with open(path, "w") as fh:
        fh.write("freq: [1.40e9, 1.43e9]\nsefd: [400.0, 460.0]\n")
    return path


def test_sensitivity_file_without_smooth_interpolates_linearly():
    """Without --smooth this raised UnboundLocalError ('fit_func')."""
    helper = _MS()
    mt = _MS(sfile=_sensitivity_file(helper), column="DATA")
    ms = mt.ms
    data = _col(ms, "DATA")
    assert np.isfinite(data).all() and np.abs(data).max() > 0


def test_polynomial_smoothing_needs_a_fit_order():
    helper = _MS()
    with pytest.raises(ValueError, match="needs --fit-order"):
        _MS(sfile=_sensitivity_file(helper), smooth="polyn", column="DATA")


# ----------------------------------------------------------------- FITS BUNIT


@pytest.mark.parametrize("bunit", ["JY/BEAM", "Jy/beam", "jy/beam", "Jy / beam"])
def test_bunit_jy_per_beam_is_recognised_whatever_its_case(bunit):
    bmaj = np.array([1e-3])  # degrees
    fds = SimpleNamespace(data_units=bunit, beam_table={"BMAJ": bmaj, "BMIN": bmaj})
    pixel_area = np.deg2rad(1e-4) ** 2
    cube = np.ones((1, 2, 2, 1))
    beam_area = np.pi * np.deg2rad(1e-3) ** 2 / (4 * np.log(2))
    np.testing.assert_allclose(_jy_per_pixel(cube, fds, pixel_area), cube / (beam_area / pixel_area))


# ----------------------------------------------------------------- --spw-id is a DATA_DESC_ID


def test_spw_id_resolves_its_spectral_window_through_data_description():
    """DATA_DESC_ID 0 pointing at SPECTRAL_WINDOW 1 must predict at window 1's frequencies.

    The non-a-term path read frequencies from SPECTRAL_WINDOW row --spw-id directly, so a
    model was predicted at another window's frequencies and written onto these rows.
    """
    mt = _MS()
    with table(f"{mt.ms}::SPECTRAL_WINDOW", readonly=False, ack=False) as spw:
        spw.copyrows(spw, startrowin=0, nrow=1)
        spw.putcell("CHAN_FREQ", 1, spw.getcell("CHAN_FREQ", 0) * 2)
        spw.putcell("REF_FREQUENCY", 1, spw.getcell("REF_FREQUENCY", 0) * 2)
        freqs = spw.getcell("CHAN_FREQ", 1)
    with table(f"{mt.ms}::DATA_DESCRIPTION", readonly=False, ack=False) as dd:
        dd.putcell("SPECTRAL_WINDOW_ID", 0, 1)

    # A source at the phase centre with S = (nu / 1.42 GHz)^-1: every visibility is S(nu).
    sky = mt.random_named_file(suffix=".txt")
    with open(sky, "w") as fh:
        fh.write("#format: name ra dec stokes_i cont_reffreq cont_coeff_1\nS 0deg -30deg 1.0 1.42e9 -1.0\n")
    skysim.runit(skysim_opts(mt.ms, ascii_sky=sky, smearing="none"))
    data = _col(mt.ms, "DATA")
    np.testing.assert_allclose(np.abs(data[0, :, 0]), (freqs / 1.42e9) ** -1.0, rtol=1e-6)
