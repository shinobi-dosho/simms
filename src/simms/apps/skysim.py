from __future__ import annotations

import glob
import logging
import os.path
from dataclasses import replace
from types import SimpleNamespace
from typing import Literal

import dask
import dask.array as da
import numpy as np
from casacore.tables import table
from daskms import xds_from_ms, xds_from_table, xds_to_table
from pydantic import BaseModel, Field
from tqdm.dask import TqdmCallback

from simms import BIN, SCHEMADIR
from simms.apps.schema import inputs_from_signature, optional_step
from simms.exceptions import InvalidInputError
from simms.skymodel.ascii_skies import ASCIISkymodel
from simms.skymodel.beams import load_beam_config, resolve_antenna_beams
from simms.skymodel.corruptions import (
    apply_corruptions,
    build_pointing_model,
    load_corruption_spec,
    needs_feed_basis,
    validate_spec,
)
from simms.skymodel.fits_skies import component_sky_from_fits_dft, predict_fits_channel_block, prepare_fits_sky
from simms.skymodel.mstools import (
    attach_beam,
    attach_smearing,
    auto_row_chunks,
    noise_visibilities,
    predict_channel_block,
    prepare_skymodel,
    to_full_corr,
    vis_noise_from_sefd_and_ms,
)
from simms.skymodel.smearing import PHASE_TOL, Smearing, SubsampleSmearing, subsample_counts, worst_case_swings
from simms.skymodel.wsclean_skies import prepare_wsclean_sky
from simms.telescope.generate_ms import parse_frequency
from simms.utilities import set_dask_workers

log = logging.getLogger(BIN.skysim)


def _beam_row_args(msds, beam_ctx):
    """The ``(ANTENNA1, idx, ANTENNA2, idx)`` blockwise args, or ``None`` slots when off."""
    if beam_ctx:
        return (msds.ANTENNA1.data, ("row",), msds.ANTENNA2.data, ("row",))
    return (None, None, None, None)


def _exposure_data(msds):
    """The per-row integration time as a dask array: ``EXPOSURE`` or ``INTERVAL`` as fallback."""
    if hasattr(msds, "EXPOSURE"):
        return msds.EXPOSURE.data
    log.warning("The MS has no EXPOSURE column; time smearing uses INTERVAL instead.")
    return msds.INTERVAL.data


def _exposure_row_args(msds, smearing):
    """The ``(EXPOSURE, idx)`` blockwise args, or a ``None`` slot when not smearing.

    ``smearing`` is whichever smearing object ended up attached to the prepared
    sky -- the analytic ``Smearing`` or a gridder-backend ``SubsampleSmearing`` --
    or ``None`` when the model is predicted unsmeared. ``EXPOSURE`` is the time
    actually integrated over, which is what smears; MSv2 requires it, but an MS
    written without it falls back to ``INTERVAL`` (the same thing whenever there
    is no dead time between dumps).
    """
    if smearing is None:
        return (None, None)
    return (_exposure_data(msds), ("row",))


def _midpoint_bias(swing: float, n: int) -> float:
    """One-sided over-estimate of the midpoint average: ``1 / (sin(x)/x) - 1`` with ``x = swing/(2n)``."""
    half = swing / (2.0 * max(n, 1))
    return float(1.0 / np.sinc(half / np.pi) - 1.0)


def _attach_subsample(opts, msds, prepared, freqs, chan_width, dec0):
    """Freeze MS-global sub-sample counts and attach them to a gridder-backend model.

    Counts come from whole-selection bounds (max ``|uvw|``, max ``EXPOSURE``, the
    image's largest corner offset), computed once per run and never per dask
    block: per-block counts would make the *model visibilities* depend on
    ``--row-chunks``/``--nworkers``, and predictions here stay chunking-invariant
    (the same rule the corruption phase references follow). Returns the prepared
    model and whichever smearing object was attached (``None`` when the counts
    come out (1, 1) -- then sub-sampling is the unsmeared prediction and nothing
    needs the ``EXPOSURE`` column).
    """
    uvw_max, exposure_max = dask.compute(
        da.sqrt((msds.UVW.data**2).sum(axis=1)).max(),
        _exposure_data(msds).max(),
    )
    # Largest ||(l, m, n - 1)|| the image reaches: its corners, on a rectangular grid.
    ii = np.array([0.0, 0.0, prepared.npix_l - 1.0, prepared.npix_l - 1.0])
    jj = np.array([0.0, prepared.npix_m - 1.0, 0.0, prepared.npix_m - 1.0])
    theta_max = float(np.linalg.norm(prepared.grid.pixel_lmn(ii, jj), axis=-1).max())

    width_max = float(np.abs(chan_width).max())
    swing_t, swing_nu = worst_case_swings(
        float(uvw_max), float(exposure_max), width_max, float(np.abs(freqs).max()), theta_max
    )
    cap = int(opts.smearing_subsamples)
    n_t, n_nu = subsample_counts(swing_t, swing_nu, cap)
    wanted_t = max(int(np.ceil(swing_t / PHASE_TOL)), 1)
    wanted_nu = max(int(np.ceil(swing_nu / PHASE_TOL)), 1)

    backend = f"{prepared.backend!r} FITS backend" + (" with a-term beams" if prepared.aterm is not None else "")
    if (wanted_t, wanted_nu) != (n_t, n_nu):
        # A capped run over-predicts the residual amplitude systematically (the
        # midpoint bias is one-sided), so this is a degraded run, not bookkeeping.
        log.warning(
            "--smearing-subsamples %d caps the sub-sampling on the %s: %d (time) x %d (freq) "
            "sub-samples are needed to hold the worst-case amplitude bias near 1%%, running "
            "%d x %d instead (worst-case bias ~%.0f%% time, ~%.0f%% bandwidth). Raise the cap "
            "for a more accurate (and costlier) model.",
            cap,
            backend,
            wanted_t,
            wanted_nu,
            n_t,
            n_nu,
            100 * _midpoint_bias(swing_t, n_t),
            100 * _midpoint_bias(swing_nu, n_nu),
        )
    if n_t == 1 and n_nu == 1:
        if (wanted_t, wanted_nu) == (1, 1):
            log.info(
                "Time/bandwidth smearing is negligible for this MS and image (worst-case swings "
                "%.3f/%.3f rad); the %s runs a single unsmeared pass.",
                swing_t,
                swing_nu,
                backend,
            )
        # (A cap of 1 also lands here; the capped-run warning above already said so.)
        return prepared, None
    log.info(
        "Sub-sampling the %s: %d (time) x %d (freq) sub-samples per visibility.",
        backend,
        n_t,
        n_nu,
    )
    prepared = replace(prepared, subsample=SubsampleSmearing.from_ms(chan_width, dec0, n_t, n_nu))
    return prepared, prepared.subsample


def _ms_wide_refs(ms):
    """``(nant, t0)``: the ``ANTENNA`` row count and the earliest ``TIME`` in the whole MS.

    Corruptions are sized and phased from these rather than from the field/SPW a run
    selects: skysim runs one field and one SPW at a time, so selection-derived values
    would give the same antenna a different gain (or pointing drift) in each run over
    the same MS.
    """
    nant = xds_from_table(f"{ms}::ANTENNA")[0].sizes["row"]
    t0 = float(xds_from_ms(ms, columns=["TIME"], group_cols=[])[0].TIME.data.min().compute())
    return nant, t0


def _array_lonlat(positions):
    """Geodetic (lon, lat) in radians from the mean of ITRF/ECEF antenna positions."""
    from astropy import units as u
    from astropy.coordinates import EarthLocation

    x, y, z = np.asarray(positions, dtype=np.float64).mean(axis=0)
    loc = EarthLocation.from_geocentric(x * u.m, y * u.m, z * u.m)
    return loc.lon.to_value(u.rad), loc.lat.to_value(u.rad)


def _corr_basis(codes, what="Primary beam"):
    """'linear' or 'circular' from POLARIZATION.CORR_TYPE codes; raise on anything else.

    ``what`` names the caller in the error, since more than one path depends on
    the correlations being in a standard order.
    """
    codes = list(codes)
    if codes in ([9, 12], [9, 10, 11, 12]):  # XX(9) XY(10) YX(11) YY(12)
        return "linear"
    if codes in ([5, 8], [5, 6, 7, 8]):  # RR(5) RL(6) LR(7) LL(8)
        return "circular"
    raise RuntimeError(
        f"{what} needs standard linear (XX..YY) or circular (RR..LL) correlations; got CORR_TYPE codes {codes}."
    )


def _ms_pol_basis(codes):
    """'linear' or 'circular' when every CORR_TYPE code is in one feed basis, else None.

    Unlike :func:`_corr_basis` this does not require the standard 2/4-correlation order:
    the brightness basis only needs to know which feeds the correlations are made of.
    Stokes (I, Q, U, V) or mixed codes say nothing about the feeds, so they give None.
    """
    codes = {int(c) for c in codes}
    if codes and codes <= {9, 10, 11, 12}:  # XX XY YX YY
        return "linear"
    if codes and codes <= {5, 6, 7, 8}:  # RR RL LR LL
        return "circular"
    return None


def _resolve_pol_basis(codes, requested):
    """The brightness basis for an MS with these CORR_TYPE codes.

    POLARIZATION.CORR_TYPE is the authority. ``--pol-basis`` is only consulted when it is
    silent (Stokes or mixed codes), and contradicting it is an error: a circular MS used to
    receive a linear coherency unless the flag was also given, with no warning.
    """
    from_ms = _ms_pol_basis(codes)
    if from_ms is None:
        if requested is None:
            log.warning(
                "POLARIZATION.CORR_TYPE %s does not identify a feed basis; assuming linear (set --pol-basis).",
                list(codes),
            )
            return "linear"
        return requested
    if requested is not None and requested != from_ms:
        raise RuntimeError(
            f"--pol-basis {requested} contradicts the MS: POLARIZATION.CORR_TYPE {list(codes)} is {from_ms}. "
            "Leave --pol-basis unset to use the MS's basis."
        )
    return from_ms


class _BeamContext:
    """Everything needed to attach a primary beam to a prepared sky."""

    def __init__(self, opts, ms, msds, ra0, dec0, ncorr, corr_type):
        ant_ds = xds_from_table(f"{ms}::ANTENNA")[0]
        # A Cattery/DDFacet heterogeneous-beam json types antennas by raw ANTENNA.NAME (its
        # own convention, exact/regex/cmd::default); simms' own beam-config YAML instead
        # groups by the TELESCOPE_NAME-column label. Detect which by the config file's extension.
        is_cattery_json = str(opts.primary_beam).lower().endswith(".json")
        if is_cattery_json:
            typing_col = "NAME"
        else:
            typing_col = opts.telescope_name_column
            if typing_col not in ant_ds:
                # The per-antenna telescope name is required and never inferred (a single,
                # authoritative source). Fail clearly instead of guessing from e.g. dish size.
                raise RuntimeError(
                    f"The ANTENNA table has no '{typing_col}' column (the per-antenna telescope "
                    f"name that selects a primary beam). Create the MS with telsim, or point "
                    f"--telescope-name-column at the column that holds it."
                )
        if "MOUNT" not in ant_ds:
            # Same rule as the telescope name above: whether the beam rotates with
            # parallactic angle is read, never guessed. MSv2 requires the column.
            raise RuntimeError(
                "The ANTENNA table has no MOUNT column, so whether the primary beam rotates "
                "with parallactic angle cannot be determined. Add the column (MSv2 requires "
                "it) with the mount of each antenna, e.g. 'ALT-AZ'."
            )
        type_keys, mount, pos, t0, t1, interval = dask.compute(
            ant_ds[typing_col].data,
            ant_ds.MOUNT.data,
            ant_ds.POSITION.data,
            msds.TIME.data.min(),
            msds.TIME.data.max(),
            msds.INTERVAL.data[0],
        )
        self.basis = _corr_basis(list(np.asarray(corr_type).ravel()))
        self.full_jones = opts.beam_jones == "full"
        if is_cattery_json:
            from simms.skymodel.beams import load_cattery_beam_json, resolve_cattery_antenna_beams

            cattery_cfg = load_cattery_beam_json(opts.primary_beam)
            self.ant_type, self.providers, self.type_is_altaz = resolve_cattery_antenna_beams(
                type_keys, mount, cattery_cfg, pol_basis=self.basis, l_axis=opts.beam_l_axis, m_axis=opts.beam_m_axis
            )
        else:
            beam_config = load_beam_config(opts.primary_beam)
            self.ant_type, self.providers, self.type_is_altaz = resolve_antenna_beams(
                type_keys, mount, beam_config, opts.beam_band
            )
        self.lon, self.lat = _array_lonlat(pos)
        # The beam is centred on the antenna pointing centre (POINTING.DIRECTION), not the phase
        # centre; source l/m are prepared for the phase centre, so keep it too for reprojection.
        from simms.skymodel.beams import read_pointing_centre

        self.phase_ra0, self.phase_dec0 = ra0, dec0
        # POINTING carries no FIELD_ID, so the selected rows' TIME span is what picks this
        # field's pointing out of a multi-field MS (row 0 is the first field observed).
        self.ra0, self.dec0 = read_pointing_centre(ms, ra0, dec0, opts.field_id, time_range=(float(t0), float(t1)))
        self.ncorr = ncorr
        self.t_start = float(t0)
        self.duration = float(t1 - t0) + float(interval)
        if opts.smearing == "subsample":
            # Sub-dump times reach half a dump before the first dump *centre*, where
            # row_time_bins would silently clip to the edge PA knot; widen the grid
            # so it interpolates instead. (The top end already carries a dump of
            # slack: duration spans to t1 + interval.)
            half = 0.5 * float(interval)
            self.t_start -= half
            self.duration += half
        self.pa_step = opts.beam_pa_step
        self.beam_grid_max_gib = opts.beam_grid_max_gib

    @property
    def brightness_linear_basis(self):
        """Brightness is built in the linear feed basis when beams are on.

        Diagonal beams require linear correlations anyway; full Jones needs the
        feed-basis coherency (the basis transform to the MS frame is folded into the
        beam Jones).
        """
        return True

    def attach_image(self, prepared, freqs):
        """Apply an approximate PA-averaged power beam to a FITS-image sky model (any basis)."""
        from simms.skymodel.fits_skies import attach_image_beam

        if len(self.providers) > 1:
            log.warning(
                "Primary beam on the FITS-image path uses a single representative antenna "
                "type, but %d types are present; heterogeneity is ignored.",
                len(self.providers),
            )
        mid_freq = 0.5 * (float(freqs[0]) + float(freqs[-1]))
        return attach_image_beam(
            prepared,
            self.providers[0],
            bool(self.type_is_altaz[0]),
            self.ra0,
            self.dec0,
            self.lon,
            self.lat,
            self.t_start,
            self.duration,
            self.pa_step,
            mid_freq,
            phase_ra0=self.phase_ra0,
            phase_dec0=self.phase_dec0,
        )

    def attach_aterm(self, prepared, freq_tol):
        """Attach exact per-antenna a-terms to a gridder-backend FITS sky (see simms.skymodel.aterms)."""
        from simms.skymodel.aterms import attach_fits_aterm
        from simms.skymodel.beams import corr_basis_transform

        if self.full_jones:
            if self.ncorr != 4:
                raise RuntimeError("--beam-jones full requires 4 correlations (XX,XY,YX,YY or RR,RL,LR,LL).")
            basis_transform = corr_basis_transform(self.basis == "circular")
        else:
            if self.basis != "linear":
                # Callers fall back to the scalar power beam before reaching here.
                raise RuntimeError("Diagonal per-feed a-terms require linear correlations.")
            basis_transform = None
        return attach_fits_aterm(
            prepared,
            ant_type=self.ant_type,
            providers=self.providers,
            type_is_altaz=self.type_is_altaz,
            ra0=self.ra0,
            dec0=self.dec0,
            lon=self.lon,
            lat=self.lat,
            t_start=self.t_start,
            duration=self.duration,
            pa_step=self.pa_step,
            freq_tol=freq_tol,
            full_jones=self.full_jones,
            basis_transform=basis_transform,
            phase_ra0=self.phase_ra0,
            phase_dec0=self.phase_dec0,
            max_gib=self.beam_grid_max_gib,
        )

    def attach(self, prepared, pointing=None):
        """Force full-correlation brightness and attach the beam grid (diagonal or full Jones).

        ``pointing`` is an optional :class:`~simms.skymodel.corruptions.PointingModel`
        whose per-antenna offsets perturb the beam (see :func:`attach_beam`).
        """
        from simms.skymodel.beams import corr_basis_transform

        if self.full_jones:
            if self.ncorr != 4:
                raise RuntimeError("--beam-jones full requires 4 correlations (XX,XY,YX,YY or RR,RL,LR,LL).")
            basis_transform = corr_basis_transform(self.basis == "circular")
        elif self.basis != "linear":
            raise RuntimeError(
                "The diagonal primary beam requires linear correlations; use --beam-jones full "
                "for a circular-correlation MS."
            )
        else:
            basis_transform = None
        prepared = to_full_corr(prepared)
        return attach_beam(
            prepared,
            self.ant_type,
            self.providers,
            self.type_is_altaz,
            self.ra0,
            self.dec0,
            self.lon,
            self.lat,
            self.t_start,
            self.duration,
            self.pa_step,
            self.ncorr,
            full_jones=self.full_jones,
            basis_transform=basis_transform,
            phase_ra0=self.phase_ra0,
            phase_dec0=self.phase_dec0,
            beam_grid_max_gib=self.beam_grid_max_gib,
            pointing=pointing,
        )


class _ScreenContext:
    """Absolute-sky diagonal screens: antenna row IDs, with no mount/PA metadata."""

    brightness_linear_basis = True
    full_jones = False
    basis = "linear"

    def __init__(self, opts, ms, ra0, dec0):
        from simms.skymodel.wsclean_aterms import DiagonalScreens

        if opts.primary_beam:
            raise RuntimeError("--aterm-config cannot be combined with --primary-beam.")
        if opts.beam_jones == "full" or opts.fits_beam_mode == "average":
            raise RuntimeError("--aterm-config requires diagonal Jones and --fits-beam-mode aterm.")
        # DATA_DESCRIPTION is authoritative for the selected polarization row.
        with table(f"{ms}::DATA_DESCRIPTION", ack=False) as dd:
            pol_id = int(dd.getcell("POLARIZATION_ID", int(opts.spw_id)))
        with table(f"{ms}::POLARIZATION", ack=False) as pol:
            codes = pol.getcell("CORR_TYPE", pol_id)
        if _corr_basis(np.asarray(codes).ravel(), "WSClean diagonal screens") != "linear":
            raise RuntimeError("WSClean diagonal screens require standard linear correlations.")
        nant = xds_from_table(f"{ms}::ANTENNA")[0].sizes["row"]
        self.screens = DiagonalScreens.from_parset(opts.aterm_config, nant)
        self.ra0, self.dec0 = ra0, dec0
        self.max_gib = opts.beam_grid_max_gib

    def attach(self, prepared, pointing=None):
        from simms.skymodel.wsclean_aterms import attach_component_screens

        if pointing is not None:
            raise RuntimeError("--aterm-config cannot be combined with pointing-error corruptions.")
        return attach_component_screens(prepared, self.screens, self.ra0, self.dec0, self.max_gib)

    def attach_aterm(self, prepared, freq_tol):
        from simms.skymodel.wsclean_aterms import attach_fits_screens

        return attach_fits_screens(prepared, self.screens, self.ra0, self.dec0, self.max_gib)


def runit(opts):

    # --seed only ever seeded the thermal noise, so it maps onto --seed-noise.
    seed_noise = opts.seed_noise
    if opts.seed is not None:
        log.warning("--seed is deprecated; use --seed-noise (the realisation for a given value is unchanged).")
        if seed_noise is None:
            seed_noise = opts.seed

    aterm_config = getattr(opts, "aterm_config", None)
    ms = opts.ms
    ascii_sky = opts.ascii_sky
    fs = opts.fits_sky
    wsclean_sky = opts.wsclean_sky

    set_dask_workers(opts.nworkers)
    if opts.row_chunks < 1:
        # 0 reached auto_row_chunks as a divisor (ZeroDivisionError); a negative cap became
        # an opaque dask GroupChunkingError much later, after the MS had been opened.
        raise InvalidInputError(f"--row-chunks must be at least 1, got {opts.row_chunks}.")

    if sum(bool(x) for x in (ascii_sky, fs, wsclean_sky)) > 1:
        raise RuntimeError("Choose a single sky model: one of --ascii-sky, --fits-sky, or --wsclean-sky.")

    # --row-chunks is an upper bound, not a fixed size: a fixed size ties the task
    # count to the length of the MS, so a short track can produce fewer chunks than
    # there are workers and leave most of them idle. Probe the row count first (a
    # metadata-only open) and size the chunks against --nworkers.
    ms_open = dict(
        group_cols=["DATA_DESC_ID"],
        taql_where=f"FIELD_ID=={opts.field_id}",
    )

    # --spw-id is a DATA_DESC_ID: MS rows are keyed by it, and its SPECTRAL_WINDOW and
    # POLARIZATION rows are resolved through DATA_DESCRIPTION below. It used to pick the
    # n-th DDID partition present for the field, read frequencies from SPECTRAL_WINDOW
    # row n and correlations from POLARIZATION row 0 -- three different rows whenever
    # DDID != SPW or a field skips a DDID, so the model was predicted at another
    # window's frequencies and written onto these rows.
    def selected(datasets):
        for dataset in datasets:
            if dataset.attrs.get("DATA_DESC_ID") == opts.spw_id:
                return dataset
        raise RuntimeError(f"No rows selected for DATA_DESC_ID {opts.spw_id} and FIELD_ID {opts.field_id}.")

    nrows = selected(xds_from_ms(ms, **ms_open, chunks=dict(row=opts.row_chunks))).UVW.data.shape[0]
    row_chunks = auto_row_chunks(nrows, opts.nworkers, cap=opts.row_chunks)
    if row_chunks != opts.row_chunks:
        log.info(
            f"Using {row_chunks} rows/chunk ({-(-nrows // row_chunks)} chunks over "
            f"{opts.nworkers} workers); --row-chunks {opts.row_chunks} would have given "
            f"{-(-nrows // opts.row_chunks)}."
        )

    msds = selected(xds_from_ms(ms, **ms_open, chunks=dict(row=row_chunks)))

    vis_noise = vis_noise_from_sefd_and_ms(ms, opts.sefd, opts.spw_id, opts.field_id) if opts.sefd else 0

    field_ds = xds_from_table(f"{ms}::FIELD")[0]
    # Cells are read one at a time: rows of a multi-SPW MS may differ in length, which a
    # rectangular dask array of the whole column cannot represent.
    with table(f"{ms}::DATA_DESCRIPTION", ack=False) as dd:
        spectral_window_id = int(dd.getcell("SPECTRAL_WINDOW_ID", int(opts.spw_id)))
        polarization_id = int(dd.getcell("POLARIZATION_ID", int(opts.spw_id)))
    with table(f"{ms}::SPECTRAL_WINDOW", ack=False) as spw:
        freqs = np.asarray(spw.getcell("CHAN_FREQ", spectral_window_id), dtype=np.float64)
        chan_width = np.asarray(spw.getcell("CHAN_WIDTH", spectral_window_id), dtype=np.float64)
    radec0 = field_ds.PHASE_DIR.data[opts.field_id].compute()
    dfreq = chan_width[0]
    ra0, dec0 = radec0[0][0], radec0[0][1]
    ncorr = msds.DATA.data.shape[-1]
    vis_dtype = msds.DATA.data.dtype
    with table(f"{ms}::POLARIZATION", ack=False) as pol:
        corr_type = np.asarray(pol.getcell("CORR_TYPE", polarization_id)).ravel()
    linear_basis = _resolve_pol_basis(corr_type, opts.pol_basis) == "linear"

    # The corruption spec is loaded and validated up front, even when there is nothing
    # to corrupt: a malformed spec must fail here rather than let a noise-only run write
    # a clean column that looks like it was corrupted. Pointing errors act inside the
    # beam kernels, so they also have to be known before the sky is prepared.
    spec = load_corruption_spec(opts.corruptions) if opts.corruptions else None
    if spec is not None and spec.has_gains:
        validate_spec(spec, ncorr=ncorr)
        if needs_feed_basis(spec, ncorr):
            # diagonal/full terms map correlation index to feed index by
            # position, so they need the correlations in a standard order. A
            # scalar gain reaches every correlation alike and does not.
            _corr_basis(list(corr_type), what="Non-scalar RIME corruptions")
    if spec is not None and spec.pointing is not None:
        if aterm_config:
            raise RuntimeError("--aterm-config cannot be combined with pointing-error corruptions.")
        if not ascii_sky:
            raise RuntimeError(
                "Pointing errors are only supported for --ascii-sky in this version "
                "(not --fits-sky, --wsclean-sky or a noise-only run)."
            )
        if not opts.primary_beam:
            raise RuntimeError("Pointing errors act through the primary beam; give --primary-beam.")
    # MS-wide (nant, t0) for the pointing draw and the gain chain, read once per run
    # (t0 scans TIME over the whole MS). Not needed when nothing will be corrupted: a
    # noise-only run has no sky signal for the gains to act on.
    corrupts_sky = spec is not None and (spec.pointing is not None or bool(ascii_sky or fs or wsclean_sky))
    ms_nant, ms_t0 = _ms_wide_refs(ms) if corrupts_sky else (None, None)

    # Time/bandwidth smearing. Real visibilities are averaged over a channel and an
    # integration, so a monochromatic instantaneous model over-predicts every source
    # off the phase centre -- silently over-subtracting under --mode subtract. The
    # per-visibility (DFT/component) kernels carry the analytic sinc factor; under
    # --smearing subsample the gridder backends instead average whole-backend
    # predictions over sub-times and sub-frequencies (built in the FITS branch,
    # where the resolved backend and the image extent are known). 'subsample' on a
    # per-visibility path applies the analytic factor -- it matches brute-force
    # integration to ~1e-4 there, far beyond the sub-sampled average's ~1% bias.
    smearing = Smearing.from_ms(chan_width, dec0) if opts.smearing in ("analytic", "subsample") else None
    if opts.smearing == "subsample":
        if opts.smearing_subsamples < 1:
            raise RuntimeError("--smearing-subsamples must be at least 1.")
        if ascii_sky or wsclean_sky:
            log.info("--smearing subsample on a component sky model applies the analytic factor (see --help).")

    # Primary beam (sky models only, not noise-only runs). When enabled, the model must
    # carry every correlation so the per-feed voltage can be applied (nspec == ncorr).
    has_sky = bool(ascii_sky or wsclean_sky or fs)
    if opts.primary_beam and not has_sky:
        log.warning("--primary-beam is set but no sky model was given; the primary beam is ignored.")
    if aterm_config:
        # Validate even a noise-only invocation before scheduling any MS writes.
        beam_ctx = _ScreenContext(opts, ms, ra0, dec0)
    else:
        beam_ctx = _BeamContext(opts, ms, msds, ra0, dec0, ncorr, corr_type) if opts.primary_beam and has_sky else None

    # Primary-beam handling for the FITS-image path. The default ('aterm') applies exact
    # per-antenna a-terms; diagonal per-feed beams cannot represent circular correlations,
    # so that combination falls back to the basis-independent scalar power beam.
    fits_beam_mode = opts.fits_beam_mode if (beam_ctx and fs) else None
    if fits_beam_mode == "aterm" and not beam_ctx.full_jones and beam_ctx.basis != "linear":
        log.warning(
            "Diagonal per-feed a-terms need linear correlations but this MS is circular; falling "
            "back to the PA-averaged power beam (--fits-beam-mode average). Use --beam-jones full "
            "for exact a-terms on a circular-correlation MS."
        )
        fits_beam_mode = "average"
    if fits_beam_mode == "average" and opts.beam_jones == "full":
        log.warning("--beam-jones full is ignored with --fits-beam-mode average (a scalar power beam is applied).")

    # Channel chunking. A channel-index array carries the chan dimension into
    # da.blockwise; each predict task restricts the model to its own channels.
    nchan = freqs.size
    chan_chunks = opts.chan_chunks if opts.chan_chunks and opts.chan_chunks > 0 else nchan
    chan_ids = da.arange(nchan, chunks=chan_chunks)

    simvis = None

    if ascii_sky:
        if opts.source_schema and opts.ascii_species:
            raise RuntimeError("Cannot use custom map and built-in map simultaneously")
        elif opts.source_schema:
            source_schema = opts.source_schema
        elif opts.ascii_species:
            source_schema = f"{SCHEMADIR}/{opts.ascii_species}_source_mapper.yaml"
        else:
            source_schema = f"{SCHEMADIR}/source_schema.yaml"

        skymodel = ASCIISkymodel(ascii_sky, delimiter=opts.ascii_delimiter, source_schema_file=source_schema)

        # Transient lightcurves are defined relative to the start of the
        # observation, so the time axis has to be resolved globally rather than
        # per row block.
        unique_times = np.unique(msds.TIME.data.compute()) if skymodel.has_transient else None

        # Prepared once and shared by every block, rather than rebuilt per block.
        # Sources are summed in double precision regardless of the column dtype.
        prepared = prepare_skymodel(
            skymodel,
            freqs,
            ra0,
            dec0,
            ncorr=ncorr,
            polarisation=opts.polarisation or bool(beam_ctx),
            # Beams build the coherency in the linear feed basis (the MS-basis transform is
            # folded into the beam Jones); otherwise use the MS's basis.
            linear_basis=beam_ctx.brightness_linear_basis if beam_ctx else linear_basis,
            unique_times=unique_times,
        )
        pointing_model = None
        if spec is not None and spec.pointing is not None:
            # Sized and phased from the whole MS, like the gains, so per-field runs agree.
            pointing_model = build_pointing_model(spec.pointing, ms_nant, ms_t0, random_seed=opts.seed_gains)
        if beam_ctx:
            prepared = beam_ctx.attach(prepared, pointing=pointing_model)
        prepared = attach_smearing(prepared, smearing)

        # A blockwise index of None passes the argument through untouched, so a
        # model without transients (and no beam) must be handed a literal None, not
        # the (unblocked) TIME dask array.
        need_time = skymodel.has_transient or bool(beam_ctx)
        time_args = (msds.TIME.data, ("row",)) if need_time else (None, None)
        ant_args = _beam_row_args(msds, beam_ctx)
        exposure_args = _exposure_row_args(msds, smearing)

        simvis = da.blockwise(
            predict_channel_block,
            ("row", "chan", "corr"),
            prepared,
            None,
            msds.UVW.data,
            ("row", "uvw"),
            chan_ids,
            ("chan",),
            *time_args,
            *ant_args,
            *exposure_args,
            out_dtype=vis_dtype,
            new_axes={"corr": ncorr},
            dtype=vis_dtype,
            concatenate=True,
        )

    elif wsclean_sky:
        # A WSClean component list shares the ASCII prediction path: it is flattened
        # into a PreparedSky and handed to the same kernel.
        prepared = prepare_wsclean_sky(wsclean_sky, freqs, ra0, dec0, ncorr=ncorr)
        if beam_ctx:
            prepared = beam_ctx.attach(prepared)
        prepared = attach_smearing(prepared, smearing)

        time_args = (msds.TIME.data, ("row",)) if beam_ctx else (None, None)
        ant_args = _beam_row_args(msds, beam_ctx)
        exposure_args = _exposure_row_args(msds, smearing)

        simvis = da.blockwise(
            predict_channel_block,
            ("row", "chan", "corr"),
            prepared,
            None,
            msds.UVW.data,
            ("row", "uvw"),
            chan_ids,
            ("chan",),
            *time_args,
            *ant_args,
            *exposure_args,
            out_dtype=vis_dtype,
            new_axes={"corr": ncorr},
            dtype=vis_dtype,
            concatenate=True,
        )

    # TODO(Sphe,Senkhosi) This is too tailored to a specific use case and input file schema.
    # We need more generic API for handling multiple FITS images as input.
    # Something like we do in skymods.skymodel_from_fits(stack_axis)
    elif fs:
        if os.path.exists(fs):
            if os.path.isdir(fs):
                fits_dir = fs
                fs = []
                try:
                    fs.append(glob.glob(f"{fits_dir}/*I.fits")[0])
                    fs.append(glob.glob(f"{fits_dir}/*Q.fits")[0])
                    fs.append(glob.glob(f"{fits_dir}/*U.fits")[0])
                    fs.append(glob.glob(f"{fits_dir}/*V.fits")[0])
                except IndexError as exc:
                    raise RuntimeError("Could not find all required FITS files in the specified directory") from exc

                if len(fs) > 4:
                    raise RuntimeError("Too many FITS files found in the specified directory")

            elif not fs.endswith(".fits"):
                raise OSError("Invalid FITS file specified")
        else:
            raise FileNotFoundError("FITS file/directory does not exist")

        # Prepared once and shared by every row block. Under a-term beams the DFT
        # backend consumes a feed-linear-basis brightness (like the ASCII path).
        prepare_kw = dict(
            nrow=msds.UVW.data.shape[0],
            polarisation=opts.polarisation,
            tol=opts.pixel_tol,
            backend=opts.predict_backend,
            spectrum=opts.fits_spectrum,
            spi_maps=opts.fits_spi,
            # Accepts units ("1.4GHz") like every other frequency option; a bare number is Hz.
            ref_freq=None if opts.fits_ref_freq is None else parse_frequency(opts.fits_ref_freq, "fits-ref-freq"),
            spectrum_order=opts.fits_spectrum_order,
            interpolation=opts.fits_sky_interp,
        )
        prepared = prepare_fits_sky(
            fs,
            ra0,
            dec0,
            freqs,
            dfreq,
            ncorr,
            linear_basis=True if fits_beam_mode == "aterm" else linear_basis,
            **prepare_kw,
        )

        # A-terms hold per-antenna-type voltage maps over the whole image, so a large
        # enough image cannot be served within --beam-grid-max-gib. Degrade to the
        # legacy PA-averaged power beam (3.0.1 behaviour) rather than failing a run
        # that the previous release completed. Checked here, not before preparing,
        # because a non-SIN image is reprojected during preparation and only then has
        # its final size.
        if fits_beam_mode == "aterm" and prepared.backend != "dft":
            from simms.skymodel.aterms import aterm_cache_min_gib

            needed = aterm_cache_min_gib(prepared.npix_l, prepared.npix_m, beam_ctx.full_jones)
            if needed > opts.beam_grid_max_gib and not aterm_config:
                log.warning(
                    "A-term beams need a %.2f GiB voltage-map cache for this %dx%d image, above the "
                    "%.2f GiB --beam-grid-max-gib ceiling; falling back to the PA-averaged power beam "
                    "(--fits-beam-mode average). Raise --beam-grid-max-gib to keep exact per-antenna beams.",
                    needed,
                    prepared.npix_l,
                    prepared.npix_m,
                    opts.beam_grid_max_gib,
                )
                fits_beam_mode = "average"
                if not linear_basis:
                    # The model was built in the linear feed basis only for the a-term
                    # path; the scalar power beam is basis-independent, so use the MS's
                    # basis again rather than silently returning linear correlations.
                    prepared = prepare_fits_sky(
                        fs, ra0, dec0, freqs, dfreq, ncorr, linear_basis=linear_basis, **prepare_kw
                    )

        use_component_path = False
        if fits_beam_mode == "average":
            # Approximate: one PA-averaged power beam on the apparent sky (see attach_image).
            prepared = beam_ctx.attach_image(prepared, freqs)
        elif fits_beam_mode == "aterm":
            if prepared.backend == "dft":
                # Few bright pixels: bridge to the component kernels, which apply
                # per-antenna beams exactly (same machinery as the ASCII path).
                log.info("FITS DFT backend with a primary beam: using the exact per-component beam kernels.")
                prepared = beam_ctx.attach(component_sky_from_fits_dft(prepared))
                use_component_path = True
            else:
                prepared = beam_ctx.attach_aterm(prepared, opts.aterm_freq_tol)

        # Smearing on the FITS paths, decided against the *resolved* backend (after
        # prepare_fits_sky's own downgrades and the beam fallbacks above). The
        # per-visibility DFT/component paths carry the analytic factor; the gridder
        # backends cannot, so under --smearing subsample they average whole-backend
        # predictions instead, and under --smearing analytic they warn and predict
        # unsmeared rather than quietly being handed a smeared-looking model.
        # `row_smear` is whichever object ended up attached, gating the EXPOSURE
        # blockwise argument below.
        row_smear = None
        if smearing is not None:
            if use_component_path or (prepared.backend == "dft" and prepared.aterm is None):
                prepared = attach_smearing(prepared, smearing)
                row_smear = smearing
                if opts.smearing == "subsample":
                    log.info("--smearing subsample on the DFT/component FITS path applies the analytic factor.")
            elif opts.smearing == "subsample":
                prepared, row_smear = _attach_subsample(opts, msds, prepared, freqs, chan_width, dec0)
            else:
                log.warning(
                    "Time/bandwidth smearing is not applied on the %r FITS backend%s: the "
                    "model is predicted monochromatic and instantaneous, so sources far from "
                    "the phase centre are over-predicted on long baselines. Use "
                    "--smearing subsample to integrate over the channel and the dump, or "
                    "--smearing none to silence this.",
                    prepared.backend,
                    " with a-term beams" if prepared.aterm is not None else "",
                )

        epsilon = 1e-7 if opts.fft_precision == "double" else 1e-6

        if use_component_path:
            simvis = da.blockwise(
                predict_channel_block,
                ("row", "chan", "corr"),
                prepared,
                None,
                msds.UVW.data,
                ("row", "uvw"),
                chan_ids,
                ("chan",),
                msds.TIME.data,
                ("row",),
                *_beam_row_args(msds, beam_ctx),
                *_exposure_row_args(msds, row_smear),
                out_dtype=vis_dtype,
                new_axes={"corr": ncorr},
                dtype=vis_dtype,
                concatenate=True,
            )
        else:
            aterm_on = prepared.aterm is not None
            time_args = (msds.TIME.data, ("row",)) if aterm_on else (None, None)
            simvis = da.blockwise(
                predict_fits_channel_block,
                ("row", "chan", "corr"),
                prepared,
                None,
                msds.UVW.data,
                ("row", "uvw"),
                chan_ids,
                ("chan",),
                *time_args,
                *_beam_row_args(msds, beam_ctx if aterm_on else None),
                *_exposure_row_args(msds, row_smear),
                out_dtype=vis_dtype,
                epsilon=epsilon,
                do_wgridding=opts.do_wstacking,
                new_axes={"corr": ncorr},
                dtype=vis_dtype,
                concatenate=True,
            )

    # Corruptions go on the model, before the noise. Receiver noise enters the
    # signal chain after the antenna gains, so a noisy RIME is
    # V' = J_p V J_q^H + n -- corrupting the sum would gain-modulate the noise.
    # (The spec itself was loaded and validated before the sky was prepared.)
    if spec is not None and spec.has_gains:
        if simvis is None:
            if vis_noise:
                log.warning(
                    "--corruptions has no effect on a noise-only run: gains apply to the sky signal, "
                    "and thermal noise is added after the gain chain."
                )
        else:
            # Phase origins and array size come from the MS, not from this
            # field/SPW selection: skysim runs one field and one SPW at a time,
            # so selection-derived references would give the same antenna a
            # different gain in each run over the same MS. (ms_nant/ms_t0 were read
            # once, above, and are shared with the pointing draw.)
            # Every SPECTRAL_WINDOW dataset, not just the first: daskms splits
            # the subtable into one dataset per distinct channel count, so an MS
            # whose SPWs differ in width would otherwise reference only some of
            # its bandwidth.
            if aterm_config:
                # Preserve the whole-MS gain phase origin even when unused SPWs
                # have different channel counts from the selected window.
                with table(f"{ms}::SPECTRAL_WINDOW", ack=False) as spw:
                    ms_freq0 = float(min(np.min(spw.getcell("CHAN_FREQ", row)) for row in range(spw.nrows())))
            else:
                spw_dss = xds_from_table(f"{ms}::SPECTRAL_WINDOW")
                ms_freq0 = float(min(dask.compute(*[sds.CHAN_FREQ.data.min() for sds in spw_dss])))

            simvis = apply_corruptions(
                simvis,
                msds.TIME.data,
                msds.ANTENNA1.data,
                msds.ANTENNA2.data,
                freqs,
                spec,
                random_seed=opts.seed_gains,
                nant=ms_nant,
                time_ref=ms_t0,
                freq_ref=ms_freq0,
            )

    # Thermal noise, added once for every path. With --seed-noise the draw is
    # reproducible across runs at a given chunking; changing the chunking changes
    # the realisation, as dask keys each block's stream to its position in the grid.
    if vis_noise:
        noise = noise_visibilities(
            msds.DATA.data.shape,
            (msds.UVW.data.chunks[0], chan_chunks, ncorr),
            vis_noise,
            vis_dtype,
            seed=seed_noise,
        )
        simvis = noise if simvis is None else simvis + noise

    if simvis is None:
        raise RuntimeError("Nothing to simulate: provide a sky model (--ascii-sky/--fits-sky/--wsclean-sky) or --sefd.")

    # 'add'/'subtract' combine the simulation with an existing column. --input-column
    # names it, but "add to DATA" is what the mode means without one, so it defaults to
    # the output column -- otherwise the mode was silently a no-op that overwrote it.
    input_column = opts.input_column
    if opts.mode in ("add", "subtract") and not input_column:
        input_column = opts.column
        log.info("--mode %s with no --input-column: combining with '%s'.", opts.mode, input_column)
    elif opts.mode == "sim" and input_column:
        log.warning("--input-column '%s' is ignored in 'sim' mode, which overwrites '%s'.", input_column, opts.column)
        input_column = None

    if input_column:
        if not hasattr(msds, input_column):
            raise RuntimeError(
                f"Specified input-column '{input_column}' does not exist in the MS. "
                f"--mode {opts.mode} needs an existing column to combine with; run with "
                f"--mode sim first, or point --input-column at a column that is there."
            )
        incol = getattr(msds, input_column).data
        outvis = incol + simvis if opts.mode == "add" else incol - simvis
    else:
        outvis = simvis

    ms_dsl = [
        msds.assign(
            **{
                opts.column: (("row", "chan", "corr"), outvis),
            },
        )
    ]

    writes = xds_to_table(ms_dsl, ms, columns=[opts.column])

    with TqdmCallback(desc="Computing and writing visibilities"):
        da.compute(writes)


class SimmsOutputs(BaseModel):
    """Passthrough MS path, so telsim/skysim can be wired into a shinobi Recipe or dosho."""

    ms: str | None = None


def skysim_impl(
    ms: str = Field(..., description="Measurement set."),
    ascii_sky: str | None = Field(
        None,
        description="Catalogue of sources. See the documentation for accepted units.",
        json_schema_extra={"param_meta": {"abbreviation": "as"}},
    ),
    fits_sky: str | None = Field(
        None,
        description="FITS file (or directory of Stokes cubes) containing the sky model.",
        json_schema_extra={"param_meta": {"abbreviation": "fs"}},
    ),
    wsclean_sky: str | None = Field(
        None,
        description="WSClean component list (point and Gaussian components, Stokes I).",
        json_schema_extra={"param_meta": {"abbreviation": "ws"}},
    ),
    fits_sky_interp: Literal["nearest", "linear", "cubic"] = Field(
        "linear",
        description="Interpolation method when the MS and FITS frequency grids do not match and the cube is kept.",
        json_schema_extra={"param_meta": {"abbreviation": "fsi"}},
    ),
    polarisation: bool = Field(
        True,
        description="Simulate all available Stokes parameters. If false, only Stokes I.",
        json_schema_extra={"param_meta": {"abbreviation": "pol"}},
    ),
    pol_basis: Literal["linear", "circular"] | None = Field(
        None,
        description="Feed basis of the MS correlations. Read from POLARIZATION.CORR_TYPE; give it only for an MS "
        "whose CORR_TYPE does not say (e.g. Stokes correlations). A value contradicting CORR_TYPE is an error.",
    ),
    pixel_tol: float = Field(
        1e-7,
        description="Minimum brightness for a pixel to be considered in direct Fourier transform.",
        json_schema_extra={"param_meta": {"abbreviation": "pt"}},
    ),
    fits_spectrum: Literal["auto", "flat", "poly", "cube"] = Field(
        "auto",
        description="How the FITS sky model varies with frequency.",
        json_schema_extra={"param_meta": {"abbreviation": "fsp"}},
    ),
    fits_spi: list[str] | None = Field(
        None,
        description="Spectral-index (and higher-order) coefficient maps, ordered c1, c2, ... Requires --fits-ref-freq.",
    ),
    fits_ref_freq: float | str | None = Field(
        None,
        description="Reference frequency of an analytic FITS spectrum, e.g. 1.4GHz (a bare number is Hz). "
        "Defaults to the MS band centre.",
        json_schema_extra={"param_meta": {"abbreviation": "frf"}},
    ),
    fits_spectrum_order: int = Field(
        2, description="Order of the fitted log-polynomial spectrum. 1 is a plain spectral index."
    ),
    predict_backend: Literal["auto", "dft", "fft", "perchan"] = Field(
        "auto", description="Backend for FITS sky model prediction."
    ),
    fft_precision: Literal["single", "double"] = Field("double", description="Precision of the FFT calculation."),
    do_wstacking: bool = Field(True, description="Whether to use w-stacking for FFT-based visibility prediction."),
    ascii_delimiter: str | None = Field(
        None, description="Delimiter used in the ascii-sky.", json_schema_extra={"param_meta": {"abbreviation": "ad"}}
    ),
    column: str = Field(
        "DATA", description="Data column for simulation.", json_schema_extra={"param_meta": {"abbreviation": "col"}}
    ),
    nworkers: int = Field(4, description="Number of workers (one per CPU)."),
    row_chunks: int = Field(
        10000,
        description="Maximum number of rows per chunk. Controls the row-wise task/memory "
        "granularity; the effective size is reduced when needed so every worker gets "
        "several chunks.",
        json_schema_extra={"param_meta": {"abbreviation": "rcs"}},
    ),
    chan_chunks: int | None = Field(
        None,
        description="Number of channels per chunk. Defaults to all channels in one chunk.",
        json_schema_extra={"param_meta": {"abbreviation": "ccs"}},
    ),
    primary_beam: str | None = Field(
        None,
        description="Beam model config: a simms beam-config YAML mapping each ANTENNA telescope "
        "name to a beam model, or a Cattery/DDFacet heterogeneous-beam json (--Beam-FITSFile json "
        "form, keyed by ANTENNA.NAME) if the path ends in .json. For Cattery/DDFacet beams a "
        "circular-correlation MS may be used when --beam-jones full is selected.",
        json_schema_extra={"param_meta": {"abbreviation": "pb"}},
    ),
    aterm_config: str | None = Field(
        None,
        description="WSClean IDG parset containing one diagonal FITS a-term; nearest time/frequency, "
        "bilinear absolute-sky sampling with zero outside coverage. Mutually exclusive with --primary-beam.",
    ),
    beam_band: Literal["UHF", "L"] = Field(
        "L", description="Default band for JimBeam entries that omit an explicit model/CSV."
    ),
    beam_pa_step: float = Field(
        1.0, gt=0, description="Spacing (degrees) of the parallactic-angle grid the beam is sampled on."
    ),
    beam_grid_max_gib: float = Field(
        4.0,
        description="Hard ceiling (GiB) on the sampled beam grid held in memory for the whole run; "
        "pointing errors add 2 (first) or 3 (laplacian) derivative grids of the same size.",
    ),
    beam_jones: Literal["diagonal", "full"] = Field(
        "diagonal", description="Primary-beam application: per-feed voltage or full 2x2 E-Jones."
    ),
    fits_beam_mode: Literal["aterm", "average"] = Field(
        "aterm",
        description="Primary-beam handling for the FITS-image path: 'aterm' applies exact per-antenna "
        "a-terms in the image domain (time- and frequency-interpolated, heterogeneity-aware); 'average' "
        "multiplies the sky by a single PA-averaged power beam (legacy approximation).",
        json_schema_extra={"param_meta": {"abbreviation": "fbm"}},
    ),
    aterm_freq_tol: float = Field(
        1e-3,
        description="Largest allowed error (in voltage-beam units, beam peak ~1) of the a-term's "
        "linear-in-frequency interpolation between knot channels. Smaller means more frequency knots; "
        "0 or negative samples the beam at every channel.",
        json_schema_extra={"param_meta": {"abbreviation": "aft"}},
    ),
    telescope_name_column: str = Field(
        "TELESCOPE_NAME",
        description="ANTENNA-table column holding the per-antenna telescope/type label that maps to a beam model.",
        json_schema_extra={"param_meta": {"abbreviation": "tnc"}},
    ),
    beam_l_axis: Literal["-X", "X"] = Field(
        "-X",
        description="Sign convention for a Cattery/DDFacet .json primary-beam config's L axis; "
        "ignored for YAML beam configs, which specify their own axis convention. "
        "Matches DDFacet's --Beam-FITSLAxis.",
        json_schema_extra={"param_meta": {"abbreviation": "bla"}},
    ),
    beam_m_axis: Literal["Y", "-Y"] = Field(
        "Y",
        description="Sign convention for a Cattery/DDFacet .json primary-beam config's M axis; "
        "ignored for YAML beam configs, which specify their own axis convention. "
        "Matches DDFacet's --Beam-FITSMAxis.",
        json_schema_extra={"param_meta": {"abbreviation": "bma"}},
    ),
    smearing: Literal["analytic", "subsample", "none"] = Field(
        "analytic",
        description="Time and bandwidth smearing of the predicted model. 'analytic' (default) "
        "applies the sinc decorrelation implied by the MS's own CHAN_WIDTH and EXPOSURE, so the "
        "model matches averaged data instead of over-predicting sources far from the phase centre "
        "on long baselines -- but only the per-visibility (ASCII, WSClean and FITS "
        "--predict-backend dft) paths can carry it, and the FITS gridder backends warn and predict "
        "unsmeared. 'subsample' additionally smears the gridder backends by averaging whole "
        "predictions over sub-times and sub-frequencies (a ~1% method; cost multiplies with the "
        "sub-sample counts, chosen automatically and capped by --smearing-subsamples), while the "
        "per-visibility paths keep the analytic factor. 'none' predicts a monochromatic, "
        "instantaneous model everywhere.",
    ),
    smearing_subsamples: int = Field(
        8,
        ge=1,
        description="Cap on the automatically chosen per-axis (time and frequency) sub-sample "
        "counts under --smearing subsample; capped runs warn with the residual amplitude bias. "
        "No effect for other --smearing modes.",
        json_schema_extra={"param_meta": {"abbreviation": "sss"}},
    ),
    field_id: int = Field(0, ge=0, description="Field ID.", json_schema_extra={"param_meta": {"abbreviation": "fi"}}),
    spw_id: int = Field(
        0,
        ge=0,
        description="Data description to predict (a DATA_DESC_ID), which selects the spectral window and "
        "polarization through the DATA_DESCRIPTION table. On the usual MS, where DATA_DESC_ID n maps to "
        "SPECTRAL_WINDOW n, this is the SPW ID.",
    ),
    sefd: float | None = Field(None, gt=0, description="Add noise using this SEFD value."),
    seed_noise: int | None = Field(
        None,
        description="Random seed for the thermal noise. Omit for a non-reproducible run. The "
        "realisation also depends on the row chunking, which --nworkers feeds into, so "
        "reproducing a previous run needs the same --seed-noise, --row-chunks and --nworkers. "
        "This is the renamed --seed; the same value gives the same noise.",
    ),
    seed_gains: int | None = Field(
        None,
        description="Random seed for the corruption terms' random phases/matrices and the "
        "pointing-error draws. Omit for a deterministic per-label draw; the thermal noise stream "
        "is unaffected either way.",
    ),
    seed: int | None = Field(
        None,
        description="Deprecated alias for --seed-noise; --seed-noise wins if both are given.",
    ),
    corruptions: str | None = Field(
        None,
        description="YAML file describing RIME corruptions: antenna 'gains' applied to the predicted "
        "visibilities and/or antenna 'pointing' errors, which are applied through the primary beam "
        "(--ascii-sky with --primary-beam only).",
    ),
    ascii_species: Literal["bdsf_gaul", "bdsf_srl", "aegean", "wsclean"] | None = Field(
        None, description="Non-simms sky model type.", json_schema_extra={"param_meta": {"abbreviation": "asp"}}
    ),
    input_column: str | None = Field(
        None,
        description="Column that 'add'/'subtract' combine the simulation with. Defaults to --column.",
        json_schema_extra={"param_meta": {"abbreviation": "ic"}},
    ),
    mode: Literal["sim", "add", "subtract"] = Field(
        "sim",
        description="How the simulation reaches --column: 'sim' overwrites it, 'add' adds the simulation to "
        "--input-column, 'subtract' subtracts it from --input-column. --input-column defaults to --column.",
    ),
    source_schema: str | None = Field(
        None,
        description="Custom source schema (YAML) mapping columns in a custom sky model to the columns simms expects.",
    ),
    log_level: str = Field("INFO", description="Logging verbosity."),
) -> SimmsOutputs:
    opts = SimpleNamespace(**locals())
    runit(opts)
    return SimmsOutputs(ms=ms)


inputs_model = inputs_from_signature(skysim_impl)
INFO = "Predict model visibilities from a sky model into an MS."


def __getattr__(name):
    if name == "skysim":
        step = optional_step(skysim_impl, name=BIN.skysim, info=INFO)
        globals()[name] = step
        return step
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
