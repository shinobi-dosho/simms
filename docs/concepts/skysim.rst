.. _skysim:

skysim -- predicting visibilities
===================================

``skysim`` predicts model visibilities from a sky model (ASCII catalogue,
FITS image(s), or a WSClean component list) into an existing MS, writing them
to a chosen data column. It can also add or subtract an existing column
in-place instead of simulating from a sky model.

Basic usage
-----------

.. code-block:: console

    $ simms skysim --ascii-sky skymodel.txt --column DATA visdata.ms

- ``--ascii-sky skymodel.txt`` -- a catalogue of parametrised sources.
- ``--column DATA`` -- the column where simulated visibilities are written.
- ``visdata.ms`` -- the target MS, which must already exist (from an
  observation, or created with :doc:`telsim`).

ASCII sky model schema
-----------------------

- **Point sources** need only RA, Dec, and intensity (``stokes_i``).
- **Extended sources** are 2D Gaussians, parametrised by FWHM major/minor axes
  (``emaj``/``emin``) and position angle (``pa``); double-horn profiles are
  not supported.
- **Spectral line sources** need the line centre and width (``line_width``,
  an observed-frame FWHM). The centre is either the observed peak frequency
  (``line_peak``), or a rest frequency (``line_restfreq``) optionally shifted
  by a redshift (``line_redshift``, default 0). ``line_peak`` wins when both
  are given.
- **Continuum sources** need a reference frequency (``cont_reffreq``) and at
  least one power-law coefficient (``cont_coeff_1`` = spectral index,
  ``cont_coeff_2`` = curvature, ...).
- **Transient sources** are modulated by a logistic transit lightcurve:
  ``transient_start`` (from the start of the observation), ``transient_period``
  (the whole event, ingress and egress included), ``transient_ingress`` and
  ``transient_absorb`` (peak fractional flux drop). The time fields default to
  seconds; write ``30min`` for anything else. The lightcurve only scales the
  spectrum, so a source may be a spectral line *and* a transient.

A type is claimed only when **all** of its fields are given -- a source with
some but not all of the ``line_*`` or ``transient_*`` fields is an error, not
silently a plain source.

Mixing source types in one catalogue
....................................

A catalogue is a single table, so a file holding more than one source type
carries every type's columns and the rows that are not of a given type mark
those columns unset with ``null`` (or an empty field, with
``--ascii-delimiter ,``):

.. code-block:: text

    #format: name ra dec stokes_i line_peak line_width transient_start transient_period transient_ingress transient_absorb
    aline  0h24m20s -30d12m33s 1.0 1.42GHz 10MHz null null null null
    atrans 0h25m00s -30d10m00s 2.0 null    null  100  500  50   0.5
    both   0h23m40s -30d14m00s 3.0 1.30GHz 5MHz  200  400  40   0.2
    plain  0h24m00s -30d13m00s 4.0 null    null  null null null null

An unset column behaves exactly as if it were absent from the header for that
row. ``null``, ``none``, ``nan`` and an empty field are all accepted, in any
case.

See :doc:`schemas` for the full schema, and use ``--ascii-species`` to select
a non-default catalogue mapping (e.g. ``bdsf_gaul`` or ``bdsf_srl`` for PyBDSF
Gaussian or source catalogues, ``aegean`` or ``wsclean``).

FITS sky models
----------------

.. code-block:: console

    $ simms skysim --fits-sky skymodel.fits --column DATA visdata.ms

``--fits-sky`` can be a single FITS cube or a directory containing ``*I.fits``,
``*Q.fits``, ``*U.fits`` and ``*V.fits`` Stokes cubes. Several options tune
how the image is interpreted and predicted:

- ``--predict-backend`` -- choose ``auto`` (default), ``dft`` (a direct
  Fourier transform over bright pixels), ``fft`` (image-plane FFT with
  w-stacking) or ``perchan`` (one FFT per channel). ``auto`` picks a backend
  from the image size and source content.
- ``--pixel-tol`` -- minimum pixel brightness considered for the ``dft``
  backend (default ``1e-7``).
- ``--fits-spectrum`` -- how the FITS cube represents frequency: ``auto``,
  ``flat`` (constant per channel), ``poly`` (analytic log-polynomial), or
  ``cube`` (the cube is already a spectral cube). ``auto`` inspects the FITS
  header.
- ``--fits-spi`` -- spectral-index (and curvature) maps used with
  ``--fits-spectrum poly``.
- ``--fits-ref-freq`` -- reference frequency in Hz for the analytic spectrum.
  Defaults to the MS band centre.
- ``--fits-spectrum-order`` -- order of the log-polynomial (1 is a plain
  spectral index).
- ``--fits-sky-interp`` -- interpolation when the MS and FITS frequency grids
  do not match: ``nearest``, ``linear`` or ``cubic`` (default ``linear``).
- ``--do-wstacking`` / ``--no-do-wstacking`` -- enable or disable w-stacking
  on the FFT backends.
- ``--fft-precision`` -- ``single`` or ``double`` (default ``double``).

WSClean component lists
------------------------

.. code-block:: console

    $ simms skysim --wsclean-sky wsclean-model.txt --column DATA visdata.ms

``--wsclean-sky`` predicts from a WSClean component list (point and Gaussian
components, Stokes I). It shares the per-visibility prediction path with the
ASCII catalogue, so time/bandwidth smearing and primary beams work the same
way.

Adding to or subtracting from an existing column
-------------------------------------------------

``--mode`` says how the freshly simulated visibilities reach ``--column``.
The default, ``sim``, overwrites it. ``add`` and ``subtract`` instead combine
the simulation with an existing column, which defaults to ``--column`` itself:

.. code-block:: console

    # add the sky model on top of what is already in DATA
    $ simms skysim --ascii-sky skymodel.txt --column DATA --mode add visdata.ms

    # subtract the sky model from DATA, writing the residual to CORRECTED_DATA
    $ simms skysim --ascii-sky skymodel.txt --ic DATA --column CORRECTED_DATA \
        --mode subtract visdata.ms

``--ic``/``--input-column`` names the column to combine with when it is not
``--column``; it must already exist. Every mode still needs something to
simulate -- a sky model, ``--sefd``, or both.

Time and bandwidth smearing
---------------------------

The correlator averages each visibility over a channel of width ``CHAN_WIDTH``
and over an integration of length ``EXPOSURE``.  Both averages reduce the
amplitude of a source away from the phase centre, by more the longer the
baseline -- the familiar time and bandwidth smearing.  ``skysim`` reproduces
that, so a predicted model matches averaged data instead of over-predicting it.
The default is analytic smearing:

.. code-block:: console

    $ simms skysim --ascii-sky skymodel.txt --smearing analytic visdata.ms

A monochromatic, instantaneous prediction (the pre-3.1 behaviour) is:

.. code-block:: console

    $ simms skysim --ascii-sky skymodel.txt --smearing none visdata.ms

The residual phase of a source is :math:`\phi = 2\pi\nu(ul + vm + w(n-1))/c`,
and both averages are over a top-hat, so each contributes a real factor
:math:`\mathrm{sinc}(x) = \sin x / x` evaluated at half the phase swing across
the average:

.. math::

    x_\nu = \tfrac{1}{2}\,\Delta\nu\,\frac{\partial\phi}{\partial\nu},
    \qquad
    x_t = \tfrac{1}{2}\,\Delta t\,\frac{\partial\phi}{\partial t}

The frequency derivative is fixed, so the bandwidth factor costs one
:math:`\mathrm{sinc}` per row and source; the time derivative is the fringe
rate of a baseline turning with the Earth at the phase-centre declination, and
is evaluated per channel.  Both factors are exactly 1 at the phase centre,
and :math:`\mathrm{sinc}` is even, so neither depends on the overall sign
convention of ``uvw``.
This is the standard first-order treatment: the average is taken about the
channel and dump centres, so only the amplitude changes, and it holds while the
fringe rate is constant across one integration.

Why it matters most for ``--mode subtract``: real data *are* smeared, so
differencing an unsmeared model against them leaves a residual that grows with
baseline length and with offset from the phase centre -- exactly the regime
(a bright source at or beyond the edge of the imaged field, in an MS averaged
for continuum self-calibration) that makes one want ``subtract`` in the first
place.

Only the per-visibility kernels can carry the factor, so it applies to
``--ascii-sky``, ``--wsclean-sky`` and a ``--fits-sky`` predicted with
``--predict-backend dft`` (including the component bridge a FITS model with few
bright pixels takes when a primary beam is attached).  The FITS gridder and
a-term backends transform whole images and cannot; under the default they warn
and predict unsmeared.

``--smearing subsample`` closes that gap by integrating instead of correcting:
the whole gridder prediction is repeated at sub-times within the dump (the
``uvw`` rotated *exactly* to each sub-time, the beam tracking along) and at
sub-frequencies within each channel, and averaged.

.. code-block:: console

    $ simms skysim --fits-sky model.fits --smearing subsample visdata.ms

The per-axis sub-sample counts are chosen automatically, once per run from
MS-global bounds (longest baseline, longest dump, widest channel, the image's
corner offset), so the result cannot depend on ``--row-chunks`` or
``--nworkers``; when smearing is negligible the counts are 1x1 and the run
costs nothing extra.  ``--smearing-subsamples`` caps each axis (default 8) --
cost multiplies with the counts -- and a capped run **warns** with the residual
amplitude bias it accepts.

Two caveats.  Sub-sampling is a ~1% method: the counts hold the per-sub-interval
phase swing at 0.5 rad, a one-sided midpoint bias of about 1%, against the
analytic factor's ~1e-4 on the per-visibility paths (which is why those paths
keep the analytic factor even under ``subsample``).  And for an image with an
analytic spectrum (``--fits-spectrum poly``) the sub-sampled average also
integrates the *sky spectrum* over the channel -- more physical, but a real
difference from the analytic factor, which smears only the phase; spectral
cubes keep each channel's plane and shift only the gridding frequency, the same
first-order treatment the analytic factor applies.  Note that under
``--predict-backend auto`` the cost model decides between ``dft`` (analytic)
and ``fft`` (sub-sampled); the log states which algorithm actually ran.

Thermal noise
-------------

.. code-block:: console

    $ simms skysim --ascii-sky skymodel.txt --column SIMULATED_DATA --sefd 421 visdata.ms

``--sefd`` is the System Equivalent Flux Density, in Jy.  (``telsim`` also
accepts ``--tsys-over-eta``, :math:`T_\mathrm{sys}/\eta`, and derives an SEFD
from it when building the MS; ``skysim`` takes the SEFD directly.)

Use ``--seed-noise`` to make the noise realisation reproducible at a given
chunking. (``--seed`` is the deprecated pre-3.1 name for the same option.)
The realisation depends on ``--row-chunks`` and ``--nworkers``, so reproducing
it needs the same values for all three options.

Corruptions
-----------

``skysim`` can apply RIME Jones corruptions to the predicted visibilities from
a YAML specification:

.. code-block:: console

    $ simms skysim --ascii-sky skymodel.txt --column DATA \
        --corruptions corruptions.yaml --seed-gains 42 visdata.ms

The file describes an ordered list of terms and a specification for each one:

.. code-block:: yaml

    gains:
      terms: [G, B]
      spec:
        - label: G
          type: scalar
          complex: true
          axes: [time]
          period:
            time: "2min"
          amplitude: 0.1
        - label: B
          type: scalar
          complex: true
          axes: [frequency]
          period:
            frequency: "8MHz"
          amplitude: 0.05

Term labels are arbitrary strings. ``terms`` gives the multiplication order;
the per-baseline corruption is :math:`V'_{pq} = J_p(t,f) \, V_{pq}(t,f) \,
J_q(t,f)^H`.

``type`` selects the Jones form:

``scalar``
    :math:`g I` -- one gain per antenna, both polarisations identical.
``diagonal``
    :math:`\mathrm{diag}(g_x, g_y)` -- independent per-feed gains with no
    leakage.  Needs at least 2 correlations; on a 4-correlation MS the
    cross-hands mix feeds, so XY sees :math:`g_x` on antenna p and
    :math:`g_y` on antenna q.
``full``
    a dense 2x2 Jones with leakage.  Requires a 4-correlation MS.

Leaving ``type`` out gives ``diagonal``, falling back to ``scalar`` only on a
single-correlation MS, which has no second feed to give its own gain.  Leakage
is never implied -- ``full`` has to be asked for.  An explicit type the MS
cannot carry is an error rather than a silent downgrade.

``diagonal: true``/``false`` is the deprecated boolean spelling of ``scalar``
and ``full``; it warns and still works.  Note it never meant the ``diagonal``
type -- that form was previously unreachable.

``complex: true`` uses a complex sinusoid, ``false`` a real cosine.

``axes`` selects which dimensions vary (``time`` and/or ``frequency``).  ``period``
is a mapping from axis name to value; values can be raw numbers (seconds for
``time``, Hz for ``frequency``) or ``astropy`` strings such as ``"2min"`` or
``"2MHz"``.  A scalar ``period`` is accepted as shorthand when a term has a
single axis.

.. note::

   A bare ``8.0e6`` is a *string* in YAML, not a float -- YAML wants an explicit
   exponent sign (``8.0e+6``).  A period that parses as a unitless string is
   rejected with "not convertible"; write ``8000000``, ``8.0e+6`` or ``"8MHz"``.

The random per-antenna phases (and matrices, for full terms) draw from
``--seed-gains``; omitting it gives a deterministic per-label draw. Corruptions
never touch the thermal-noise stream, which is seeded separately by
``--seed-noise``.

``diagonal`` and ``full`` terms map correlation index onto feed index by
position, so they need the MS's ``POLARIZATION.CORR_TYPE`` in a standard linear
(``XX..YY``) or circular (``RR..LL``) order, and ``skysim`` refuses anything
else rather than assign the wrong feed.  ``scalar`` terms reach every
correlation alike and impose no such requirement.

``terms`` is normally a list, but a plain string is accepted as shorthand and
split on commas and whitespace, so ``terms: "G, B"`` and ``terms: [G, B]`` mean
the same thing.

``terms`` selects from ``spec``, so one file can hold a library of terms and
enable a subset.  Every entry is checked for structural validity -- axes,
period, amplitude, and the type declaration -- whether it is listed or not, so a
typo in a term you have not enabled yet still fails now.  Whether a term's Jones
form fits *this* MS is checked only for the terms you list, so an unused
``full`` entry does not veto a scalar-only run on a 2-correlation MS.

A spec that would corrupt nothing is rejected rather than run: an empty file,
one with no top-level ``gains`` or ``pointing`` block, an empty ``terms`` list,
or every listed term at ``amplitude: 0``.  A single zero-amplitude term beside
a real one is the identity and stays valid.  Any other top-level key is ignored
with a warning.

Phases are referenced to the earliest time and lowest frequency in the *MS*,
and gains are sized from the ``ANTENNA`` table, not from the rows a given run
happens to select.  Separate ``--field-id`` or ``--spw-id`` runs over one MS
therefore give the same antenna the same gain, and the result does not depend
on dask chunk boundaries.

Gains corrupt the sky signal only.  Receiver noise enters the signal chain
after the antenna gains, so a noisy run computes :math:`V'_{pq} = J_p V_{pq}
J_q^H + n_{pq}`: ``--sefd`` noise is added after the corruptions and is not
gain-modulated.  A noise-only run (``--sefd`` with no sky model) therefore has
nothing for ``--corruptions`` to act on, and warns.

Pointing errors
................

The same file can carry a top-level ``pointing`` block, on its own or beside
``gains``.  A mispointed antenna sees the sky through a shifted primary beam,
which is direction-dependent, so pointing errors are applied inside the beam
kernels rather than in the post-prediction gain chain:

.. code-block:: yaml

    pointing:                 # needs --ascii-sky and --primary-beam
      static: "30arcsec"      # rms of each antenna's constant offset, per axis
      amplitude: "10arcsec"   # drift amplitude per axis (0/omitted = no drift)
      period: "20min"         # required when amplitude > 0 (bare number = seconds)
      taylor: laplacian       # default; 'first' drops the curvature term
    gains:                    # optional when 'pointing' is present
      terms: [G]
      spec:
        - {label: G, type: scalar, axes: [time], period: "2min", amplitude: 0.1}

Each antenna :math:`a` points off by, along each axis independently,

.. math::

    \delta_a(t) = s_a + A \cos\!\left(\frac{2\pi (t - t_0)}{P} + \phi_a\right),
    \qquad s_a \sim \mathcal{N}(0, \sigma_s^2),\quad \phi_a \sim U[0, 2\pi),

with :math:`\sigma_s` = ``static``, :math:`A` = ``amplitude`` and :math:`P` =
``period``.  The axes are those of the beam's feed frame, the frame the beam
model is evaluated in: sky :math:`l`/:math:`m` at the pointing centre rotated by
the parallactic angle for an alt-az mount, and unrotated for any other mount.
So an alt-az antenna's offsets turn with the sky, as a mount-fixed pointing
error would.

Angles need an explicit unit (``"30arcsec"``, ``"0.5arcmin"``): a bare number is
ambiguous and is rejected, except ``0``.  ``period`` follows the gain rules -- a
bare number is seconds, or give an ``astropy`` string.

The draws come from ``--seed-gains`` under the label ``pointing``, so the same
seed reproduces them and gains and pointing can be changed independently (a
gains term may not itself be labelled ``pointing`` beside a ``pointing``
block, since it would share that random stream).  As
for the gains, :math:`t_0` is the earliest time in the whole MS and the offsets
are drawn for every row of the ``ANTENNA`` table, so per-field runs agree.

Pointing errors need ``--ascii-sky`` with ``--primary-beam``; a FITS or WSClean
sky model, or a noise-only run, is an error.  They are evaluated by expanding
each antenna's beam about its nominal pointing, with derivative grids sampled
on the same parallactic-angle grid as the beam itself:

``taylor: laplacian`` (default)
    :math:`E + \delta_l D_l + \delta_m D_m + \tfrac14 |\delta|^2 \nabla^2 E`.
    Averaged over antennas the beam becomes
    :math:`E + \tfrac12 \sigma_\mathrm{eff}^2 \nabla^2 E` with
    :math:`\sigma_\mathrm{eff}^2 = \sigma_s^2 + A^2/2`, which is exact to second
    order in expectation.  For MeerKAT L band at 1.4 GHz and
    :math:`\sigma_\mathrm{eff}` = 30″ that is a voltage loss of about
    1.8e-4 on axis (3.5e-4 in power).  On the flanks beyond about 0.95° the
    beam curves upward (:math:`\nabla^2 E > 0`), so sources there brighten on
    average.  Each realisation is still only right to first order where the
    beam is anisotropic -- the isotropic Laplacian cannot represent a
    curvature that differs between directions.  In RMS over realisations it
    is smaller than ``first``'s error everywhere except where the curvature
    changes sign (near 0.9° at 1.4 GHz), where the two are equal; measured at
    30″ and 1.4 GHz for MeerKAT L band it is about 25 times smaller on axis.
``taylor: first``
    :math:`E + \delta_l D_l + \delta_m D_m`.  The mean over antennas is
    :math:`E`, with no pointing loss at all, and each realisation is off by
    order :math:`(\delta/\mathrm{FWHM})^2` -- an RMS of 7e-5 to 2.5e-4 in
    voltage at 30″ in MeerKAT L band, largest on axis.

The derivatives are taken by central differences.  ``first`` holds 3 times the
beam grid in memory and ``laplacian`` 4 times, all within
``--beam-grid-max-gib``; the ceiling is checked before anything is allocated.
A measured FITS-cube beam is interpolated bilinearly, so it has no meaningful
curvature: those types fall back to first-order pointing with a warning (and a
run whose every type is a FITS cube is effectively ``taylor: first``).  A
warning also flags offsets large enough that the expansion itself is more than
1% wrong at the largest offset drawn.

Polarisation and polarisation basis
-------------------------------------

``--polarisation`` (default true) simulates all available Stokes parameters;
``--no-polarisation`` restricts the prediction to Stokes I. The coherency is
built in the MS's feed basis, read from ``POLARIZATION.CORR_TYPE``: linear for
``XX``/``XY``/``YX``/``YY``, circular for ``RR``/``RL``/``LR``/``LL``.
``--pol-basis linear|circular`` is only needed for an MS whose ``CORR_TYPE``
does not identify the feeds (Stokes or mixed codes; simms otherwise warns and
assumes linear). A ``--pol-basis`` that contradicts ``CORR_TYPE`` is an error.
Beams build the brightness in the linear feed basis internally, so a circular
MS with a beam still carries the physics correctly once the basis transform is
folded into the Jones.

Selecting a field or spectral window
--------------------------------------

``--field-id`` and ``--spw-id`` select one field and one spectral window from a
multi-field or multi-SPW MS. Defaults are ``0``. ``--spw-id`` is a
``DATA_DESC_ID``: it selects the rows to predict, and their spectral window and
polarization are looked up in the ``DATA_DESCRIPTION`` table. On the usual MS,
where ``DATA_DESC_ID`` *n* points at ``SPECTRAL_WINDOW`` *n* (every MS ``telsim``
writes), this is simply the SPW ID. ``skysim`` runs one field/SPW at a time;
repeat the command with different IDs if you need several.

Chunking large MSs
-------------------

.. code-block:: console

    $ simms skysim --ascii-sky skymodel.txt --column SIMULATED_DATA --row-chunks 5000 largevis.ms

``--row-chunks`` controls the row-wise task/memory granularity. It is an upper
bound: the actual chunk size is reduced so that every worker (``--nworkers``)
gets several chunks, floored at 256 rows. This prevents a short track from
leaving workers idle. ``--chan-chunks`` splits the channel axis in the same way
when you need smaller per-channel tasks.

Because thermal noise is generated per dask block, its realisation for a given
``--seed-noise`` depends on the chunking. To reproduce a previous noisy run,
pass the same ``--row-chunks`` and ``--nworkers``.

Where to next
-------------

- :doc:`telsim` -- create the target MS.
- :doc:`beams` -- attach primary beams and a-terms.
- :doc:`ms-conventions` -- how the primary beam centre is read from
  ``POINTING.DIRECTION``.
- :doc:`schemas` -- full sky model and catalogue-mapper schemas.
- :doc:`../cli` -- full option reference, including all abbreviations.
