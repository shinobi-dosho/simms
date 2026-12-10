### 3.0.3 -> 3.1.0

**Upgrading from 3.0.x.** These change what an existing script or recipe does;
each is described in full below.

- `skysim` predicts time- and bandwidth-smeared visibilities by default
  (`--smearing analytic`). Pass `--smearing none` to reproduce 3.0.x models.
- Stimela Ninja is no longer installed with simms. Recipes and dosho workflows
  that use the simms steps need `pip install "simms[ninja]"`.
- `telsim --startha` is now the local hour angle at the first integration
  centre (it was a pi-radian, Greenwich, track-centre offset), and UVW is no
  longer centred half a track before `TIME`.
- `skysim --mode add/subtract` now reads `--column` when `--input-column` is
  not given, instead of overwriting it.
- `telsim` writes a different `W` (the old one was wrong; see below). `U` and
  `V` are unchanged.
- `skysim` builds the coherency in the MS's feed basis from
  `POLARIZATION.CORR_TYPE`. A circular MS used to get a linear coherency unless
  `--pol-basis circular` was given; a `--pol-basis` that contradicts the MS is
  now an error.
- `telsim --tsys-over-eta` noise is ~1e26 times larger than before (it is now
  in Jy, as intended).
- `skysim --no-polarisation` predicts Stokes I from a polarised catalogue (it
  predicted `I + Q`, or `I + V` on a circular MS).
- `--spw-id` is a `DATA_DESC_ID` everywhere. Nothing changes on an MS where
  `DATA_DESC_ID` n points at `SPECTRAL_WINDOW` n, as every `telsim` MS does.
- The `bdsf_srl` mapper reads the deconvolved `DC_Maj`/`DC_Min`/`DC_PA`; a
  `#format` table using `Maj`/`Min`/`PA` with it is now rejected.
- `telsim --low-source-limit`/`--high-source-limit` also set `FLAG`.
- `primary-beam apply`/`correct` fold the beam into each source's spectrum
  rather than scaling its flux by a band average: fluxes and `cont_coeff_*`
  change, `apply` may add continuum columns, and `correct` drops a source when
  the beam falls below `--pb-cutoff` anywhere in the band.
- The primary beam is centred on `FIELD.REFERENCE_DIR`/`DELAY_DIR` when
  `POINTING.DIRECTION` is unusable, and each field takes the `POINTING` row of
  its own time span. Beams change on a rephased or multi-field MS.
- `primary-beam apply`/`correct` honour `ANTENNA.MOUNT` (a non-alt-az array is
  no longer averaged over parallactic angle), and an MS without a `MOUNT`
  column is an error in `primary-beam` and `skysim --primary-beam`.
- `skysim --seed` is deprecated in favour of `--seed-noise`.
- simms is released under Apache-2.0; 3.0.2 and earlier remain GPL-3.0-only.

**All changes.**

- CLI: `--help` and the CLI reference show every option's default. An
  out-of-range value (`--smearing-subsamples 0`, `--beam-pa-step 0`, a negative
  `--sefd`, `--tsys-over-eta`, `--field-id` or `--spw-id`) is a one-line usage
  error naming the option, instead of a multi-line pydantic `ValidationError`
  -- or, for `--beam-pa-step` and `--sefd`, being accepted. `--fits-ref-freq`
  accepts units (`1.4GHz`) like the other frequency options. `telsim --list`
  describes each layout instead of printing `---`, `SIMMS_TRACEBACK=0` no
  longer turns tracebacks on, and the `--rowchunks`, `--column` (telsim) and
  `--smearing` help no longer misstate what they do.

- A custom `--source-schema` that is only a fragment (the renamed entries)
  fails with a message saying a schema is a full copy of
  `source_schema.yaml`, not a bare `TypeError`. The docs example that showed a
  fragment as the whole file now says to copy the file and how.

- Docs: the quick-start and chain examples set `--direction` (the default
  phase centre left the sky model ~8 degrees off), `-ic` replaces a
  non-existent `--ic`, the built-in mapper list includes `bdsf_srl`, and native
  WSClean files are pointed at `--wsclean-sky` rather than `--ascii-species
  wsclean`. The schema files' `info` text names the right options and gives
  every default unit.

- Packaging: PyPI classifiers and keywords (the README's Python-versions badge
  showed "missing"), a README with installation and a quick start, and
  absolute links that work on PyPI. The vendored katbeam tables' NOTICE now
  reproduces katbeam's BSD-3-Clause licence text, as its conditions require,
  rather than linking to a generic copy.

- `skysim --no-polarisation`: an ASCII model now predicts Stokes I. The
  unpolarised path kept the first correlation of the full brightness matrix,
  `XX = I + Q` (or `RR = I + V`), as its "Stokes I", so a polarised catalogue
  was mispredicted; the test's reference RIME made the same slip, so neither
  caught it.

- `--spw-id` is a `DATA_DESC_ID` on every path, with its spectral window and
  polarization resolved through `DATA_DESCRIPTION` (the `--aterm-config` path,
  the thermal noise and `primary-beam` already did this). skysim's other paths
  took the n-th `DATA_DESC_ID` partition present for the field, frequencies from
  `SPECTRAL_WINDOW` row n and correlations from `POLARIZATION` row 0, so where
  `DATA_DESC_ID` and `SPECTRAL_WINDOW` differ the model was predicted at another
  window's frequencies and written onto these rows. `primary-beam apply` and
  `correct` had the same partition and frequency indexing.

- `skysim --sefd` and `telsim --sefd` on a spectral window with a negative
  `CHAN_WIDTH` (which `telsim --dfreq` accepts) wrote NaN in every visibility;
  the noise now uses the channel width's magnitude.

- `primary-beam apply`/`correct` refuse a native PyBDSF catalogue, which they
  rewrote as if its header were a `#format` line 0: the continuum columns
  overwrote `DEC` and the following columns, and no flux was scaled. Use
  `skysim --primary-beam` with such a catalogue. A `#format` table whose header
  follows a comment preamble (allowed with the PyBDSF mappers) is now rewritten
  at its header line rather than line 0.

- FITS sky models: `BUNIT` is matched without regard to case or spaces, so
  `JY/BEAM` (as AIPS and many exports write it) is converted from Jy/beam
  instead of being read as Jy/pixel and over-predicted by the number of pixels
  per beam.

- `telsim --low-source-limit`/`--high-source-limit` set `FLAG` (every channel
  and correlation) as well as `FLAG_ROW`; imagers read `FLAG`, so the
  "flagged" rows were still used. A limit of 0 (the horizon) now applies.

- `telsim --sensitivity-file` works without `--smooth`, interpolating the
  SEFDs linearly between the tabulated frequencies; it used to fail with
  `UnboundLocalError`. `--smooth` only accepts `polyn` or `spline`, and `polyn`
  without `--fit-order` is a clear error rather than a `TypeError`.

- The `bdsf_srl` mapper maps the deconvolved `DC_Maj`/`DC_Min`/`DC_PA`, like
  `bdsf_gaul`. The measured `Maj`/`Min`/`PA` include the restoring beam, which
  imaging the predicted visibilities then applied a second time.

- `telsim`: fix the `W` row of the baseline-to-`UVW` rotation, which had the
  wrong sign on its X and Y terms. It was not orthogonal to `V` (`v.w = sin
  2*dec`), so `|UVW|` differed from the baseline length -- by up to ~80 m on
  MeerKAT -- and `W` was unphysical. Any MS written by an earlier `telsim`
  carries the wrong `W`. It matters most for skysim's default smearing, whose
  Earth-rotation fringe rate depends on `W`, and for w-projection imaging.
  `U` and `V` were always right.

- `telsim --tsys-over-eta`: the SEFD derived from it is now in Jy. `2 k
  (Tsys/eta) / A` is in W m^-2 Hz^-1 and was used as Jy, so the noise came out
  ~1e26 times too small. A per-antenna dish size (MeerKAT, any heterogeneous
  layout) also crashed with "truth value of an array ... is ambiguous".

- `skysim`: the polarisation basis of an ASCII or FITS model comes from the
  MS's `POLARIZATION.CORR_TYPE`, not from `--pol-basis`, which defaulted to
  `linear` whatever the MS said. On a circular MS that wrote the linear
  coherency (`I + Q` into `RR`) without warning, and the circular-basis fix
  below only took effect if `--pol-basis circular` was also given. The option
  now defaults to unset; it fills in for an MS whose `CORR_TYPE` does not
  identify the feeds (Stokes or mixed codes) and is an error when it
  contradicts it.

- CLI: `--log-level` works again. Logging was left to the Ninja runner, so once
  Ninja became optional the plain CLI printed no INFO or DEBUG record at all,
  whatever the level, and warnings came out unformatted. Records now go to
  stderr as `<time>-<command>-<LEVEL> | <message>`, as in 3.0.2.

- Dependencies: cap `dask-ms` below 0.3. dask-ms 0.3.0 moves table writes onto
  an alpha `arcae` release, and a fresh install that resolved it failed on the
  first `telsim` write (`ArrowInvalid: Number of data dimensions 2 does not
  match number of column dimensions 3`). CI's wheel-install check now installs
  with plain pip, as users do. Also in 3.0.3.

- `skysim`: fix ASCII sky models on circular-correlation MSs (`RR, RL, LR,
  LL`). Q, U and V reached the brightness matrix as U, V and Q respectively,
  so any polarised source was predicted wrongly; Stokes I and linear-basis
  MSs were unaffected. See #249 and #252.

- Correct `telsim --startha` to local hours at the first integration centre,
  including zero. Resolve the nearest occurrence to `--starttime` (or now),
  and derive UVW and elevations from the actual MS timestamps. This replaces
  the undocumented pi-radian, Greenwich, track-centre convention; timestamp
  mode also no longer centres UVW half a track before TIME. See #207 and #206.

- Fix built-in ASCII species mapper selection and accept native PyBDSF ASCII
  catalogues with their metadata preamble, full commented column header and
  measurement/error columns. Preserve each Gaussian's integrated flux,
  deconvolved FWHM, optional Stokes polarization and reference-frequency
  spectrum. Missing indices are flat; nonzero indices without a valid
  reference frequency fail rather than silently predicting a flat spectrum.

- WSClean IDG diagonal a-term FITS screens can be exported with
  `primary-beam to-fits --fits-format wsclean --ms ...` and imported with
  `skysim --aterm-config ...`. Export writes a sky-frame time-dependent
  voltage cube and companion parset; import preserves per-antenna complex
  gains with nearest time/frequency selection across component and FITS skies.

- **Licence: simms is now Apache-2.0, not GPL-3.0-only.** The project was
  relicensed from the GNU GPL v3 to the Apache License, Version 2.0 (`LICENSE`
  replaced; a `NOTICE` added; `pyproject.toml`, `CITATION.cff` and the docs
  updated, and both files shipped in the distributions). Releases up to and
  including 3.0.2 were published as `GPL-3.0-only`; this applies from the
  next release. The `NOTICE` records the project's policy that it stays open
  source irrespective of contributors' employment or institutional
  affiliations, that each contributor is responsible for having the right to
  submit their contribution under this licence, and the request to cite simms
  in research (a scholarly request, not a licence condition). The vendored
  katbeam beam tables keep their own BSD-3-Clause attribution.

- **Stimela Ninja is now optional.** The `simms` CLI and the Python
  simulation code no longer import it; install `simms[ninja]` to use the
  `simms.apps.telsim:telsim`, `simms.apps.skysim:skysim` and
  `simms.apps.primary_beam:primary_beam` steps in Ninja recipes or dosho.
  Those targets keep their names and load their workflow adapter lazily;
  without the extra they say how to install it. The CLI options are now
  generated from the same typed app signatures. `fitstoolz` is required at
  `>=0.2.2`, the first release that does not pull Ninja in itself, so a base
  install is Ninja-free.

- `primary-beam`: mosaic operations. Repeat `--ms` (or `--pointing-centre`)
  once per pointing, and `apply`/`correct` use the weighted-RMS effective
  response of a linear PB-aware mosaic. Weights default to equal; repeat
  `--mosaic-weight` to give relative inverse-noise-variance or imaging weights
  in pointing order. The beams page documents how this differs from
  Montage/MosaicQueen's normalisation and cutoffs.

- `skysim --mode add/subtract` now combines with `--column` by default.
  **Behaviour change:** without `--input-column`, the arithmetic was skipped
  and `--mode add` silently overwrote the column it was asked to add to.
  `--input-column` now defaults to `--column` (and the choice is logged); a
  missing input column raises instead of overwriting; and `--input-column`
  with `--mode sim` warns that it is ignored.

- ASCII sky models: one catalogue can hold line, transient and plain sources.
  A `null`/`none`/`nan` (or, in a delimited file, empty) value leaves that
  parameter off the row's source, so a mixed table no longer fails with a
  `TypeError`. `transient_start` now defaults to seconds like the other
  transient fields, and parse/validation errors name the file and line.

- Beam centre: when `POINTING.DIRECTION` is unusable, the beam centre now
  falls back through `FIELD.REFERENCE_DIR` and `FIELD.DELAY_DIR` before the
  phase centre. On an MS rephased with `chgcentre`/`phaseshift` the beam was
  previously centred on the new phase centre (a source 62.5' off the pointing
  came out 50x too bright). Unchanged on an MS that has not been rephased.

- The `POINTING` row is now chosen from the time span a run selects, not
  always row 0, so each field of a multi-field or mosaic MS gets its own beam
  centre. MSs without a usable `TIME` column still use row 0.

- `primary-beam apply`/`correct` honour `ANTENNA.MOUNT`: the beam is averaged
  over the parallactic-angle track only for an alt-az array (the standalone
  tool always assumed alt-az). The first antenna's mount decides, with a
  warning for a mixed array. Alt-az mounts are now matched by name (`ALT-AZ`,
  `ALTAZ`, `AZEL`, `AZ-EL`, ignoring a `+NASMYTH` focus suffix) everywhere, not
  by substring, and an unrecognised mount warns before falling back to
  non-rotating. A missing `MOUNT` column now fails clearly in both
  `primary-beam` and `skysim` instead of raising an `AttributeError`.

- FITS beam cubes: `CUNIT` is honoured on the L/M and FREQ axes, so a cube in
  radians no longer loads scaled by 180/pi. An absent `CUNIT` still means
  degrees/Hz; one that is unparseable or measures the wrong quantity is an
  error.

- `primary-beam`: the `output` it reports is now the path actually written,
  including a defaulted filename (previously `None`). For
  `--fits-format cattery` it is the file prefix, and a new `files` output
  lists every path written.

- Beam tables: evaluating a band-tabulated beam outside its range (e.g. the
  default L-band table on UHF channels) still clamps, but now warns once,
  naming both ranges. The averaged power beam is evaluated in bounded slabs,
  so the fallback skysim takes when the a-term cache exceeds
  `--beam-grid-max-gib` no longer has unbounded memory use.

- `skysim`: antenna pointing errors, via a new top-level `pointing:` block in
  the `--corruptions` YAML (on its own or beside `gains:`). Each antenna gets a
  static offset drawn from `N(0, static)` plus an optional sinusoidal drift
  (`amplitude`, `period`, random phase per antenna), independently on each
  feed-frame axis, seeded by `--seed-gains` and referenced to the whole MS like
  the gains. A pointing error is direction-dependent, so it is applied inside
  the beam kernels, not the gain chain: each antenna's beam is Taylor-expanded
  about nominal pointing with derivative grids interpolated in parallactic
  angle like the beam itself. `taylor: laplacian` (the default) adds the
  `1/4 |offset|^2 lap(E)` term, which makes the mean over antennas
  `E + 1/2 sigma^2 lap(E)` -- exact to second order, about a 1.8e-4 voltage
  loss on axis for 30 arcsec in MeerKAT L band, and a gain on the flanks past
  ~0.95 degrees where the beam curves upward; `taylor: first` has no mean loss
  and a per-realisation error of order `(offset/FWHM)**2`. Angles need explicit
  units. The derivative grids cost 2x (first) or 3x (laplacian) the beam grid,
  within `--beam-grid-max-gib`, and FITS-cube beams fall back to first order
  (their bilinear interpolation has no usable curvature). Supported for
  `--ascii-sky` with `--primary-beam` only; FITS, WSClean and noise-only runs
  refuse a pointing block rather than ignore it. The spec is now loaded and
  validated before the sky is prepared, and an unknown top-level key warns.

- `primary-beam`: `apply`/`correct` now fold the beam into a model's *spectrum*
  rather than scaling its flux by one band-averaged number. The beam narrows
  across the band, so an off-axis source is attenuated far harder at the top of
  the band than the bottom: in MeerKAT L band the beam alone contributes about
  -1.1 to the spectral index at 0.5 degrees off axis -- larger than a typical
  synchrotron index -- and -6.5 at 1 degree. Scaling the flux and leaving
  `cont_coeff_*` untouched therefore wrote a model whose in-band flux was wrong
  by tens of percent: for a 1 Jy, alpha=-0.7 source at 0.5 degrees over
  900-1530 MHz, an effective index of -0.70 against a true -1.72, and -21% to
  +33% per channel. The fold is exact in the basis both sides already use --
  simms' continuum spectrum is `ln S = ln S_ref + sum c_k x**k` with
  `x = ln(nu/nu_ref)`, and the beam is fitted as `ln A(nu)` in the same basis
  about the same reference, so multiplying the two spectra is adding their
  coefficients: the reference flux picks up `exp(a0)` and each `cont_coeff_k`
  picks up `a_k` (`correct` negates them). That takes the same case to 0.98%
  worst-channel error and reproduces the -1.72 index. The residual is the
  log-polynomial fit error, reported when it exceeds 1%. FITS cubes get a beam
  per plane at the cube's own frequencies, in place of one 2D map broadcast
  across every channel. A model written without continuum columns gains them
  (the beam gives every source a spectrum whether or not it had one), reusing
  the file's own aliases where a schema renames fields. Three cases cannot
  carry a spectrum and keep one averaged number with a warning: a 2D image, a
  single-channel MS, and a custom `--source-schema` that does not declare the
  continuum fields, since writing them would produce a model that same schema
  could not read. Two behaviour changes come with this: `apply` may add columns
  to a model that had none, and `correct` now drops a source when the beam
  falls below `--pb-cutoff` anywhere in the band rather than when the band
  average does -- dividing by a per-channel beam cannot recover a channel the
  beam nulls. `skysim --primary-beam` was already correct and is unchanged: it
  carries a per-channel beam grid and needs no fit at all.

- CLI: six defects found by fuzzing the command surface, none of which the
  option-contract tests could see -- they check the shape of the generated
  options, not what happens when the values are wrong. **Options placed after
  the positional argument were silently dropped**: `chain=True` on the root
  group makes click give every subcommand `allow_interspersed_args=False`, so
  parsing stopped at the MS and the rest was reassigned to a following command
  that does not exist, surfacing as `Error: No such option '-n'` from
  `simms telsim obs.ms --telescope meerkat`. Interspersing is now re-enabled
  whenever nothing in the remaining arguments names another subcommand, so
  `simms telsim ... skysim ...` still splits and a sky model file called
  `skysim` stays a path. **Errors below the CLI reached the terminal as bare
  tracebacks** (68 of 88 fuzzed invocations); they are now reported as one
  `Error:` line, with the traceback still available under `--log-level DEBUG`
  or `SIMMS_TRACEBACK=1`. **`telsim` accepted values that cannot describe an
  MS** and exited 0 -- `--nchan 0` wrote `NUM_CHAN=0`, `--dtime -8` a negative
  `EXPOSURE`, `--direction J2000,1h0m0s,-999d0m0s` silently wrapped to +81
  degrees -- with the worst case compounding: a `--dtime -8` MS made a later
  `skysim --sefd` fill `DATA` with NaNs, both steps reporting success. These
  are rejected up front; a negative `--chan-width` is deliberately still
  accepted, since a reversed sideband is a real spectral window. **A typo in
  `--telescope` deleted the MS already at the target path** before failing:
  `create_ms` removed it on entry, and now does so just before the first write,
  once the layout, subarray, frequencies and uv coverage have resolved.
  **`--log-level` omitted `DEBUG`** while `set_logger` had always honoured it;
  it is added and case-insensitive, and an unknown level now falls back to INFO
  rather than to DEBUG (a typo used to turn logging all the way up).
  **`--chain` permanently stripped the `ms` argument from `telsim`** for the
  rest of the process, since the shared command object was mutated in place --
  visible to a shinobi Recipe, dosho, or any in-process caller.

- `skysim`: new `--smearing subsample` brings time/bandwidth smearing to the
  FITS gridder backends (`fft`, `perchan` and a-term beams), which the analytic
  factor cannot reach: the whole backend prediction is repeated at sub-times
  within each dump and sub-frequencies within each channel and averaged, which
  is what the correlator does. Sub-dump `uvw` are rotated *exactly* (a 3x3
  rotation from the phase-centre declination -- no hour angle needed, no
  small-angle approximation) and a-term beams track the shifted times; for a
  flat-spectrum image on the `fft` backend the sub-frequencies ride one
  expanded gridder call, so the extra cost there is degridding only. Per-axis
  counts are frozen once per run from MS-global bounds -- never per dask block,
  so the model cannot depend on `--row-chunks`/`--nworkers` -- and come out 1x1
  (free) when the MS does not smear; `--smearing-subsamples` caps them
  (default 8), and a capped run warns with the residual amplitude bias it
  accepts. Sub-sampling is a ~1% method (the counts hold the per-sub-interval
  phase swing at 0.5 rad), so the per-visibility paths keep the analytic
  factor (~1e-4) even under `subsample`; thermal noise is added once, outside
  the average, so it is neither shrunk nor correlated by the sub-sampling. The
  `--smearing analytic` gridder warning now points at `--smearing subsample`.

- `skysim`: predicted visibilities now carry time and bandwidth smearing, via
  the new `--smearing` option (`analytic`, the default, or `none` for the
  previous monochromatic, instantaneous prediction). The correlator averages
  each visibility over `CHAN_WIDTH` and over `EXPOSURE`, so an unsmeared model
  over-predicts every source away from the phase centre, by more the longer the
  baseline. That was a modelling choice for a simulation from scratch but a
  silent correctness bug for `--mode subtract` against real averaged data,
  where it left a residual growing with baseline length and with offset from
  the phase centre. Each average is over a top-hat, so each contributes a real
  `sinc` factor on the phasor: the bandwidth term is frequency-independent and
  costs one `sinc` per row and source, the time term follows the fringe rate of
  a baseline turning with the Earth at the phase-centre declination and is
  evaluated per channel. Both are exactly 1 at the phase centre. Worked
  example, MeerKAT L-band (1.28 GHz, 7.7 km baselines) averaged to 128 channels
  and 8 s dumps: a source 51' off axis decorrelates to ~0.11 of its coherent
  amplitude on the longest baselines, so the old model over-predicted it
  ninefold there. Only the
  per-visibility kernels can apply it, so it covers `--ascii-sky`,
  `--wsclean-sky` and `--fits-sky` with `--predict-backend dft` (including the
  component bridge used for a FITS model with few bright pixels and a primary
  beam); the FITS gridder and a-term backends transform whole images, and a run
  that lands on one warns and predicts unsmeared rather than silently claiming
  to have smeared. On a uniform channel grid the time factor's sine rides a
  second phasor recurrence, the way the phase itself already does, and the
  unsmeared loop is kept separate from the smeared one: `--smearing none` runs
  the kernel it always ran, and `analytic` costs ~1.2-1.4x on a 300-source,
  256-channel, 4000-row predict.

- `skysim`: add YAML-driven RIME Jones corruptions via `--corruptions`. Terms are
  described with arbitrary labels, axes (`time` and/or `frequency`), diagonal or
  full 2x2 Jones matrices, and sinusoidal amplitudes/periods. Periods accept
  raw numbers (seconds/Hz) or `astropy`-compatible strings such as `"2min"` and
  `"2MHz"`. The per-baseline corruption is `V' = J_p V J_q^H`, with terms
  multiplied in the order listed. Full (non-diagonal) terms require a
  4-correlation MS. `type` selects the Jones form -- `scalar` (`g I`), `diagonal`
  (`diag(g_x, g_y)`, independent per-feed gains, needs at least 2 correlations)
  or `full` (dense 2x2, needs 4) -- and omitting it gives `diagonal`, falling
  back to `scalar` only on a 1-correlation MS. Leakage is never implied. The boolean
  `diagonal: true/false` is deprecated in favour of `type: scalar/full`; it
  warns and still works, and never meant the new `diagonal` form. Corruptions are applied to
  the model before thermal noise is added (`V' = J_p V J_q^H + n`), so `--sefd`
  noise is not gain-modulated. Phase references and the gain array size are taken
  once over the whole selection rather than per dask block, so a corruption is
  invariant under row and channel chunking; note the references are per field
  and per SPW. `skysim` therefore passes MS-wide references -- the earliest time,
  the lowest frequency across all SPWs, and the `ANTENNA` table's row count -- so
  separate `--field-id`/`--spw-id` runs over one MS give the same antenna the
  same gain. Gains are evaluated per row rather than as
  an `(nant, nrow, nchan)` cube that was then indexed down to two slices, so
  peak memory no longer scales with the size of the array: a 64-antenna,
  1024-channel MS needed ~9.8 GiB per block (~39 GiB for full Jones) at the
  default `--row-chunks`, which made `--corruptions` unusable on a real MS.
- `skysim`: the corruption time/frequency phase references now span every
  `SPECTRAL_WINDOW` dataset, not just the first, so an MS whose SPWs differ in
  channel count no longer references only part of its bandwidth. The deprecated
  `diagonal:` spelling now warns once per term when the spec is loaded rather
  than on every internal type resolution.
- `skysim`: a corruption `spec` entry that `gains.terms` does not list is no
  longer required to fit the MS, so one file can hold a library of terms and
  `terms` select among them; an unused `full` entry no longer aborts a
  scalar-only run on a 2-correlation MS. Structural validity (axes, period,
  amplitude, type declaration) is still required of every entry, listed or not.
- `skysim`: `diagonal` and `full` corruption terms now check
  `POLARIZATION.CORR_TYPE` and require a standard linear (`XX..YY`) or circular
  (`RR..LL`) ordering, as the primary-beam path already did; they map
  correlation index onto feed index by position, so a non-standard ordering
  silently assigned the wrong feed. `scalar` terms are unaffected.
- `skysim`: a `--corruptions` spec that would corrupt nothing is now an error
  rather than a silent no-op: an empty file, one with no top-level `gains` block
  (a misspelled key used to load as an empty spec), an empty `gains.terms` list,
  or a spec where every listed term has `amplitude: 0`. A single zero-amplitude
  term alongside a real one is still the identity and remains valid. A missing
  `label` or a misspelled term key now raises the same `RuntimeError` as the
  rest of the loader, naming the file and the term, instead of a bare
  `TypeError` from the dataclass.
- `skysim`: deprecate `--seed` in favour of `--seed-noise` (the same value gives
  the same noise realisation; a deprecation warning is emitted). Corruption
  terms draw from their own `--seed-gains`, so adding corruptions cannot change
  the noise realisation.
- Packaging: dropped the `[tool.uv.sources]` GitHub-archive pin for
  `stimela-ninja` and raised the floor to `>=0.1.0b7`, later `>=0.1.0` (now the
  floor of the optional `ninja` extra; see above). The pin originally
  existed for the CASA CI image's lack of a `git` binary, but it was also
  pinning an unreleased feature -- the `ParamMeta.abbreviation` fix
  (stimela-ninja#127) that the short CLI aliases (`-tel`, `-nt`, ...) need,
  which no PyPI release had. `0.1.0b7` ships that fix, so the dependency now
  resolves from the registry alone. The pin was leaking into downstream uv
  installs: any project that also named stimela-ninja by a different URL (even
  the same commit as `git+…@<sha>`) failed with a "conflicting URLs" error, and
  pip/uv diverged on the same requirements file. Downstream users can now pick
  their own stimela-ninja again.

### 3.0.2 -> 3.0.3

- Dependencies: cap `dask-ms` below 0.3. dask-ms 0.3.0 (November 2026) moves
  its table writes onto an alpha `arcae` release, and a fresh install that
  resolved it failed on the first `telsim` write with `ArrowInvalid: Number of
  data dimensions 2 does not match number of column dimensions 3`. No code
  changes. Released from the `maint/3.0.x` branch.

### 3.0.1 -> 3.0.2

- Dependencies: `fitstoolz` is now required at `>=0.1.0` (was `>=0.1.0b4`), and
  the `[tool.uv.sources]` GitHub-archive pin for it is dropped, so it resolves
  from the registry; the lock is reconciled with that release.

### 3.0.0 -> 3.0.1

- `skysim`: `--row-chunks` is now an upper bound rather than a fixed chunk size.
  A fixed size tied the task count to the length of the MS, so a short track
  produced fewer chunks than workers and left most of them idle (76608 rows at
  the 10000-row default is 8 chunks, pinning `--nworkers 32` to ~8 cores). The
  size is now reduced so each worker gets several chunks, floored at 256 rows.
  Measured on MeerKAT: 2.4x faster on a 5-min/10k-source predict (67.0s -> 28.0s,
  720% -> 2420% CPU), 1.1-1.4x on longer tracks. Chunk size is never increased,
  so memory per task cannot grow. Note that, as before, the thermal-noise
  realisation for a given `--seed` depends on the chunking, so a `--sefd` run
  reproduces a previous realisation only if `--row-chunks` is set explicitly.
- Fast image-domain a-term (primary-beam) correction for the FITS-image
  prediction path (`simms.skymodel.aterms`), in the spirit of WSClean's IDG and
  DDFacet's facet beams but with no spatial approximation: per-antenna beams are
  applied to the full image per baseline-type class, interpolated linearly in
  time on the parallactic-angle grid (algebraically identical to the exact
  per-component DFT kernels, asserted in the tests) and between adaptively
  chosen frequency knots (`--aterm-freq-tol`; `0` samples every channel). This
  replaces the PA-averaged single-antenna power beam as the default
  (`--fits-beam-mode aterm`); the legacy approximation remains available as
  `--fits-beam-mode average`, and is the automatic fallback for diagonal beams
  on a circular-correlation MS. `--beam-jones full` is now honoured on the
  FITS-image path. When the DFT backend wins the FITS cost model under a beam,
  the model is bridged to the exact per-component beam kernels instead of the
  approximate image beam.
- A-term review follow-ups: an image too large for the voltage-map cache now
  degrades to `--fits-beam-mode average` with a warning instead of raising
  `MemoryError` (the ceiling is still enforced for direct API callers, and its
  message names that escape); apparent-beam products are yielded one correlation
  at a time rather than materialised per pass, and memoised across a channel
  segment in diagonal mode; `attach_fits_aterm` and `component_sky_from_fits_dft`
  reject a circular-basis model rather than silently producing wrong cross-hands;
  the planned gridder-pass count is logged at DEBUG.
- gitingore poetry|uv.lock
- Port cabs to shinobi/dosho
- Fix `-pb` duplicate abbrevation. The `primary-beam` option retains it
  and `predict-backend` looses it
- `primary-beam` declares `ms` alongside `output` in its pystep outputs, so
  `tag-ms` (which mutates the MS in place) can be chained from in a recipe

