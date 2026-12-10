from __future__ import annotations

from types import SimpleNamespace
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, Field

from simms import BIN
from simms.apps.schema import inputs_from_signature, optional_step
from simms.utilities import set_dask_workers


class PrimaryBeamOutputs(BaseModel):
    """Passthrough paths of the primary-beam operation, so it can be wired into a
    shinobi Recipe or dosho: `to-fits`/`apply`/`correct` write `output` (beam FITS
    or beamed sky model), while `tag-ms` mutates `ms` in place and echoes it back --
    the only handle a dependent step has to chain onto the tagged MS.

    `output` is the path the run *resolved*, not the `--output` it was given: the modes
    default the filename when `--output` is omitted, so echoing the raw option back would
    hand a dependent step `None` in exactly that case. For `--fits-format cattery`, which
    writes eight files, `output` is the bare prefix -- what `from_cattery` and DDFacet's
    `--Beam-FITSFile` consume, so it round-trips into a later `--beam-pattern`.
    `files` lists every file written (empty for `tag-ms`, which writes none)."""

    ms: str | list[str] | None = None
    output: str | None = None
    files: list[str] = []


def _require(opts, field):
    if not getattr(opts, field, None):
        raise RuntimeError(f"--{field.replace('_', '-')} is required for mode {opts.mode!r}.")


def _as_list(value):
    """Keep scalar recipe inputs compatible when a CLI option becomes repeatable."""
    if value is None or isinstance(value, list | tuple):
        return value
    return [value]


def _reported_ms(value):
    """Preserve the old scalar output for one MS and report every MS for a mosaic."""
    if not value:
        return None
    if isinstance(value, str):
        return value
    values = list(value)
    return values[0] if len(values) == 1 else values


def runit(opts) -> PrimaryBeamOutputs:
    """Run one primary-beam mode and report the paths it actually wrote."""
    from simms.skymodel import pb_ops

    # Keep programmatic callers that construct the pre-mosaic SimpleNamespace working.
    if not hasattr(opts, "pointing_centre"):
        opts.pointing_centre = None
    if not hasattr(opts, "mosaic_weight"):
        opts.mosaic_weight = None

    # pb_ops builds and computes dask graphs, so --nworkers has to reach the scheduler the
    # same way skysim sets it; without this the option was accepted and silently ignored.
    set_dask_workers(opts.nworkers)

    mode = opts.mode
    if mode == "to-fits":
        _require(opts, "beam_pattern")
        output, files = pb_ops.to_fits(opts)
        return PrimaryBeamOutputs(ms=_reported_ms(opts.ms), output=output, files=files)
    elif mode == "tag-ms":
        _require(opts, "ms")
        pb_ops.tag_ms(opts)
        # tag-ms edits ANTENNA in place and writes no new file, so the echoed MS is the handle.
        return PrimaryBeamOutputs(ms=_reported_ms(opts.ms), output=None, files=[])
    elif mode in ("apply", "correct"):
        _require(opts, "ms")
        _require(opts, "beam_pattern")
        if sum(bool(x) for x in (opts.fits_sky, opts.ascii_sky)) != 1:
            raise RuntimeError("apply/correct needs exactly one of --fits-sky or --ascii-sky.")
        invert = mode == "correct"
        run = pb_ops.apply_correct_image if opts.fits_sky else pb_ops.apply_correct_ascii
        output = run(opts, invert)
        return PrimaryBeamOutputs(ms=_reported_ms(opts.ms), output=output, files=[output])
    else:
        raise RuntimeError(f"Unknown primary-beam mode {mode!r}.")


def primary_beam_impl(
    mode: Literal["to-fits", "tag-ms", "apply", "correct"] = Field(..., description="Operation to perform."),
    beam_pattern: str | None = Field(
        None,
        description="Beam model: a cosine-taper CSV path, a built-in name, a band shorthand (L/UHF), or a FITS cube.",
        json_schema_extra={"param_meta": {"abbreviation": "bp"}},
    ),
    beam_band: Literal["UHF", "L"] = Field(
        "L", description="Default band for a built-in beam when beam-pattern omits one."
    ),
    beam_pa_step: float = Field(
        1.0,
        gt=0,
        description="Parallactic-angle sampling step (degrees) for the time-averaged beam or WSClean a-term export.",
    ),
    fits_format: Literal["simms", "cattery", "wsclean"] = Field(
        "simms",
        description="to-fits output layout: simms's own single-file 4-plane HH/VV cube, or "
        "the Cattery/DDFacet 8-file per-Jones-element schema (--Beam-Model FITS), or a WSClean IDG "
        "diagonal a-term cube and parset (requires one --ms).",
        json_schema_extra={"param_meta": {"abbreviation": "ff"}},
    ),
    pol_basis: Literal["linear", "circular"] = Field(
        "linear",
        description="Correlation basis for the cattery fits-format output (xx/xy/yx/yy vs "
        "rr/rl/lr/ll); must match the target MS's feed basis. WSClean export requires linear feeds.",
        json_schema_extra={"param_meta": {"abbreviation": "pol"}},
    ),
    beam_l_axis: Literal["-X", "X"] = Field(
        "-X",
        description="Sign convention for the cattery fits-format L axis, matching DDFacet's "
        "--Beam-FITSLAxis (pass the same value to both).",
        json_schema_extra={"param_meta": {"abbreviation": "bla"}},
    ),
    beam_m_axis: Literal["Y", "-Y"] = Field(
        "Y",
        description="Sign convention for the cattery fits-format M axis, matching DDFacet's "
        "--Beam-FITSMAxis (pass the same value to both).",
        json_schema_extra={"param_meta": {"abbreviation": "bma"}},
    ),
    ms: Annotated[list[str] | None, BeforeValidator(_as_list)] = Field(
        None,
        description="Measurement set supplying time/PA range, array position, frequencies and pointing centre. "
        "Required for tag-ms/apply/correct and WSClean to-fits; repeat for every pointing in a mosaic (apply/correct).",
    ),
    pointing_centre: Annotated[list[str] | None, BeforeValidator(_as_list)] = Field(
        None,
        description="Explicit mosaic pointing centre as 'frame,ra,dec' or 'ra,dec'; repeat for each pointing. "
        "The two-part form defaults to J2000. Requires one --ms whose time, location, mount and frequencies are "
        "reused for every centre (apply/correct).",
        json_schema_extra={"param_meta": {"abbreviation": "pc"}},
    ),
    mosaic_weight: Annotated[list[str | float] | None, BeforeValidator(_as_list)] = Field(
        None,
        description="Relative inverse-variance/imaging weight for each mosaic pointing; repeat in the same order "
        "as --ms or --pointing-centre. Defaults to equal weights.",
        json_schema_extra={"param_meta": {"abbreviation": "mw"}},
    ),
    fits_sky: str | None = Field(
        None,
        description="Input FITS image sky model (apply/correct).",
        json_schema_extra={"param_meta": {"abbreviation": "fits"}},
    ),
    ascii_sky: str | None = Field(
        None,
        description="Input ASCII component sky model (apply/correct).",
        json_schema_extra={"param_meta": {"abbreviation": "ascii"}},
    ),
    ascii_delimiter: str | None = Field(
        None,
        description="Delimiter used in the ascii-sky file. Defaults to whitespace.",
        json_schema_extra={"param_meta": {"abbreviation": "ad"}},
    ),
    source_schema: str | None = Field(
        None,
        description="Custom source schema (YAML) mapping the ascii-sky columns to the fields simms expects.",
    ),
    output: str | None = Field(
        None,
        description="Output path - FITS beam (to-fits, or filename prefix when --fits-format cattery) "
        "or beamed/corrected sky model (apply/correct). WSClean to-fits also writes an adjacent .parset.",
        json_schema_extra={"param_meta": {"abbreviation": "o"}},
    ),
    telescope_name_column: str = Field(
        "TELESCOPE_NAME",
        description="ANTENNA-table column holding the per-antenna telescope/type label (tag-ms).",
        json_schema_extra={"param_meta": {"abbreviation": "tnc"}},
    ),
    label: str | None = Field(None, description="Single telescope-name label applied to all antennas (tag-ms)."),
    label_map: str | None = Field(None, description="YAML mapping antenna NAME -> telescope-name label (tag-ms)."),
    from_layout: str | None = Field(
        None,
        description="simms layout whose per-antenna telescope_name is matched to the MS antenna names (tag-ms).",
    ),
    pb_cutoff: float = Field(0.1, description="In correct mode, blank (NaN) where the beam is below this level."),
    field_id: int = Field(
        0,
        ge=0,
        description="FIELD_ID whose pointing and time span define the beam (apply/correct or WSClean to-fits).",
        json_schema_extra={"param_meta": {"abbreviation": "fi"}},
    ),
    spw_id: int = Field(
        0,
        ge=0,
        description="Spectral-window selection (DATA_DESC_ID) defining beam frequencies "
        "(apply/correct or WSClean to-fits).",
    ),
    pixel_size: str = Field("1arcmin", description="Angular pixel size for the to-fits grid, e.g. '1arcmin'."),
    npix: int = Field(256, description="Number of pixels per side for the to-fits grid."),
    start_freq: str | None = Field(
        None,
        description="Start frequency of the to-fits cube, e.g. '856MHz'. Defaults to the beam's first frequency "
        "(selected MS channels for WSClean).",
        json_schema_extra={"param_meta": {"abbreviation": "sf"}},
    ),
    chan_width: str | None = Field(
        None,
        description="Channel width of the to-fits cube, e.g. '10MHz'. "
        "Defaults to spanning the beam range across nchan (selected MS range for WSClean).",
        json_schema_extra={"param_meta": {"abbreviation": "cw"}},
    ),
    nchan: int | None = Field(
        None,
        description="Number of output channels in the to-fits cube. Defaults to the beam's channel count "
        "(selected MS channels for WSClean).",
        json_schema_extra={"param_meta": {"abbreviation": "nc"}},
    ),
    nworkers: int = Field(4, description="Number of worker threads."),
    log_level: str = Field("INFO", description="Logging verbosity."),
) -> PrimaryBeamOutputs:
    opts = SimpleNamespace(**locals())
    return runit(opts)


inputs_model = inputs_from_signature(primary_beam_impl)
INFO = "Primary-beam utilities (build/tag/apply/correct); no visibility simulation."


def __getattr__(name):
    if name == "primary_beam":
        step = optional_step(primary_beam_impl, name=BIN.primary_beam, info=INFO)
        globals()[name] = step
        return step
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
