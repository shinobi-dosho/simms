# simms -- agent notes

`simms` is a radio-interferometry simulator: `telsim` builds a Measurement Set from a
telescope layout, `skysim` predicts model visibilities into it, and `primary-beam` exposes
the beam machinery on its own. Read first:

- [`CONTRIBUTING.md`](CONTRIBUTING.md): scope, setup, commands, test conventions,
  lint and the pre-commit hook, docs build, PR process.
- [`docs/concepts/ms-conventions.rst`](docs/concepts/ms-conventions.rst): the MS
  conventions. Load-bearing and easy to get wrong; read before touching MS I/O.
- [`docs/concepts/skysim.rst`](docs/concepts/skysim.rst) (smearing, corruptions, pointing
  errors) and [`docs/concepts/beams.rst`](docs/concepts/beams.rst) (beam models, katbeam
  attribution, WSClean IDG screens). Implementation invariants behind them are in the
  module docstrings and comments (`skymodel/smearing.py`, `fits_skies.py`, `beams.py`,
  `corruptions.py`, `apps/skysim.py`); read those before changing that code.

Read the [organisation-wide agent conventions](https://github.com/shinobi-dosho/.github/blob/main/AGENTS.md)
before starting work. It covers worktree isolation, cross-repository references,
context management, verification and attribution. Explicit repository-specific
rules here take precedence.

## Core rule: never infer MS metadata

Each piece of metadata has one authoritative source. Read it and fail clearly if it is
absent; never guess it from something else (e.g. the telescope label from
`DISH_DIAMETER`). The beam is centred on `POINTING.DIRECTION`, not `FIELD.PHASE_DIR`; use
`simms.skymodel.beams.read_pointing_centre`.

## Finding code and tests

The CLI entry point is `simms.apps.main:cli`; `schema.py` derives CLI options
from typed function signatures. Preserve the katbeam NOTICE alongside the
vendored beam tables. Tests use `tests.InitTest` for temporary files.

## Conventions

- **Commands.** Use `uv` for everything; never call `python`/`pytest`/`ruff` directly.
  These differ from the org baseline: tests are `uv run --group tests python -m pytest`,
  lint is `uv run --group ruff ruff check src tests`, and the CLI is `uv run simms ...`.
- **Dependency comparisons.** Apply the organisation remote-baseline rule.
  Compare the release tag pinned in `uv.lock` with the freshly fetched
  `origin/main` of the dependency and record the resolved commit SHA.
- **PR bodies.** `gh pr edit --body` can fail on this repo with a Projects-classic GraphQL
  error. Use `gh api -X PATCH repos/shinobi-dosho/simms/pulls/<n> -F body=@file` instead
  (capital `-F`; lowercase `-f` sets the body to the literal string `@file`).
