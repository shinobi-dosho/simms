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
- [Organisation conventions](https://github.com/shinobi-dosho/.github/blob/main/AGENTS.md).
  This file wins where they disagree.

## Core rule: never infer MS metadata

Each piece of metadata has one authoritative source. Read it and fail clearly if it is
absent; never guess it from something else (e.g. the telescope label from
`DISH_DIAMETER`). The beam is centred on `POINTING.DIRECTION`, not `FIELD.PHASE_DIR`; use
`simms.skymodel.beams.read_pointing_centre`.

## Repo layout

```
src/simms/            # src layout: the package is not at the repo root
  apps/               # main.py: the `simms` CLI (simms.apps.main:cli); one module per
                      # subcommand (telsim, skysim, primary_beam); schema.py derives
                      # the CLI options from the typed function signatures
  telescope/          # MS generation (generate_ms.py) and bundled layouts/
  skymodel/           # sky models, prediction kernels, beams, smearing, corruptions, a-terms
    beam_data/        # beam tables; MKAT-AA-* vendored from katbeam -- keep its NOTICE
  schemas/            # sky-model schema and catalogue-mapper YAML
tests/                # *_tests.py; temp files via tests.InitTest
docs/                 # Sphinx; concepts/ holds the behaviour pages
```

## Conventions

- **Commands.** Use `uv` for everything; never call `python`/`pytest`/`ruff` directly.
  These differ from the org baseline: tests are `uv run --group tests python -m pytest`,
  lint is `uv run --group ruff ruff check src tests`, and the CLI is `uv run simms ...`.
- **Dependency source.** Never read a sibling checkout (`stimela-ninja`, `dosho`, `scabha`,
  `fitstoolz`, `msutils`, ...) as the source of truth: it may hold uncommitted work, a
  feature branch or a detached HEAD. Clone it fresh into a scratch directory and read
  that, e.g. `git clone -q git@github.com:shinobi-dosho/stimela-ninja.git <scratch>/ninja-src`.
  Reading a local clone's `git remote -v` is fine. To see what changed against what is
  installed here, diff the fresh clone from the release tag `uv.lock` pins to
  `origin/main`, never against a local checkout.
- **PR bodies.** `gh pr edit --body` can fail on this repo with a Projects-classic GraphQL
  error. Use `gh api -X PATCH repos/shinobi-dosho/simms/pulls/<n> -F body=@file` instead
  (capital `-F`; lowercase `-f` sets the body to the literal string `@file`).
- **Attribution.** Commits end with `Assisted-by: <LLM> <MODEL>` (e.g.
  `Assisted-by: Claude Opus 5`), replacing any default `Co-authored-by:` trailer for the
  assistant. PR descriptions carry no trailer, badge or "Generated with" line.
