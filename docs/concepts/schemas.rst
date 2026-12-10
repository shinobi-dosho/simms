.. _schemas:

Schemas
=======

The sky-model schema and the catalogue mappers are YAML files under
``src/simms/schemas/``. CLI options are not declared there: each subcommand's
options come from the typed signature of its application function (see
:doc:`../cli`).

What an ASCII sky model looks like
------------------------------------

The schema below lists the columns; a sky model file is a plain table of them,
one source per line, with a header line naming the columns it uses. The header
must start with ``#format:``. Only a position and a flux are required, so the
smallest valid file is two lines:

.. code-block:: text

    #format: name ra dec stokes_i
    src1 0h24m20s -30d12m33s 1.0

That is a 1 Jy point source, flat in frequency. Every other column is optional
-- adding some gives the source more structure. Here a point source and a
Gaussian, both with a spectral index:

.. code-block:: text

    #format: name ra dec stokes_i emaj emin pa cont_reffreq cont_coeff_1
    src1 0h24m20s -30d12m33s 1.0  null     null    null 1.4GHz -0.7
    src2 0h25m10s -30d08m00s 0.35 12arcsec 6arcsec 45   1.4GHz -0.9

Predict it with:

.. code-block:: console

    $ simms skysim --ascii-sky skymodel.txt --column DATA obs.ms

Three things to know when writing one:

- **Units go on the value, not in the header** -- ``0h24m20s``,
  ``-30d12m33s``, ``12arcsec``, ``1.4GHz``, or anything else ``astropy``
  parses. A bare number takes the column's ``units`` from the schema below
  (deg for ``ra``/``dec``/``emaj``, Jy for the Stokes columns, Hz for
  frequencies, seconds for the transient timings), so ``-30d12m33s`` and
  ``-30.209167`` are the same declination.
- **A catalogue is one table, so every row carries every column.** Rows that
  are not of a given type mark those cells ``null`` (or ``none``, ``nan``, in
  any case) -- as ``src1`` does for the Gaussian columns above. Such a cell
  behaves exactly as if the column were absent from the header for that row.
  With ``--ascii-delimiter ,`` an empty field does the same job.
- **A source type is claimed only when all of its columns are given** -- some
  but not all of the ``line_*`` or ``transient_*`` fields is an error, not
  silently a plain source.

See :doc:`skysim` for what each source type models. A catalogue whose columns
are named by another tool does not need converting by hand:
``--ascii-species bdsf_gaul|bdsf_srl|aegean|wsclean`` maps those names onto this
schema. For column names of your own, copy ``source_schema.yaml``, fill in the
``alias`` fields, and pass it to ``--source-schema``.

simms sky model schema
-----------------------

.. literalinclude:: ../../src/simms/schemas/source_schema.yaml
    :language: yaml


PyBDSF Gaussian-list schema mapper (GAUL)
------------------------------------------

.. literalinclude:: ../../src/simms/schemas/bdsf_gaul_source_mapper.yaml
    :language: yaml

PyBDSF source-list schema mapper (SRL)
---------------------------------------

.. literalinclude:: ../../src/simms/schemas/bdsf_srl_source_mapper.yaml
    :language: yaml

Aegean sky model schema mapper
-------------------------------

.. literalinclude:: ../../src/simms/schemas/aegean_source_mapper.yaml
    :language: yaml

WSClean sky model schema mapper
--------------------------------

.. literalinclude:: ../../src/simms/schemas/wsclean_source_mapper.yaml
    :language: yaml

Using a built-in mapper
-------------------------

To predict from a catalogue produced by PyBDSF or Aegean, or a WSClean
component table given a ``#format:`` header, without renaming columns, pass the
species name. (PyBDSF's native ASCII output is read as is; a native WSClean
component list is read with ``--wsclean-sky`` instead -- see below.)

.. code-block:: console

    $ simms skysim --ascii-sky pybdsf_gaul.txt --ascii-species bdsf_gaul \
        --column DATA obs.ms

    $ simms skysim --ascii-sky pybdsf_srl.txt --ascii-species bdsf_srl \
        --column DATA obs.ms

    $ simms skysim --ascii-sky aegean_catalogue.txt --ascii-species aegean \
        --column DATA obs.ms

    $ simms skysim --ascii-sky wsclean_catalogue.txt --ascii-species wsclean \
        --column DATA obs.ms

PyBDSF can write either a Gaussian list (``catalog_type='gaul'``) or a source
list (``catalog_type='srl'``). Both map the deconvolved sizes
``DC_Maj``/``DC_Min``/``DC_PA`` to simms's shape parameters -- the measured
``Maj``/``Min``/``PA`` include the restoring beam, which imaging the predicted
visibilities would then apply a second time. Both map ``Total_flux``,
``RA``/``DEC``, ``Source_id`` and, when present, ``Total_Q``/``Total_U``/
``Total_V`` and ``Spec_Indx``.

The PyBDSF mappers accept native ASCII catalogues, including their metadata
preamble and commented column header; extra measurement and error columns are
ignored. The reference frequency comes from the detection-image header.
``Spec_Indx`` is used as a power-law index; a nonzero index requires a finite,
positive reference frequency. Without an index, the spectrum is explicitly
flat. Gaussian axes are deconvolved FWHM in degrees, and each Gaussian retains
its integrated ``Total_flux``. Negative RA values wrap into [0, 360) degrees.

Ordinary Simms and custom-mapper tables retain the ``#format:`` header and
reject unknown columns. They split on whitespace by default; use
``--ascii-delimiter ,`` for comma-separated tables. The Aegean and WSClean
built-in mappers select column aliases for such tables; native WSClean files
can instead be read with ``--wsclean-sky``.

Writing a custom mapper
-------------------------

If your catalogue uses different column names, copy the whole of
``source_schema.yaml`` (shown above) and change the ``alias`` of each column you
want to rename. A schema file lists every field, under ``info:`` and
``parameters:``, so it has to be a full copy rather than just the entries you
change. To get a copy:

.. code-block:: console

    $ python -c "import shutil, simms; shutil.copy(f'{simms.SCHEMADIR}/source_schema.yaml', 'my_schema.yaml')"

For example, to read a file whose flux and major-axis columns are named
``flux`` and ``maj``, change these two entries under ``parameters:``:

.. code-block:: yaml

    stokes_i:
      info: Stokes I
      alias: flux
      units: Jy
      ptype: flux
      required: true
    emaj:
      info: Gaussian major-axis FWHM
      alias: maj
      units: deg
      ptype: angle

and run:

.. code-block:: console

    $ simms skysim --ascii-sky custom_catalogue.txt --source-schema my_schema.yaml \
        --column DATA obs.ms
