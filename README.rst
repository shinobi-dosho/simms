=====
simms
=====

|Pypi Version|
|Python Versions|  

End-to-end simulations of radio interferometer observations:

- ``simms telsim`` builds a Measurement Set from a telescope layout;
- ``simms skysim`` predicts model visibilities from a sky model (ASCII catalogue,
  FITS image or WSClean component list) into it, with primary beams, smearing,
  Jones corruptions and thermal noise;
- ``simms primary-beam`` exposes the beam operations on their own.

Installation
------------

.. code-block:: console

    $ pip install simms

Add the ``ninja`` extra (``pip install "simms[ninja]"``) to use the simms steps
in Stimela Ninja recipes or dosho workflows.

Quick start
-----------

.. code-block:: console

    $ simms telsim --telescope meerkat --direction "J2000,0h24m20s,-30d12m33s" \
        --startfreq 1.28GHz --dfreq 1MHz --nchan 16 obs.ms
    $ simms skysim --ascii-sky skymodel.txt --column DATA obs.ms

See the `documentation <https://simms.readthedocs.io/>`_ for the sky-model
formats, beams, corruptions and the full CLI reference.


Academic attribution
--------------------

Please acknowledge this project and its contributors when using the work
in research, and cite the associated publications and software release
where applicable. This is a scholarly request, not an additional licence
condition.
Citation information can be found in `CITATION.cff <https://github.com/shinobi-dosho/simms/blob/main/CITATION.cff>`_.


.. |Pypi Version| image:: https://img.shields.io/pypi/v/simms.svg
                :target: https://pypi.python.org/pypi/simms
                :alt:


.. |Python Versions| image:: https://img.shields.io/pypi/pyversions/simms.svg
                    :target: https://pypi.python.org/pypi/simms
                    :alt:

License
-------

Apache License 2.0 — see `LICENSE <https://github.com/shinobi-dosho/simms/blob/main/LICENSE>`_ and `NOTICE <https://github.com/shinobi-dosho/simms/blob/main/NOTICE>`_.
