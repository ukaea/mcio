"""MCIO GUI: a desktop viewer for loading STEP models, decomposing them with MCIO and
checking the CSG produced.

The GUI only uses the public MCIO API (``Decomposer``, ``DecompositionSolid``,
``Model``, ``Cell`` and the surfaces' MCNP cards) and never changes the core logic.

Run with ``python -m mcio mcio_gui -i model.stp [other.stp ...] [-m materials.json]``. The extra
packages it needs are installed with ``pip install mcio[gui]``.

The modules are split so that everything except :mod:`mcio.gui.app`,
:mod:`mcio.gui.ribbon`, :mod:`mcio.gui.style` and :mod:`mcio.gui.views` works
without Qt:

- :mod:`mcio.gui.session` - the loaded model, its cache and decomposition results
- :mod:`mcio.gui.tree` - the CAD structure tree
- :mod:`mcio.gui.tessellate` - meshing of the solids for the 3D view
- :mod:`mcio.gui.csgeval` - point evaluation of MCIO CSG volumes
- :mod:`mcio.gui.slice` - rasterising a 2D slice of the CSG, with overlap checks
- :mod:`mcio.gui.labels` - placing cell and surface numbers on a slice
- :mod:`mcio.gui.worker` - the background process which loads and decomposes
"""

__version__ = "0.1.0"
