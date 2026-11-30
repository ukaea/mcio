"""Start the MCIO GUI: ``python -m mcio.gui [model.stp ...]``, the same as
``python -m mcio mcio_gui -i model.stp ...``."""

import sys

from .app import main

if __name__ == "__main__":
    sys.exit(main())
