"""Register tasks then delegate to mjlab's train CLI."""

from __future__ import annotations

from mjlab.scripts.train import main

import learning_fc_mjlab  # noqa: F401

if __name__ == "__main__":
    main()
