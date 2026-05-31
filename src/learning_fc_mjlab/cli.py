"""Console entry points that ensure task registration before delegating to mjlab."""

from __future__ import annotations

from mjlab.scripts.play import main as play_main
from mjlab.scripts.train import main as train_main

import learning_fc_mjlab  # noqa: F401

__all__ = ["play_main", "train_main"]
