"""Object entity config."""

from __future__ import annotations

import mujoco
from mjlab.entity import EntityCfg

from .constants import OBJECT_HALF_HEIGHT, OBJECT_MASS

_OBJECT_XML = f"""
<mujoco model="lfc_object">
  <worldbody>
    <body name="object_body" pos="0 0 0.05">
      <freejoint name="object_joint"/>
      <inertial mass="{OBJECT_MASS}" pos="0 0 0" diaginertia="0.0001 0.00025 0.00017"/>
      <geom
        name="object_geom"
        type="cylinder"
        size="0.02 {OBJECT_HALF_HEIGHT}"
        priority="1"
        solref="{0.02} {1.0}"
        solimp="{0.0} {0.99} {0.01} {0.5} {2.0}"
        rgba="0.85 0.55 0.30 1.0"
      />
    </body>
  </worldbody>
</mujoco>
"""


def object_spec() -> mujoco.MjSpec:
    """Return the object MJCF spec."""
    return mujoco.MjSpec.from_string(_OBJECT_XML)


def build_object_cfg() -> EntityCfg:
    """Build the free object entity."""
    return EntityCfg(spec_fn=object_spec)
