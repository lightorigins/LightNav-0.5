"""VLN-CE registry extensions for habitat-lab (dataset ``VLN-CE-v1``, the VLN-CE measures and the
collision-reporting ``velocity_control`` action).

Importing this package registers everything with habitat's global registry; do so before
constructing ``habitat.Env``.
"""

from . import vlnce_actions, vlnce_dataset, vlnce_measures  # noqa: F401
