import os

import pytest

# Headless offscreen rendering (gripette_sim.Simulation creates a Renderer eagerly).
# Must be set before mujoco is imported anywhere.
os.environ.setdefault("MUJOCO_GL", "egl")


def pytest_configure(config):
    config.addinivalue_line(
        "markers", "needs_library: needs the CC0 texture library on disk (`simgen library fetch`)")


def pytest_collection_modifyitems(config, items):
    """Skip the `needs_library` tests when the texture library is missing or altered (#27).
    `load_library` checks every manifest item's sha256, as generation does."""
    marked = [it for it in items if it.get_closest_marker("needs_library")]
    if not marked:
        return
    from grabette_simgen.texture_library import library_dir, load_library
    try:
        load_library(str(library_dir()))
    except ValueError as e:
        skip = pytest.mark.skip(reason=f"no texture library: {e}")
        for it in marked:
            it.add_marker(skip)
