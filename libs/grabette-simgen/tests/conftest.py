import os

# Headless offscreen rendering (gripette_sim.Simulation creates a Renderer eagerly).
# Must be set before mujoco is imported anywhere.
os.environ.setdefault("MUJOCO_GL", "egl")
