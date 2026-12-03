"""OpenArm Gripette model — paths to URDF, MuJoCo XML, and assets."""

from pathlib import Path

# Root of the model data
MODEL_DIR = Path(__file__).resolve().parent

# Right arm model
OPENARM_RIGHT_DIR = MODEL_DIR / "openarm_right"
OPENARM_RIGHT_URDF = OPENARM_RIGHT_DIR / "robot.urdf"
OPENARM_RIGHT_XML = OPENARM_RIGHT_DIR / "robot.xml"
OPENARM_RIGHT_SCENE = OPENARM_RIGHT_DIR / "scene.xml"
OPENARM_RIGHT_ASSETS = OPENARM_RIGHT_DIR / "assets"

# Left arm model (2026-12-03 export; not yet checked against the real left arm)
OPENARM_LEFT_DIR = MODEL_DIR / "openarm_left"
OPENARM_LEFT_URDF = OPENARM_LEFT_DIR / "robot.urdf"
OPENARM_LEFT_XML = OPENARM_LEFT_DIR / "robot.xml"
OPENARM_LEFT_SCENE = OPENARM_LEFT_DIR / "scene.xml"

# Bimanual model: both arms on the single shared base_link (= right U left)
OPENARM_BIMANUAL_DIR = MODEL_DIR / "openarm_bimanual"
OPENARM_BIMANUAL_URDF = OPENARM_BIMANUAL_DIR / "robot.urdf"
OPENARM_BIMANUAL_XML = OPENARM_BIMANUAL_DIR / "robot.xml"
OPENARM_BIMANUAL_SCENE = OPENARM_BIMANUAL_DIR / "scene.xml"
