import numpy as np
from PIL import Image
from raytracer import GlassRaytracer

rt = GlassRaytracer(540, 960)
bumpers = [
    {
        "pos": np.array([0.0, -0.8, 0.0], dtype=np.float32),
        "half_extents": np.array([1.2, 0.2, 0.7], dtype=np.float32),
        "rot_T": np.eye(3, dtype=np.float32),
        "color": np.array([1.0, 0.15, 0.55], dtype=np.float32),
        "glow": 2.0,
    }
]
trail = [np.array([-0.5, 0.9, 0.0], dtype=np.float32), np.array([-0.25, 0.65, 0.0], dtype=np.float32)]

img = rt.render_frame(
    np.array([0.0, 0.0, -6.5], dtype=np.float32),
    np.array([0.0, 0.4, 0.0], dtype=np.float32),
    0.65,
    np.array([0.25, 0.85, 1.0], dtype=np.float32),
    bumpers,
    trail,
)
Image.fromarray(img).save("render.png")