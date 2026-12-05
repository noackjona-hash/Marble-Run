import numpy as np
from PIL import Image
from raytracer import GlassRaytracer

rt = GlassRaytracer(540, 960)
ray_o = np.zeros((960, 540, 3), dtype=np.float32)
light = rt.normalize(np.array([-0.4, 0.85, -0.5], dtype=np.float32))

bumpers = [
    {
        "pos": np.array([0.0, -0.9, 4.5], dtype=np.float32),
        "half_extents": np.array([1.2, 0.2, 0.7], dtype=np.float32),
        "rot_T": np.eye(3, dtype=np.float32),
        "color": np.array([1.0, 0.15, 0.55], dtype=np.float32),
        "glow": 1.6,
    }
]

img = rt.trace_environment(ray_o, rt.dir_template, bumpers, light)
Image.fromarray((np.clip(img, 0.0, 1.0) ** (1.0 / 2.2) * 255).astype(np.uint8)).save("render.png")