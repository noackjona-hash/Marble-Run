import numpy as np
from PIL import Image
from raytracer import GlassRaytracer
import time

duration = time.time()

#ruft den Raytracer auf
rt = GlassRaytracer(540, 960)
ray_o = np.zeros((960, 540, 3), dtype=np.float32)
t = rt.intersect_sphere(ray_o, rt.dir_template, np.array([0.0, 0.0, 5.0], dtype=np.float32), 1.2)
img = np.where(np.isfinite(t)[..., None], 255, 15).astype(np.uint8)
Image.fromarray(np.repeat(img, 3, axis=-1)).save('render.png')

#Zeitmessung Ausgabe
print((time.time() - duration) * 1e3, "ms")

print('Gespeichert: render.png')