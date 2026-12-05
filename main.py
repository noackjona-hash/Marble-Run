import numpy as np
from PIL import Image
from raytracer import GlassRaytracer

rt = GlassRaytracer(540, 960)

ray_o =np.zeros((960,540,3),dtype=np.float32)
ray_d = rt.dir_template
c= np.array([0.0,0.0,4.2], dtype=np.float32)
r = 1.15
tint = np.array([0.25,0.85,1.0],dtype=np.float32)
light = rt.normalize(np.array([-0.4,0.85,-0.5],dtype=np.float32))

def bg(rd):
    gx=np.floor(rd[...,0]/np.maximum(rd[...,2],0.1)*4.0)
    gy=np.floor(rd[...,1]/np.maximum(rd[...,2],0.1)*4.0)
    checker= ((gx+gy)%2)==0
    return np.where(
        checker[..., None],
        np.array([0.9,0.15,0.55],dtype=np.float32),
        np.array([0.06,0.04,0.16],dtype=np.float32)
    )

img = bg(ray_d)
t = rt.intersect_sphere(ray_o, ray_d,c,r)
idx = np.where(np.isfinite(t))

p_in = ray_o[idx] + t[idx][..., None] * ray_d[idx]
n_in = rt.normalize(p_in - c)
refl_d, refr_in, f, _ = rt.refract_and_reflect(ray_d[idx], n_in, 1.52)

p_off = p_in + refr_in * 1e-3
t_in = rt.intersect_sphere(p_off, refr_in, c, r)
p_out = p_off + t_in[..., None] * refr_in
n_out = rt.normalize(p_out - c)
_, refr_out, _, _ = rt.refract_and_reflect(refr_in, n_out, 1.52)

half_vec = rt.normalize(light - ray_d[idx])
glint = (np.maximum(np.sum(n_in * half_vec, axis=-1, keepdims=True), 0.0) ** 90) * 1.8

img[idx] = (
    bg(refl_d) * f[..., None]
    + bg(refr_out) * np.exp(-t_in[..., None] * (1.0 - tint) * 1.4) * (1.0 - f[..., None])
    + glint
)

srgb = (np.clip(img, 0.0, 1.0) ** (1.0 / 2.2) * 255).astype(np.uint8)
Image.fromarray(srgb).save("render.png")