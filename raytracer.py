import numpy as np



class GlassRaytracer:
    def __init__(self, width = 540, height = 960, fov =62.0):
        self.w = width
        self.h = height
        self.fov = fov
        self.aspect = width / height
        self.scale = np.tan(np.radians(fov*0.5))
        xs = (2.0 * (np.arange(width)+0.5)/width - 1.0)* self.aspect * self.scale
        ys = (1.0 -2.0*(np.arange(height)+0.5)/height)*self.scale

        grid_x, grid_y = np.meshgrid(xs, ys)
        self.dir_template = np.stack([grid_x, grid_y, np.ones_like(grid_x)], axis = -1)
        self.dir_template /= np.linalg.norm(self.dir_template,axis=-1,keepdims=True)

    @staticmethod
    def normalize(v):
        norm = np.linalg.norm(v, axis = -1, keepdims=True)
        return np.where(norm>1e-8,v/norm,v)

    def intersect_sphere(self, ray_o,ray_d,center,radius):
        oc = ray_o - center
        b = np.sum(oc *ray_d,axis=-1)
        c = np.sum(oc*oc, axis=-1)-radius*radius
        disc = b*b-c
        hit = disc > 0.0
        sqrt_disc = np.sqrt(np.maximum(disc,0.0))
        t1= -b - sqrt_disc
        t2= -b + sqrt_disc
        t=np.where(t1>1e-4,t1,np.where(t2>1e-4,t2,np.inf))
        return np.where(hit,2,np.inf)
    

        