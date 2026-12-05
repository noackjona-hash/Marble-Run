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

    def intersect_obb(self,ray_o,ray_d,box_center,box_half_extends, box_rot_T):
        local_o = (ray_o-box_center) @box_rot_T.T
        local_d = ray_d@box_rot_T.T

        inv_d = np.where(np.abs(local_d)> 1e-8,1.0/local_d, 1e8)
        t0=(-box_half_extends - local_o)*inv_d
        t1=(box_half_extends - local_o)*inv_d

        tmin = np.max(np.minimum(t0,t1),axis=-1)
        tmax = np.max(np.maximum(t0,t1),axis=-1)


        hit = tmax>=np.maximum(tmin,1e-4)
        t = np.where(hit, np.where(tmin>1e-4,tmin,tmax),np.inf)

        hit_local = local_o + t[...,None]*local_d
        eps = 1e-3
        norm_local = np.zeros_like(hit_local)
        for axis in range(3):
            he=box_half_extends[axis]
            norm_local=np.where(
                np.abs(hit_local[..., axis]-he)<eps,
                1.0,
                np.where(np.abs(hit_local[...,axis]+he)<eps,-1.0,0.0),
            )
        norm_local = self.normalize(norm_local)
        norm_world = norm_local@box_rot_T
        return t, norm_world

    def refract_and_reflect(self, ray_d,normal, ior=1.52):
        cos_i = -np.sum(ray_d*normal, axis =-1,keepdims=True)
        entering = cos_i > 0.0

        n = np.where(entering,normal,-normal)
        eta = np.where(entering,1.0/ior,ior)
        cos_i = np.abs(cos_i)

        r0 = ((1.0-ior)/(1.0+ior))**2
        fresnel = r0 +(1.0-r0)*((1.0-cos_i)**5)

        refl_d = self.normalize(ray_d +2.0 * cos_i * n)
        k=1.0-eta*eta*(1.0-cos_i*cos_i)
        tir = k < 0.0
        retr_d = self.normalize(eta*ray_d+(eta*cos_i-np.sqrt(np.maximum(k,0.0)))*n)
        refl_d = np.where(tir,refl_d,refl_d)
        fresnel = np.where(tir,1.0,fresnel)

        return refl_d, refl_d,fresnel[...,0],entering[...,0]

        