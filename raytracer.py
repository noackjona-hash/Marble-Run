import numpy as np


class GlassRaytracer:
    def __init__(self, width=540, height=960, fov=62.0):
        self.w = width
        self.h = height
        self.fov = fov
        self.aspect = width / height
        self.scale = np.tan(np.radians(fov * 0.5))
        xs = (2.0 * (np.arange(width) + 0.5) / width - 1.0) * self.aspect * self.scale
        ys = (1.0 - 2.0 * (np.arange(height) + 0.5) / height) * self.scale

        grid_x, grid_y = np.meshgrid(xs, ys)
        self.dir_template = np.stack([grid_x, grid_y, np.ones_like(grid_x)], axis=-1)
        self.dir_template /= np.linalg.norm(self.dir_template, axis=-1, keepdims=True)

    @staticmethod
    def normalize(v):
        norm = np.linalg.norm(v, axis=-1, keepdims=True)
        out = np.zeros_like(v, dtype=np.float32)
        return np.divide(v, norm, out=out, where=norm > 1e-8)

    def intersect_sphere(self, ray_o, ray_d, center, radius):
        oc = ray_o - center
        b = np.sum(oc * ray_d, axis=-1)
        c = np.sum(oc * oc, axis=-1) - radius * radius
        disc = b * b - c
        hit = disc > 0.0
        sqrt_disc = np.sqrt(np.maximum(disc, 0.0))
        t1 = -b - sqrt_disc
        t2 = -b + sqrt_disc
        t = np.where(t1 > 1e-4, t1, np.where(t2 > 1e-4, t2, np.inf))
        return np.where(hit, t, np.inf)

    def intersect_obb(self, ray_o, ray_d, box_center, box_half_extents, box_rot_T):
        local_o = (ray_o - box_center) @ box_rot_T.T
        local_d = ray_d @ box_rot_T.T

        inv_d = np.where(np.abs(local_d) > 1e-8, 1.0 / local_d, 1e8)
        t0 = (-box_half_extents - local_o) * inv_d
        t1 = (box_half_extents - local_o) * inv_d

        tmin = np.max(np.minimum(t0, t1), axis=-1)
        tmax = np.min(np.maximum(t0, t1), axis=-1)

        hit = tmax >= np.maximum(tmin, 1e-4)
        t = np.where(hit, np.where(tmin > 1e-4, tmin, tmax), np.inf)

        safe_t = np.where(hit, t, 0.0)
        hit_local = local_o + safe_t[..., None] * local_d

        eps = 1e-3
        norm_local = np.zeros_like(hit_local)
        for axis in range(3):
            he = box_half_extents[axis]
            norm_local[..., axis] = np.where(
                np.abs(hit_local[..., axis] - he) < eps,
                1.0,
                np.where(np.abs(hit_local[..., axis] + he) < eps, -1.0, 0.0),
            )

        norm_local = self.normalize(norm_local)
        norm_world = norm_local @ box_rot_T
        return t, norm_world

    def refract_and_reflect(self, ray_d, normal, ior=1.52):
        cos_i = -np.sum(ray_d * normal, axis=-1, keepdims=True)
        entering = cos_i > 0.0

        n = np.where(entering, normal, -normal)
        eta = np.where(entering, 1.0 / ior, ior)
        cos_i = np.abs(cos_i)

        r0 = ((1.0 - ior) / (1.0 + ior)) ** 2
        fresnel = r0 + (1.0 - r0) * ((1.0 - cos_i) ** 5)

        refl_d = self.normalize(ray_d + 2.0 * cos_i * n)
        k = 1.0 - eta * eta * (1.0 - cos_i * cos_i)
        tir = k < 0.0

        refr_d = self.normalize(
            eta * ray_d + (eta * cos_i - np.sqrt(np.maximum(k, 0.0))) * n
        )
        refr_d = np.where(tir, refl_d, refr_d)
        fresnel = np.where(tir, 1.0, fresnel)

        return refl_d, refr_d, fresnel[..., 0], entering[..., 0]

    def trace_environment(self, ray_o, ray_d, bumpers, light_dir):
        shape = ray_d.shape[:-1]
        best_t = np.full(shape, np.inf, dtype=np.float32)
        best_n = np.zeros_like(ray_d)
        best_albedo = np.zeros_like(ray_d)
        best_emissive = np.zeros_like(ray_d)

        for b in bumpers:
            t_box, n_box = self.intersect_obb(
                ray_o, ray_d, b["pos"], b["half_extents"], b["rot_T"]
            )

            mask = t_box < best_t
            best_t = np.where(mask, t_box, best_t)
            best_n = np.where(mask[..., None], n_box, best_n)
            best_albedo = np.where(mask[..., None], b["color"] * 0.35, best_albedo)
            best_emissive = np.where(
                mask[..., None], b["color"] * b["glow"], best_emissive
            )

        hit_any = np.isfinite(best_t)
        diff = np.maximum(np.sum(best_n * light_dir, axis=-1, keepdims=True), 0.12)
        half_vec = self.normalize(light_dir - ray_d)
        spec = np.maximum(np.sum(best_n * half_vec, axis=-1, keepdims=True), 0.0) ** 32

        obj_color = best_albedo * diff + spec * 0.4 + best_emissive

        sky_t = np.clip(ray_d[..., 1] * 0.5 + 0.5, 0.0, 1.0)[..., None]
        bg_top = np.array([0.04, 0.02, 0.10], dtype=np.float32)
        bg_bot = np.array([0.14, 0.03, 0.18], dtype=np.float32)
        bg_color = bg_bot * (1.0 - sky_t) + bg_top * sky_t

        grid_mask = ray_d[..., 2] > 0.1

        t_bg = np.where(grid_mask, 14.0 / np.maximum(ray_d[..., 2], 0.1), 0.0)
        bg_pos = ray_o + t_bg[..., None] * ray_d
        gx = np.abs((bg_pos[..., 0] % 2.0) - 1.0) > 0.96
        gy = np.abs((bg_pos[..., 1] % 2.0) - 1.0) > 0.96
        grid_line = (gx | gy) & grid_mask
        bg_color = np.where(
            grid_line[..., None], bg_color + np.array([0.15, 0.05, 0.25]), bg_color
        )

        return np.where(hit_any[..., None], obj_color, bg_color)

    def apply_bloom(self, img_float, threshold=0.85, intensity=0.55):
        bright = np.maximum(img_float - threshold, 0.0)
        blur = bright.copy()
        for _ in range(3):
            pad_x = np.pad(blur, ((0, 0), (4, 4), (0, 0)), mode="edge")
            blur = (
                pad_x[:, :-8]
                + pad_x[:, 2:-6]
                + pad_x[:, 4:-4]
                + pad_x[:, 6:-2]
                + pad_x[:, 8:]
            ) / 5.0

        return img_float + blur * intensity

    def render_frame(
        self, cam_pos, ball_pos, ball_radius, ball_tint, bumpers, trail_points
    ):
        ray_o = np.broadcast_to(cam_pos, (self.h, self.w, 3)).copy()
        ray_d = self.dir_template.copy()
        light_dir = self.normalize(np.array([-0.4, 0.85, -0.5], dtype=np.float32))

        t_ball = self.intersect_sphere(ray_o, ray_d, ball_pos, ball_radius)
        hit_ball = np.isfinite(t_ball)
        env_color = self.trace_environment(ray_o, ray_d, bumpers, light_dir)

        if np.any(hit_ball):
            idx = np.where(hit_ball)
            p_in = ray_o[idx] + t_ball[idx][..., None] * ray_d[idx]
            n_in = self.normalize(p_in - ball_pos)

            refl_d, refr_in_d, fresnel_in, _ = self.refract_and_reflect(
                ray_d[idx], n_in, ior=1.52
            )

            p_in_offset = p_in + refr_in_d * 1e-3
            t_inside = self.intersect_sphere(
                p_in_offset, refr_in_d, ball_pos, ball_radius
            )

            p_out = p_in_offset + t_inside[..., None] * refr_in_d
            n_out = self.normalize(p_out - ball_pos)

            _, refr_out_d, _, _ = self.refract_and_reflect(
                refr_in_d, n_out, ior=1.52
            )

            col_refl = self.trace_environment(
                p_in + n_in * 1e-3, refl_d, bumpers, light_dir
            )

            col_refr = self.trace_environment(
                p_out + n_out * 1e-3, refr_out_d, bumpers, light_dir
            )

            absorption = np.exp(-t_inside[..., None] * (1.0 - ball_tint) * 1.4)
            col_refr = col_refr * absorption

            half_vec = self.normalize(light_dir - ray_d[idx])
            glint = (
                np.maximum(np.sum(n_in * half_vec, axis=-1, keepdims=True), 0.0) ** 90
            ) * 1.8

            f = fresnel_in[..., None]
            glass_color = col_refl * f + col_refr * (1.0 - f) + glint
            env_color[idx] = glass_color

        for i, tp in enumerate(trail_points):
            alpha = (i + 1) / max(len(trail_points), 1)
            r_trail = ball_radius * 0.45 * alpha
            t_tr = self.intersect_sphere(ray_o, ray_d, tp, r_trail)
            mask_tr = np.isfinite(t_tr) & (~hit_ball)
            env_color[mask_tr] += ball_tint * (0.35 * alpha)

        hdr = self.apply_bloom(env_color)
        mapped = (hdr * (2.51 * hdr + 0.03)) / (hdr * (2.43 * hdr + 0.59) + 0.14)
        srgb = np.power(np.clip(mapped, 0.0, 1.0), 1.0 / 2.2)
        return (srgb * 255).astype(np.uint8)