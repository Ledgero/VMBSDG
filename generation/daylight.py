"""World-space procedural surfaces and a reusable directional shadow map."""

import math

import numpy as np
from numba import njit

from .mesh_render import _draw


@njit
def _shadow_map(vertices, k, resolution):
    depth = np.zeros((resolution, resolution), dtype=np.float32)
    rgb = np.empty((resolution, resolution, 3), dtype=np.uint8)
    owners = np.empty((resolution, resolution), dtype=np.int32)
    color = np.zeros(3, dtype=np.uint8)
    for i in range(len(vertices)):
        _draw(vertices[i], color, k, rgb, depth, np.inf, owners, i, True)
    return depth


def prepare_daylight(triangles, resolution=1536):
    sun = np.array([-0.47, -0.40, .78])
    sun /= np.linalg.norm(sun)
    right = np.cross(sun, [0., 0., 1.])
    right /= np.linalg.norm(right)
    basis = np.stack([right, np.cross(sun, right), -sun])
    local = triangles @ basis.T
    lower, upper = local.reshape(-1, 3).min(axis=0), local.reshape(-1, 3).max(axis=0)
    local[:, :, 2] -= lower[2] - 1
    scale = (resolution - 4) / max(upper[:2] - lower[:2])
    k = np.array([[scale, 0, 2-scale*lower[0]], [0, scale, 2-scale*lower[1]], [0, 0, 1]])
    shadow = _shadow_map(local, k, resolution)
    normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
    norms = np.linalg.norm(normals, axis=1)
    normals /= np.maximum(norms[:, None], 1e-12)
    return normals, sun, basis, lower[2] - 1, k, shadow


@njit
def _hash(x, y):
    value = math.sin(x * 127.1 + y * 311.7) * 43758.5453
    return value - math.floor(value)


@njit
def _noise(x, y):
    ix, iy = math.floor(x), math.floor(y)
    u, v = x - ix, y - iy
    u, v = u*u*(3-2*u), v*v*(3-2*v)
    return ((1-u)*_hash(ix, iy) + u*_hash(ix+1, iy))*(1-v) + (
        (1-u)*_hash(ix, iy+1) + u*_hash(ix+1, iy+1))*v


@njit
def shade(rgb, depth, owners, pose, k, normals, sun, basis, z_origin, light_k, shadow):
    rotation = np.ascontiguousarray(pose[:3, :3].T)
    center = -rotation @ np.ascontiguousarray(pose[:3, 3])
    for v in range(depth.shape[0]):
        for u in range(depth.shape[1]):
            a, b = (u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1]
            rx = rotation[0, 0]*a + rotation[0, 1]*b + rotation[0, 2]
            ry = rotation[1, 0]*a + rotation[1, 1]*b + rotation[1, 2]
            rz = rotation[2, 0]*a + rotation[2, 1]*b + rotation[2, 2]
            if owners[v, u] < 0:
                up = max(0., rz / np.sqrt(rx*rx+ry*ry+rz*rz))
                haze = np.exp(-up*7)
                cloud = 0.
                if rz > .015:
                    x, y = rx/(rz+.14), ry/(rz+.14)
                    density = .63*_noise(x*2.6+4, y*2.6) + .24*_noise(x*6.5, y*6.5+7) + .13*_noise(x*15, y*15)
                    cloud = min(1., max(0., (density-.42)*3.6))*(1-.45*haze)
                for c in range(3):
                    blue = (44., 102., 168.)[c]
                    horizon = (180., 198., 216.)[c]
                    rgb[v, u, c] = (blue*(1-haze)+horizon*haze)*(1-cloud) + (241., 242., 244.)[c]*cloud
                continue
            distance = depth[v, u]
            px, py, pz = center[0]+distance*rx, center[1]+distance*ry, center[2]+distance*rz
            nx, ny, nz = normals[owners[v, u]]
            flip = nz < 0 if abs(nz) > .9 else nx*rx+ny*ry+nz*rz > 0
            if flip:
                nx, ny, nz = -nx, -ny, -nz
            lx = basis[0, 0]*px + basis[0, 1]*py + basis[0, 2]*pz
            ly = basis[1, 0]*px + basis[1, 1]*py + basis[1, 2]*pz
            lz = basis[2, 0]*px + basis[2, 1]*py + basis[2, 2]*pz
            sx = int(np.rint(light_k[0, 0]*lx+light_k[0, 2]))
            sy = int(np.rint(light_k[1, 1]*ly+light_k[1, 2]))
            visible = 0.
            samples = 0
            for dy in range(-1, 2):
                for dx in range(-1, 2):
                    ix, iy = sx+dx, sy+dy
                    if 0 <= ix < shadow.shape[1] and 0 <= iy < shadow.shape[0]:
                        visible += shadow[iy, ix] == 0 or lz-z_origin <= shadow[iy, ix]+.21
                        samples += 1
            visibility = visible/max(1, samples)
            direct = max(0., nx*sun[0]+ny*sun[1]+nz*sun[2])*visibility
            horizontal = abs(nz) > .85
            side = px if abs(ny) >= abs(nx) else py
            x, y = (px, py) if horizontal else (side, pz)
            grain = .70 + .19*_noise(x*7, y*7) + .17*_noise(x*.55+6, y*.55)
            r, g, b = rgb[v, u]
            glass = not horizontal and b > r+12 and g > r+6
            if glass:
                grain = .78 + .22*_noise(x*.4, y*.5+4)
            fog = min(.20, max(0., (depth[v, u]-24)*.0014))
            for c in range(3):
                ambient = (.61, .67, .76)[c]
                illumination = ambient + direct*(.54, .51, .43)[c]
                reflection = (13., 24., 36.)[c]*grain if glass else 0.
                value = rgb[v, u, c]*grain*illumination + reflection
                rgb[v, u, c] = min(255., max(0., value*(1-fog)+(162., 182., 204.)[c]*fog))
