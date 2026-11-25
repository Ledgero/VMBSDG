"""CPU triangle rasterization with near-plane clipping and metric depth."""

import numpy as np
from numba import njit


@njit
def _draw(vertices, color, k, rgb, depth, far, owners, face, orthographic=False):
    z0, z1, z2 = vertices[0, 2], vertices[1, 2], vertices[2, 2]
    d0, d1, d2 = (1., 1., 1.) if orthographic else (z0, z1, z2)
    x0 = k[0, 0] * vertices[0, 0] / d0 + k[0, 2]
    x1 = k[0, 0] * vertices[1, 0] / d1 + k[0, 2]
    x2 = k[0, 0] * vertices[2, 0] / d2 + k[0, 2]
    y0 = k[1, 1] * vertices[0, 1] / d0 + k[1, 2]
    y1 = k[1, 1] * vertices[1, 1] / d1 + k[1, 2]
    y2 = k[1, 1] * vertices[2, 1] / d2 + k[1, 2]
    height, width = depth.shape
    left = max(0, int(np.ceil(min(x0, x1, x2))))
    right = min(width, int(np.floor(max(x0, x1, x2))) + 1)
    top = max(0, int(np.ceil(min(y0, y1, y2))))
    bottom = min(height, int(np.floor(max(y0, y1, y2))) + 1)
    if left >= right or top >= bottom:
        return
    denominator = (y1-y2)*(x0-x2) + (x2-x1)*(y0-y2)
    if abs(denominator) < 1e-10:
        return
    for v in range(top, bottom):
        for u in range(left, right):
            a = ((y1-y2)*(u-x2) + (x2-x1)*(v-y2)) / denominator
            b = ((y2-y0)*(u-x2) + (x0-x2)*(v-y2)) / denominator
            c = 1-a-b
            if min(a, b, c) < -1e-9:
                continue
            distance = a*z0 + b*z1 + c*z2 if orthographic else 1 / (a/z0 + b/z1 + c/z2)
            if distance < far and (depth[v, u] == 0 or distance < depth[v, u]):
                depth[v, u] = distance
                rgb[v, u] = color
                owners[v, u] = face


@njit
def _rasterize(triangles, colors, pose, k, width, height, near, far):
    depth = np.zeros((height, width), dtype=np.float32)
    rgb = np.empty((height, width, 3), dtype=np.uint8)
    rgb[:, :, 0] = 147
    rgb[:, :, 1] = 180
    rgb[:, :, 2] = 211
    rotation = np.ascontiguousarray(pose[:3, :3].T)
    vertices = triangles.reshape((-1, 3)) @ rotation + pose[:3, 3]
    owners = np.full((height, width), -1, dtype=np.int32)
    clipped = np.empty((4, 3), dtype=np.float64)
    for i in range(len(triangles)):
        triangle = vertices[3 * i:3 * i + 3]
        if min(triangle[0, 2], triangle[1, 2], triangle[2, 2]) >= near:
            _draw(triangle, colors[i], k, rgb, depth, far, owners, i)
            continue
        if max(triangle[0, 2], triangle[1, 2], triangle[2, 2]) < near:
            continue
        size = 0
        for j in range(3):
            start, end = triangle[j - 1], triangle[j]
            start_inside, end_inside = start[2] >= near, end[2] >= near
            if start_inside != end_inside:
                weight = (near - start[2]) / (end[2] - start[2])
                clipped[size] = start + weight * (end - start)
                size += 1
            if end_inside:
                clipped[size] = end
                size += 1
        for j in range(1, size - 1):
            _draw(np.stack((clipped[0], clipped[j], clipped[j + 1])), colors[i], k, rgb, depth, far, owners, i)
    return rgb, depth, owners


def render_mesh(triangles, colors, pose, k, width, height, near, far, *, daylight=None):
    rgb, depth, owners = _rasterize(triangles, colors, pose, k, width, height, near, far)
    if daylight is not None:
        from .daylight import shade

        shade(rgb, depth, owners, pose, k, *daylight)
    return rgb, depth
