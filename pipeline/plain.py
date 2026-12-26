"""The head without a face (ADR 45): a lay figure's head on the same skeleton, in place of what makes the face
(`face` in catalog/structures.yaml, catalog.of_a_face). It is the smooth form of the lighter model's head
(generate.head), closed, with weights from what lies under it.
"""

import pickle

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve
from scipy.spatial import cKDTree

from . import catalog, closed, kept, lite, meshops, model, parallel, rays, shade, skin, voxel
from .paths import BODY, BUILD, build_of

TRIANGLES = 3600
UNDER = 0.007  # metres beneath the surface at which its weights are looked for
BENEATH = 16  # they are the mean of those of the full model's vertices this many nearest to there
FAR_SHADE = 0.06  # metres over which what stands over it still shades it
LIGHT = 0.4  # how bright its darkest place is, of the palette's range


def build(log=print, body=BODY):
    """The head of a body as a model.Model with the one layer `head`, kept while what it was made with stands."""
    stored = build_of(body) / "head.pkl"
    kept.apart("head", "plain._store", [stored], log, body)
    return pickle.loads(stored.read_bytes())


def _store():
    (BUILD / "head.pkl").write_bytes(pickle.dumps(_made(lite.Body(), model.build(print)), pickle.HIGHEST_PROTOCOL))


def _form(grid, mask):
    """The surface of a solid on the right half of the lattice, both sides, smoothed as the head is and decimated."""
    room = 8  # voxels round it, but at the midline, for the smoothing and so that the surface closes
    mask = np.pad(mask, ((room, 0), (room, room), (room, room)))
    grid = voxel.Grid(tuple(int(lo) - room for lo in grid.lo), mask.shape, grid.h)
    everywhere = (tuple(slice(0, n) for n in mask.shape), np.ones(mask.shape, np.float32), lite.SMOOTH_HEAD)
    V, F = closed.surface(grid, mask, [everywhere], lambda *_: None)
    every = np.ones(len(V), bool)
    V, F = closed.repaired(*closed.collapse(V, F, TRIANGLES / len(F), every))
    return closed.relaxed(V, F, closed.mirror_map(V), every[: len(V)]), F


def _diffuse(V, F, values, width):
    """Blend vertex values along the surface. One implicit step of heat diffusion, with diffusion length `width` in
    metres. In two dimensions the mean squared travel of a random walk in one step is the mean squared edge length."""
    i, j = np.stack([F, np.roll(F, -1, axis=1)], axis=2).reshape(-1, 2).T
    distance2 = np.sum((V[i] - V[j]) ** 2, axis=1)
    rates = (width**2 / np.bincount(i))[i] / np.maximum(distance2, 1e-12)
    graph = coo_matrix((rates, (i, j)), shape=(len(V), len(V))).tocsc()
    return spsolve(diags(1 + graph.sum(axis=1).A1, format="csc") - graph, values)


def _weights(V, F, N, mirror, m):
    """Those of the full model's vertices beneath, blended along the surface, over a wider band near the shoulder."""
    skeleton = m.skeleton
    layers = list(m.layers.values())
    P = np.concatenate([la.V for la in layers]).astype(np.float64)
    J = np.concatenate([la.joints for la in layers]).astype(np.int64)
    Wt = np.concatenate([la.weights for la in layers]).astype(np.float64)
    right = np.flatnonzero(V[:, 0] <= 0)
    distance, nearest = cKDTree(P).query((V - N * UNDER)[right], k=BENEATH, workers=parallel.cores())
    share = 1 / np.maximum(distance, 1e-4) ** 2
    share /= share.sum(axis=1, keepdims=True)
    W = np.zeros((len(V), len(skeleton.names)))
    np.add.at(W, (np.repeat(right, BENEATH * 4), J[nearest].ravel()), (share[:, :, None] * Wt[nearest]).ravel())
    left = np.flatnonzero(V[:, 0] > 0)
    W[left] = W[mirror[left]][:, skeleton.mirror]
    midline = np.flatnonzero(mirror == np.arange(len(V)))
    W[midline] = (W[midline] + W[midline][:, skeleton.mirror]) / 2
    shoulder = skeleton.positions[skeleton.index("upper_arm_r")]
    both = np.column_stack((-np.abs(V[:, 0]), V[:, 1:]))
    near = np.clip((0.3 - np.linalg.norm(both - shoulder, axis=1)) / 0.1, 0, 1)
    width = 0.014 * (1 - near) + 0.032 * near
    for _ in range(2):
        W = _diffuse(V, F, W, width / np.sqrt(2))
    return W


def _made(body, m):
    """The head on the skeleton of the full model `m`."""
    head = next(s for s in catalog.load() if s.id == "head")
    V, F = _form(*body.solids["head"])
    N, mirror = meshops.vertex_normals(V, F), closed.mirror_map(V)
    midline = mirror == np.arange(len(V))
    joints, weights = skin.mirrored_influences(
        _weights(V, F, N, mirror, m), mirror, (V[:, 0] > 0) & ~midline, midline, m.skeleton
    )
    gone = {i.cell for i in m.instances if i.structure.id in catalog.of_a_face()}
    points, *_, faces = rays.joined(m)
    cells = np.concatenate([la.cell for la in m.layers.values()])
    faces = faces[~np.isin(cells[faces[:, 0]], list(gone))]  # the neck shades it, not the face it stands for
    around = meshops.triangle_tree(np.concatenate([V, points]), np.concatenate([F, faces + len(V)]))
    shown = (LIGHT + (1 - LIGHT) * shade.among(V, N, around, FAR_SHADE, 96)).astype(np.float32)
    cell = np.full(len(V), head.cell, np.uint16)
    out = model.Model(m.skeleton, instances=[model.Instance(head.id, head, head.cell, "m", len(F))])
    out.layers["head"] = model.Layer("head", V.astype(np.float32), N.astype(np.float32), model.uv_for(cell, shown),
                                     joints, weights, F.astype(np.uint32), cell, shown)  # fmt: skip
    return out
