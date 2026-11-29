"""Atlas-based head mesh generation for DOT forward modelling.

Generates tetrahedral head meshes from the MNI152 atlas using
scikit-image marching cubes and scipy Delaunay tetrahedralization.
Pure Python — no external meshing binaries required (works on ARM64).

The pipeline:
1. Fetch MNI152 tissue probability maps (CSF, GM, WM) via nilearn
2. Create a brain mask from the combined tissue maps
3. Extract surface via marching cubes
4. Fill interior with Delaunay tetrahedralization
5. Convert to FEMMesh with MNI/Talairach coordinates

Functions:
    fetch_mni152_seg: Fetch MNI152 tissue probability maps
    generate_head_mesh: Generate tetrahedral head mesh from atlas
    project_to_surface: Project optode positions to mesh surface
    read_shells: Read nested tissue surfaces (e.g. PCAwarp individualised heads)
    mesh_from_shells: Tetrahedral head mesh with tissue labels from nested surfaces
"""

import numpy as np
from scipy.spatial import Delaunay, cKDTree
from skimage.measure import marching_cubes

from .mesh import FEMMesh


def fetch_mni152_seg():
    """Fetch MNI152 tissue probability maps (CSF, GM, WM).

    Returns
    -------
    seg : (197, 233, 189, 3) ndarray
        Tissue probability maps: [:,:,:,0]=CSF, [:,:,:,1]=GM, [:,:,:,2]=WM.
        Values in [0, 1]. 1mm isotropic in MNI space.
    """
    import nibabel as nib
    from nilearn.datasets import fetch_icbm152_2009

    mni = fetch_icbm152_2009()
    csf = nib.load(mni["csf"]).get_fdata()
    gm = nib.load(mni["gm"]).get_fdata()
    wm = nib.load(mni["wm"]).get_fdata()

    return np.stack([csf, gm, wm], axis=-1)


def generate_head_mesh(seg=None, max_nodes=5000, max_elem_vol=100,
                       threshold=0.3, decimate_target=None):
    """Generate a tetrahedral head mesh from MNI152 tissue maps.

    Uses marching cubes for surface extraction and scipy Delaunay for
    tetrahedralization. Coordinates are in MNI/Talairach space (mm).

    Parameters
    ----------
    seg : (X, Y, Z, 3) ndarray, optional
        Tissue probability maps. Fetched from nilearn if None.
    max_nodes : int
        Target maximum node count (controls surface + interior density).
    max_elem_vol : float
        Maximum element volume (mm^3) for interior point sampling.
    threshold : float
        Probability threshold for brain mask (sum of tissue probs).
    decimate_target : int, optional
        Target surface vertex count after decimation. Defaults to max_nodes // 2.

    Returns
    -------
    FEMMesh
        Tetrahedral mesh in MNI coordinates (mm), 0-based indexing.
    """
    if seg is None:
        seg = fetch_mni152_seg()

    if decimate_target is None:
        decimate_target = max_nodes // 2

    # MNI152 affine: origin at (-98, -134, -72), 1mm isotropic
    origin = np.array([-98.0, -134.0, -72.0])

    # Combined brain mask
    brain_prob = seg.sum(axis=-1)
    brain_mask = brain_prob > threshold

    # Extract surface with marching cubes (in voxel coords)
    verts_vox, faces, _, _ = marching_cubes(brain_prob, level=threshold)

    # Convert to MNI coordinates (mm)
    verts_mni = verts_vox + origin

    # Subsample surface if too many vertices
    if len(verts_mni) > decimate_target:
        idx = _subsample_surface(verts_mni, decimate_target)
        verts_mni = verts_mni[idx]

    # Sample interior points
    interior_pts = _sample_interior(brain_mask, origin, max_elem_vol,
                                    max_nodes - len(verts_mni))

    # Combine surface + interior
    all_pts = np.vstack([verts_mni, interior_pts]) if len(interior_pts) > 0 else verts_mni

    # Delaunay tetrahedralization
    tri = Delaunay(all_pts)

    # Filter elements: keep only those with centroid inside the brain
    centroids_vox = tri.points[tri.simplices].mean(axis=1) - origin
    centroids_vox = np.clip(centroids_vox.astype(int), 0,
                            np.array(brain_mask.shape) - 1)
    inside = brain_mask[centroids_vox[:, 0], centroids_vox[:, 1], centroids_vox[:, 2]]
    elem = tri.simplices[inside]

    # Remove degenerate (zero-volume) elements
    n0 = all_pts[elem[:, 0]]
    v1 = all_pts[elem[:, 1]] - n0
    v2 = all_pts[elem[:, 2]] - n0
    v3 = all_pts[elem[:, 3]] - n0
    vol = np.abs(np.sum(np.cross(v1, v2) * v3, axis=1)) / 6.0
    elem = elem[vol > 1e-10]

    # Remove unused nodes
    used_nodes = np.unique(elem)
    node_map = np.full(len(all_pts), -1, dtype=np.int32)
    node_map[used_nodes] = np.arange(len(used_nodes))
    node = all_pts[used_nodes]
    elem = node_map[elem]

    return FEMMesh.create(node, elem.astype(np.int32))


def project_to_surface(mesh, positions):
    """Project points to the nearest surface node of a FEMMesh.

    Parameters
    ----------
    mesh : FEMMesh
    positions : (n_pts, 3) ndarray
        Points to project (e.g., optode positions in MNI space).

    Returns
    -------
    projected : (n_pts, 3) ndarray
        Positions projected to the mesh surface.
    """
    node = np.array(mesh.node)
    face = np.array(mesh.face)

    # Get unique surface nodes
    surface_node_idx = np.unique(face.ravel())
    surface_nodes = node[surface_node_idx]

    # KD-tree nearest-neighbour lookup
    tree = cKDTree(surface_nodes)
    _, idx = tree.query(np.asarray(positions))

    return surface_nodes[idx]


# =============================================================================
# Head meshes from nested tissue surfaces
# =============================================================================

#: Shell names written by PCAwarp, outermost first.
SHELLS = ("scalp", "skull", "csf", "cortex")


def read_shells(path, shells=SHELLS):
    """Read nested tissue surfaces, e.g. an individualised PCAwarp head.

    The head-model individualisation of Harmening et al. (2026,
    https://github.com/harmening/headmodel_individualization) estimates
    four closed surfaces (outer scalp, outer skull, outer CSF, cortex) from
    a photogrammetry scan or digitised optode positions and writes them as
    ``pca_warped_bnd.npy`` and as ``pca_warped_<shell>.tri`` files.

    Parameters
    ----------
    path : str — the ``.npy`` file, or the directory holding the ``.tri``
        files.
    shells : sequence of str — shell names, outermost first.

    Returns
    -------
    surfaces : dict — ``{name: (pos, tri)}`` with ``pos`` (n, 3) float in
        mm and ``tri`` (m, 3) 0-based int, ordered outermost first.

    Notes
    -----
    The ``.npy`` file is a pickled dictionary. It is read with a restricted
    unpickler that only accepts numpy arrays and plain containers, so an
    untrusted file cannot run code.
    """
    import os

    if os.path.isdir(path):
        out = {name: _read_tri(os.path.join(path, f"pca_warped_{name}.tri"))
               for name in shells}
    else:
        raw = _load_pickled_npy(path)
        out = {name: raw[name] for name in shells}
    return {name: (np.asarray(pos, dtype=np.float64)[:, :3],
                   np.asarray(tri, dtype=np.int64)[:, :3])
            for name, (pos, tri) in out.items()}


def mesh_from_shells(surfaces, maxvol=8.0, method="tetgen"):
    """Tetrahedral head mesh with tissue labels from nested closed surfaces.

    Fills the space between consecutive surfaces with tetrahedra
    (iso2mesh/TetGen) and labels every element by the number of surfaces
    that enclose it: 1 for the outermost layer (scalp), 2 for the next
    (skull), and so on. The innermost surface of a PCAwarp head is the
    cortex envelope, so its interior is a single ``brain`` compartment.

    Parameters
    ----------
    surfaces : dict or sequence — ``{name: (pos, tri)}`` as returned by
        :func:`read_shells`, or a sequence of ``(pos, tri)``; outermost
        first, ``tri`` 0-based.
    maxvol : float — maximum element volume (mm^3).
    method : str — iso2mesh meshing backend (default ``"tetgen"``).

    Returns
    -------
    mesh : FEMMesh
    label : (ne,) int — tissue label per element, 1 = outermost layer.

    Examples
    --------
    >>> surfaces = read_shells("pca_warped_bnd.npy")
    >>> mesh, label = mesh_from_shells(surfaces, maxvol=4.0)
    >>> mua = np.array([0.0, 0.0191, 0.0136, 0.0026, 0.0186])[label]
    """
    import iso2mesh as i2m

    if isinstance(surfaces, dict):
        surfaces = list(surfaces.values())
    surfaces = [(np.asarray(pos, dtype=np.float64), np.asarray(tri, dtype=np.int64))
                for pos, tri in surfaces]

    offsets = np.cumsum([0] + [len(pos) for pos, _ in surfaces[:-1]])
    pos_all = np.vstack([pos for pos, _ in surfaces])
    tri_all = np.vstack([tri + off for (_, tri), off in zip(surfaces, offsets)])

    node, elem, _ = i2m.s2m(pos_all, tri_all + 1, 1.0, maxvol, method)
    node = np.asarray(node, dtype=np.float64)[:, :3]
    elem = np.asarray(elem)
    region = elem[:, 4].astype(np.int64) if elem.shape[1] > 4 else np.zeros(len(elem), int)
    elem = elem[:, :4].astype(np.int64)
    if elem.min() == 1:
        elem = elem - 1

    v = node[elem]
    vol = np.abs(np.einsum("ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]),
                           v[:, 3] - v[:, 0])) / 6.0
    keep = vol > 1e-12
    elem, region, vol = elem[keep], region[keep], vol[keep]

    # one probe point per meshed region: how many surfaces enclose it?
    label = np.zeros(len(elem), dtype=np.int32)
    for r in np.unique(region):
        idx = np.flatnonzero(region == r)
        probe = node[elem[idx[np.argmax(vol[idx])]]].mean(axis=0)
        depth = sum(abs(_winding_number(probe, pos, tri)) > 0.5 for pos, tri in surfaces)
        label[idx] = depth
    inside = label > 0
    elem, label = elem[inside], label[inside]

    used = np.unique(elem)
    remap = np.full(len(node), -1, dtype=np.int64)
    remap[used] = np.arange(len(used))
    mesh = FEMMesh.create(node[used], remap[elem].astype(np.int32))
    if mesh.ne != len(label):
        raise RuntimeError("degenerate elements were dropped; labels are misaligned")
    return mesh, label


def _winding_number(point, pos, tri):
    """Winding number of a closed triangulated surface around a point
    (van Oosterom & Strackee solid angles): +-1 inside, 0 outside."""
    a, b, c = (pos[tri[:, k]] - point for k in range(3))
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    num = np.einsum("ij,ij->i", a, np.cross(b, c))
    den = (la * lb * lc + np.einsum("ij,ij->i", a, b) * lc
           + np.einsum("ij,ij->i", b, c) * la + np.einsum("ij,ij->i", c, a) * lb)
    return float(np.sum(2.0 * np.arctan2(num, den)) / (4.0 * np.pi))


def _read_tri(filename):
    """Read an OpenMEEG ASCII ``.tri`` surface: (pos, 0-based tri)."""
    with open(filename) as fid:
        lines = fid.read().splitlines()
    n_nodes = int(lines[0].split()[-1])
    n_tris = int(lines[n_nodes + 1].split()[-1])
    cols = slice(1, 4) if len(lines[1].split()) in (4, 7) else slice(0, 3)
    pos = np.array([[float(x) for x in ln.split()[cols]] for ln in lines[1:n_nodes + 1]])
    tri = np.array([[int(x) for x in ln.split()[:3]]
                    for ln in lines[n_nodes + 2:n_nodes + 2 + n_tris]])
    return pos, tri - tri.min()


def _load_pickled_npy(path):
    """Load a pickled ``.npy`` object, accepting numpy arrays and plain
    containers only."""
    import pickle

    allowed = {
        ("numpy.core.multiarray", "_reconstruct"), ("numpy._core.multiarray", "_reconstruct"),
        ("numpy.core.multiarray", "scalar"), ("numpy._core.multiarray", "scalar"),
        ("numpy", "ndarray"), ("numpy", "dtype"),
        ("numpy.core.numeric", "_frombuffer"), ("numpy._core.numeric", "_frombuffer"),
    }

    class _Restricted(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) in allowed:
                return super().find_class(module, name)
            raise pickle.UnpicklingError(f"refusing to load {module}.{name} from {path}")

    with open(path, "rb") as fid:
        version = np.lib.format.read_magic(fid)
        if version == (1, 0):
            _, _, dtype = np.lib.format.read_array_header_1_0(fid)
        else:
            _, _, dtype = np.lib.format.read_array_header_2_0(fid)
        if not dtype.hasobject:
            raise ValueError(f"{path} is not a pickled dictionary")
        obj = _Restricted(fid).load()
    return obj.item() if isinstance(obj, np.ndarray) else obj


# =============================================================================
# Internal helpers
# =============================================================================


def _subsample_surface(verts, target):
    """Subsample surface vertices using farthest-point sampling.

    Greedily selects the vertex that maximises the minimum distance to
    all previously selected vertices, producing a well-spaced subset.

    Parameters
    ----------
    verts : (N, 3) ndarray
        Surface vertex positions.
    target : int
        Desired number of output vertices.

    Returns
    -------
    indices : (target,) ndarray of int
        Indices into *verts* of the selected subset.
    """
    n = len(verts)
    if n <= target:
        return np.arange(n)

    rng = np.random.default_rng(42)
    selected = [rng.integers(n)]
    dists = np.full(n, np.inf)

    for _ in range(target - 1):
        d = np.linalg.norm(verts - verts[selected[-1]], axis=1)
        dists = np.minimum(dists, d)
        selected.append(np.argmax(dists))

    return np.array(selected)


def _sample_interior(mask, origin, max_vol, max_pts):
    """Sample interior points on a regular grid within a binary mask.

    Generates candidate points on a grid whose spacing is derived from
    ``max_vol``, retains only those inside the mask, then randomly
    subsamples to at most ``max_pts``.

    Parameters
    ----------
    mask : (X, Y, Z) ndarray of bool
        Binary brain mask in voxel space.
    origin : (3,) ndarray
        MNI coordinate of voxel (0, 0, 0).
    max_vol : float
        Target maximum element volume (mm^3).  Controls grid spacing
        via ``spacing = max_vol^(1/3)``.
    max_pts : int
        Maximum number of interior points to return.

    Returns
    -------
    pts : (M, 3) ndarray
        Interior point coordinates in MNI space (mm).
    """
    if max_pts <= 0:
        return np.empty((0, 3))

    # Spacing from target volume: vol = spacing^3
    spacing = max(max_vol ** (1.0 / 3.0), 3.0)

    # Grid points inside mask
    shape = np.array(mask.shape)
    grid_x = np.arange(0, shape[0], spacing)
    grid_y = np.arange(0, shape[1], spacing)
    grid_z = np.arange(0, shape[2], spacing)

    xx, yy, zz = np.meshgrid(grid_x, grid_y, grid_z, indexing="ij")
    grid_pts = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])

    # Filter to inside mask
    grid_idx = np.clip(grid_pts.astype(int), 0, shape - 1)
    inside = mask[grid_idx[:, 0], grid_idx[:, 1], grid_idx[:, 2]]
    interior_vox = grid_pts[inside]

    # Convert to MNI
    interior_mni = interior_vox + origin

    # Subsample if too many
    if len(interior_mni) > max_pts:
        rng = np.random.default_rng(42)
        idx = rng.choice(len(interior_mni), size=max_pts, replace=False)
        interior_mni = interior_mni[idx]

    return interior_mni
