"""Head meshes from nested tissue surfaces (PCAwarp output)."""

import pickle

import numpy as np
import numpy.testing as npt
import pytest

i2m = pytest.importorskip("iso2mesh")

from dot_jax.atlas import (SHELLS, _winding_number, mesh_from_shells,  # noqa: E402
                           read_shells)

RADII = (40.0, 34.0, 30.0, 27.0)


@pytest.fixture(scope="module")
def spheres():
    out = {}
    for name, r in zip(SHELLS, RADII):
        pos, tri = i2m.meshasphere([0.0, 0.0, 0.0], r, 6.0)[:2]
        out[name] = (np.asarray(pos)[:, :3], np.asarray(tri)[:, :3].astype(int) - 1)
    return out


def _write_tri(path, pos, tri):
    with open(path, "w") as fid:
        fid.write(f"- {len(pos)}\n")
        for p in pos:
            fid.write("%f %f %f 0 0 1\n" % tuple(p))
        fid.write(f"- {len(tri)} {len(tri)} {len(tri)}\n")
        for t in tri + 1:
            fid.write("%d %d %d\n" % tuple(t))


class TestReadShells:
    def test_npy_dictionary(self, spheres, tmp_path):
        np.save(tmp_path / "pca_warped_bnd.npy", spheres)
        got = read_shells(str(tmp_path / "pca_warped_bnd.npy"))
        assert list(got) == list(SHELLS)
        for name in SHELLS:
            npt.assert_allclose(got[name][0], spheres[name][0])
            npt.assert_array_equal(got[name][1], spheres[name][1])

    def test_tri_directory(self, spheres, tmp_path):
        for name, (pos, tri) in spheres.items():
            _write_tri(tmp_path / f"pca_warped_{name}.tri", pos, tri)
        got = read_shells(str(tmp_path))
        for name in SHELLS:
            npt.assert_allclose(got[name][0], spheres[name][0], atol=1e-5)
            npt.assert_array_equal(got[name][1], spheres[name][1])

    def test_refuses_arbitrary_pickles(self, tmp_path):
        class Evil:
            def __reduce__(self):
                return (print, ("this must not run",))

        np.save(tmp_path / "evil.npy", np.array({"scalp": Evil()}, dtype=object))
        with pytest.raises(pickle.UnpicklingError):
            read_shells(str(tmp_path / "evil.npy"))


class TestMeshFromShells:
    def test_winding_number(self, spheres):
        pos, tri = spheres["scalp"]
        assert abs(abs(_winding_number(np.zeros(3), pos, tri)) - 1.0) < 1e-6
        assert abs(_winding_number(np.array([100.0, 0.0, 0.0]), pos, tri)) < 1e-6

    def test_labels_follow_nesting(self, spheres):
        mesh, label = mesh_from_shells(spheres, maxvol=30.0)
        assert mesh.ne == len(label)
        assert set(np.unique(label)) == {1, 2, 3, 4}
        r = np.linalg.norm(np.asarray(mesh.node)[np.asarray(mesh.elem)].mean(axis=1), axis=1)
        bounds = RADII + (0.0,)
        for k in range(4):
            sel = label == k + 1
            assert r[sel].max() <= bounds[k] + 1e-6
            assert r[sel].min() >= bounds[k + 1] - 1.5   # faceted inner surface

    def test_compartment_volumes(self, spheres):
        mesh, label = mesh_from_shells(spheres, maxvol=30.0)
        evol = np.asarray(mesh.evol)
        for k in range(4):
            inner = RADII[k + 1] if k < 3 else 0.0
            exact = 4.0 / 3.0 * np.pi * (RADII[k] ** 3 - inner ** 3)
            assert abs(evol[label == k + 1].sum() / exact - 1.0) < 0.08
