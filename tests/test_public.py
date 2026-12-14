"""Contract and measurement tests. All shipped examples stay offline."""

import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tesserabio.graph import PROTEIN, SCHEMA, protein, rna, verified, weights
from tesserabio.volume import example, nuclei, membrane, objects, surface
from tesserabio.__main__ import _read_csv, _run, _graph


class PublicArtifact(unittest.TestCase):
    def test_integrity(self):
        for k in SCHEMA["sha256"]:
            self.assertTrue(verified(k).is_file())

    def test_model_budget(self):
        for arm in ("coupled", "private"):
            w = weights(arm)
            for k in range(5):
                n = sum(a.size for name, a in w.items() if name.startswith(f"{k}_"))
                self.assertEqual(n, 55788)
                self.assertEqual(f"{k}_common" in w, arm == "coupled")

    def test_protein(self):
        rng = np.random.default_rng(29)
        ids = np.arange(10)
        xy = np.column_stack([ids * 5, ids * 0.0])
        xy[-1, 0] = 1000
        for width in [4, 12]:
            x = rng.random((10, width))
            for arm in ("coupled", "private"):
                result = protein(ids, xy, x, PROTEIN[width], arm)
                self.assertTrue(np.isfinite(result["probB"]).all())
                self.assertEqual(int(result["degree"][-1]), 0)
                self.assertTrue(np.isnan(result["composition"][-1]))
                self.assertTrue(np.isnan(result["event"][-1]))
                self.assertEqual(result["g"][0].tolist(), [1, 2, 3, 4, 5, 6])
        with self.assertRaises(ValueError):
            protein(ids, xy, x, list(reversed(PROTEIN[12])))
        with self.assertRaises(ValueError):
            protein(ids, xy, x * 0, PROTEIN[12])
        with self.assertRaises(ValueError):
            protein(ids // 2, xy, x, PROTEIN[12])

    def test_no_self_even_at_tied_coordinates(self):
        ids = np.arange(12)
        pred = protein(ids, np.zeros((12, 2)), np.arange(48).reshape(12, 4), PROTEIN[4])
        self.assertFalse((pred["g"] == ids[:, None]).any())
        self.assertEqual(pred["g"][1].tolist(), [0, 2, 3, 4, 5, 6])

    def test_rna_only_aggregates_across_sections(self):
        x = np.random.default_rng(8).poisson(0.13, (5, 381))
        xy = np.array([[0, 0, 0], [16, 0, 0], [0, 0, 8], [0, 0, 30], [0, 0, 80]])
        sec = np.array([5, 5, 6, 7, 8])
        y = rna(np.arange(5), xy, sec, x, SCHEMA["genes"])
        altered = x.copy()
        altered[2] = 0
        z = rna(np.arange(5), xy, sec, altered, SCHEMA["genes"])
        np.testing.assert_allclose(y["node"][:2], z["node"][:2], rtol=0, atol=1e-6)
        np.testing.assert_allclose(y["node"].sum(1), 1.0, atol=1.0e-6)
        self.assertEqual(y["degree"][0], 3)
        self.assertTrue(np.isnan(y["composition"][-1]).all())
        np.testing.assert_allclose(
            y["composition"][0], y["node"][[1, 2, 3]].mean(0), atol=1.0e-6
        )
        with self.assertRaises(ValueError):
            rna(np.arange(5), xy, np.zeros(5, dtype=int), x, SCHEMA["genes"])
        with self.assertRaises(ValueError):
            rna(np.arange(5), xy, sec, x, SCHEMA["genes"][::-1])
        with self.assertRaises(ValueError):
            rna(np.arange(5), xy, sec, -x, SCHEMA["genes"])

    def test_safe_outputs_and_schema(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            with self.assertRaises(FileExistsError):
                _run(p, _graph, "protein", "coupled")
            csv = p / "bad.csv"
            csv.write_text("id,x_um,y_um,CD20\n1,1,1,245\n", "utf-8")
            with self.assertRaises(ValueError):
                _read_csv(csv, "protein")

    def test_calibration_and_censoring(self):
        z = np.ones((16, 16, 16), dtype=np.uint8)
        with self.assertRaises(ValueError):
            membrane(z, (1.0, 1.0, 1.0))
        with self.assertRaises(ValueError):
            nuclei(z, (0.1, 0.1, 0.1))
        with self.assertRaises(ValueError):
            surface(z, z, 1, (0.1, 0.1, 0.1))

    @unittest.skipUnless(
        os.environ.get("TESSERA_FULL_TEST") == "1", "Enable the real CPU volume checks"
    )
    def test_cells3d(self):
        image, sp = example("cells3d")
        lab, threshold = nuclei(image[:, 1], sp)
        self.assertEqual(len(objects(lab, sp)), 22)
        self.assertEqual(sum(o["touches_edge"] for o in objects(lab, sp)), 11)
        self.assertEqual(image[33, :, 73, 112].tolist(), [1361, 7635])
        self.assertEqual(int(lab[33, 73, 112]), 6)
        mesh = surface(image, lab, 6, sp)
        self.assertEqual(len(mesh["xyz_um"]), 8652)
        self.assertEqual(len(mesh["faces"]), 17300)
        self.assertTrue(np.isfinite(mesh["intensity"]).all())

    @unittest.skipUnless(
        os.environ.get("TESSERA_FULL_TEST") == "1", "Enable the real CPU volume checks"
    )
    def test_embryo(self):
        image, sp = example("embryo")
        lab, score, stats = membrane(image, sp)
        self.assertEqual(stats["markers"], 96)
        self.assertEqual(sum(o["touches_edge"] for o in objects(lab, sp)), 75)
        self.assertEqual(lab.shape, score.shape)
        self.assertFalse((lab == 255).any())
