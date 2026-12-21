import json
import unittest

import torch
from fastapi.testclient import TestClient

from backend.app import create_app
from backend.model import MAX_BYTES, ROOT, VARIANTS, checkpoint_path
from experiments.inference import stats
from experiments.train import build_model


class UnitTests(unittest.TestCase):
    def test_ablation_same_initial_state_and_different_fusion(self):
        config = json.loads((ROOT / "experiments" / "cifar10.json").read_text())
        torch.manual_seed(12)
        add = build_model("add", config).eval()
        mul = build_model("mul", config).eval()
        mul.load_state_dict(add.state_dict(), strict=True)
        self.assertEqual(sum(p.numel() for p in add.parameters()), 85274)
        x = torch.zeros(2, 3, 32, 32)
        with torch.inference_mode():
            self.assertEqual(list(add(x).shape), [2, 10])
            self.assertFalse(torch.allclose(add(x), mul(x)))

    def test_latency_summary_uses_nearest_rank(self):
        self.assertEqual(stats(range(1, 101)), {"median": 50.5, "p95": 95})

    def test_saved_experiment_results(self):
        cifar = json.loads((ROOT / "results" / "cifar10.json").read_text())
        for run in cifar["runs"]:
            for variant, summary in run["summary"]["models"].items():
                rows = [r for r in run["history"] if r["operation"] == variant]
                self.assertEqual(len(rows), run["summary"]["config"]["epochs"])
                self.assertEqual(max(rows, key=lambda r: r["val_accuracy"])["epoch"], summary["best_epoch"])
                self.assertEqual(summary["test"]["examples"], 10000)
        inference = json.loads((ROOT / "results" / "inference.json").read_text())
        for key, model in inference["models"].items():
            self.assertEqual(model["trace"]["shapes"]["logits"], [1, 1000], key)
            for item in model["trace"]["feature_maps"]:
                center = item["center"]
                self.assertAlmostEqual(center["branch_a"] * center["branch_b"], center["product"], places=5)
        moons = json.loads((ROOT / "results" / "moons.json").read_text())
        for model in moons["models"].values():
            self.assertEqual(len(model["cells"]), moons["grid"][0] * moons["grid"][1])


@unittest.skipUnless(all(checkpoint_path(key).is_file() for key in VARIANTS), "Official weights required")
class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(create_app("cpu"))
        cls.photo = (ROOT / "frontend" / "samples" / "chelsea.png").read_bytes()

    @classmethod
    def tearDownClass(cls):
        cls.client.close()

    def test_sample_and_upload_match(self):
        self.assertEqual(self.client.get("/api/status").json()["variants"], ["s1", "s2"])
        sample = self.client.get("/api/samples/chelsea?variant=s1")
        upload = self.client.post("/api/predict?variant=s1", content=self.photo)
        self.assertEqual((sample.status_code, upload.status_code), (200, 200))
        predictions = sample.json()["predictions"]
        self.assertEqual(predictions, upload.json()["predictions"])
        self.assertEqual(len(predictions), 5)
        self.assertEqual(predictions[0]["label"], "Egyptian cat")
        self.assertLessEqual(sum(item["probability"] for item in predictions), 1.0)
        self.assertEqual(self.client.get("/api/samples/chelsea?variant=s2").status_code, 200)

    def test_invalid_and_large_uploads(self):
        self.assertEqual(self.client.post("/api/predict", content=b"not a PNG").status_code, 422)
        self.assertEqual(self.client.post("/api/predict", content=b"a" * (MAX_BYTES + 1)).status_code, 413)
        self.assertEqual(self.client.get("/api/samples/unknown").status_code, 404)
        self.assertEqual(self.client.get("/api/samples/chelsea?variant=s9").status_code, 422)

    def test_static_paths(self):
        self.assertEqual(self.client.get("/").status_code, 200)
        self.assertEqual(self.client.get("/results/inference.json").status_code, 200)
        self.assertEqual(self.client.get("/checkpoints/starnet_s1.pth.tar").status_code, 404)


if __name__ == "__main__":
    unittest.main()
