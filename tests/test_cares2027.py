"""Smoke/static tests for the CARES 2027 revision.

Static tests run without torch. Forward/parameter tests require torch
(and piq for the revision script) and are skipped when unavailable;
run them in the manuscript environment before training.
"""
import ast
import hashlib
import json
import pathlib
import unittest

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments" / "cares2027_revision.py"


def script_constants():
    tree = ast.parse(SCRIPT.read_text())
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            name = getattr(node.targets[0], "id", None)
            if name in {"EXPECTED", "SUBJECTS", "NOISE", "VARIANTS", "METRICS"}:
                out[name] = ast.literal_eval(node.value)
    return out


class StaticTests(unittest.TestCase):
    def test_subject_disjoint_split(self):
        c = script_constants()
        splits = list(c["SUBJECTS"].values())
        for i in range(len(splits)):
            for j in range(i + 1, len(splits)):
                self.assertFalse(splits[i] & splits[j])
        self.assertEqual(c["EXPECTED"], {"train": 10610, "val": 2950, "test": 3500})
        self.assertEqual(sum(c["EXPECTED"].values()), 17060)

    def test_protocol_and_provenance(self):
        res = ROOT / "experiments" / "cares2027_results"
        protocol = json.loads((res / "protocol.json").read_text())
        provenance = json.loads((res / "provenance.json").read_text())
        self.assertEqual(protocol["epochs"], 45)
        self.assertEqual(protocol["seed"], 42)
        self.assertEqual(protocol["manifest_sha256"], provenance["manifest_sha256"])
        digest = hashlib.sha256(SCRIPT.read_bytes()).hexdigest()
        self.assertEqual(digest, provenance["script_sha256"])

    def test_deterministic_seed_and_metrics_present(self):
        src = SCRIPT.read_text()
        for token in ("stable_seed", "fork_rng", "PSNR", "SSIM", "MAE",
                      "HFEN", "GMSD", "GMC"):
            self.assertIn(token, src)


class TorchTests(unittest.TestCase):
    def test_forward_shapes_and_parameter_counts(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        import sys
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "experiments"))
        from ours.model import HybridMultiModal
        import cares2027_revision as rev

        expected = {"image_only": 641473, "wavelet_only": 495457,
                    "combined": 869089}
        x = torch.rand(2, 1, 160, 160)
        sigma = torch.tensor([0.05, 0.11])
        for variant, params in expected.items():
            model = rev.BranchVariant(HybridMultiModal(), variant).eval()
            self.assertEqual(
                sum(p.numel() for p in model.parameters() if p.requires_grad),
                params, variant)
            with torch.no_grad():
                self.assertEqual(model(x, sigma).shape, x.shape, variant)

    def test_deterministic_noise_and_metric_sanity(self):
        try:
            import torch
        except ImportError:
            self.skipTest("torch not installed")
        import sys
        sys.path.insert(0, str(ROOT))
        sys.path.insert(0, str(ROOT / "experiments"))
        from ours.utils import add_rician_noise
        import cares2027_revision as rev

        x = torch.rand(2, 1, 64, 64)
        outs = []
        for _ in range(2):
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(rev.stable_seed(42, "test", 0, "a.png", 5))
                outs.append(add_rician_noise(x, torch.tensor(0.05)))
        self.assertTrue(torch.equal(outs[0], outs[1]))
        m = rev.metrics(x, x)
        self.assertTrue(torch.allclose(m["MAE"], torch.zeros(2), atol=1e-6))
        self.assertTrue(torch.allclose(m["HFEN"], torch.zeros(2), atol=1e-5))
        self.assertTrue(torch.allclose(m["GMC"], torch.ones(2), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
