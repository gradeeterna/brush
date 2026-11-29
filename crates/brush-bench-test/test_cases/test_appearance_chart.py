import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from PIL import Image

SCRIPT = Path(__file__).with_name("appearance_chart.py")


class AppearanceChartTest(unittest.TestCase):
    def run_chart(self, *args):
        result = subprocess.run([sys.executable, SCRIPT, *args], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return result.stdout

    def test_matched_scenes_and_projected_patches(self):
        with tempfile.TemporaryDirectory() as tmp:
            clean, varied = (Path(tmp) / name for name in ("clean", "varied"))
            self.run_chart("generate", clean, "--clean")
            self.run_chart("generate", varied)
            # Brush 0.3's image header reader requests exactly 16,387 bytes.
            for scene in (clean, varied):
                self.assertGreaterEqual(min(p.stat().st_size for p in scene.glob("*.png")), 16_387)
            for split in ("train", "val"):
                manifest = f"transforms_{split}.json"
                self.assertEqual((clean / manifest).read_bytes(), (varied / manifest).read_bytes())
            train = json.loads((clean / "transforms_train.json").read_text())
            held, = json.loads((clean / "transforms_val.json").read_text())["frames"]
            self.assertEqual((clean / held["file_path"]).read_bytes(), (varied / held["file_path"]).read_bytes())
            self.assertEqual(len({str(f["transform_matrix"]) for f in train["frames"] + [held]}), 9)
            # Independent sRGB8 results for the four linear exposure / WB pairs.
            greys = [(142, 131, 120), (97, 106, 116), (120, 131, 142), (116, 106, 97)]
            casts_by_radius = {}
            for i, frame in enumerate(train["frames"]):
                self.assertNotEqual(frame["file_path"], held["file_path"])
                pose = frame["transform_matrix"]
                # Project the left/top interior of the grey patch at world Z=-0.5.
                dx = round(train["fl_x"] * pose[0][3] / 0.5)
                dy = round(train["fl_y"] * pose[1][3] / 0.5)
                x, y = 21 - dx, 17 + dy
                expected = greys[i % 4]
                with Image.open(clean / frame["file_path"]) as a, Image.open(varied / frame["file_path"]) as b:
                    self.assertEqual(a.getpixel((x, y)), (118, 118, 118))
                    self.assertEqual(b.getpixel((x, y)), expected)
                casts_by_radius.setdefault(dx * dx + dy * dy, []).append(expected[0] > expected[2])
            for warm in casts_by_radius.values():
                self.assertEqual(sum(warm) * 2, len(warm))

    def test_seed_is_geometry_only_and_on_the_visible_plane(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "chart"
            self.run_chart("generate", root)
            scene = json.loads((root / "transforms_train.json").read_text())
            self.assertIn("ply_file_path", scene)
            header, data = (root / scene["ply_file_path"]).read_bytes().split(b"end_header\n", 1)
            xyz = list(struct.iter_unpack("<3f", data))
            self.assertIn(f"element vertex {len(xyz)}\n".encode(), header)
            self.assertEqual([p for p in header.splitlines() if p.startswith(b"property")],
                             [b"property float x", b"property float y", b"property float z"])
            self.assertEqual({z for x, y, z in xyz}, {-0.5})
            self.assertEqual({(64 + 256 * x, 48 - 256 * y) for x, y, z in xyz},
                             {(u, v) for u in range(2, 128, 4) for v in range(2, 96, 4)})

    def test_score_uses_linear_pixel_error_not_error_of_the_mean(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "chart"
            self.run_chart("generate", root)
            ref = root / "val_0.png"
            zero = json.loads(self.run_chart("score", ref))
            self.assertEqual(zero, {"neutral_bias_rgb": [0, 0, 0], "patch_mae_rgb": [0, 0, 0]})
            with Image.open(ref) as image:
                # Red spans the reference; a midtone exposes sRGB-space MAE.
                image.paste((0, 118, 118), (20, 16, 36, 40))
                image.paste((128, 118, 118), (36, 16, 52, 40))
                image.save(Path(tmp) / "cast.png")
            cast = json.loads(self.run_chart("score", Path(tmp) / "cast.png"))
            high = ((128 / 255 + 0.055) / 1.055) ** 2.4
            grey = ((118 / 255 + 0.055) / 1.055) ** 2.4
            self.assertAlmostEqual(cast["patch_mae_rgb"][0], high / 8)  # four equal patches
            self.assertEqual(cast["patch_mae_rgb"][1:], [0, 0])
            self.assertAlmostEqual(cast["neutral_bias_rgb"][0], high / (2 * grey) - 1)
            self.assertEqual(cast["neutral_bias_rgb"][1:], [0, 0])

    def test_rejects_wrong_size_and_transparent_pngs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "render.png"
            for size, options in [((127, 96), {}), ((128, 96), {"transparency": (0, 0, 0)})]:
                Image.new("RGB", size).save(path, **options)
                result = subprocess.run([sys.executable, SCRIPT, "score", path], capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("expected an opaque RGB PNG", result.stderr)


if __name__ == "__main__":
    unittest.main()
