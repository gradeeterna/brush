"""Generate a tiny posed colour chart for appearance-compensation comparisons.

    python appearance_chart.py generate varied
    python appearance_chart.py generate clean --clean
    python appearance_chart.py score heldout-render.png

Requires Pillow. Use a new directory per dataset; point Brush at one, not their
parent. The two scenes share a position-only seed and a clean held-out pose.
Use all eight training views; per-channel gains have geometric mean one.
Compare each mode's varied run to its clean run; leave --train-on-eval off.
For an export check, render the reloaded PLY at the transforms_val.json pose on
black, without appearance correction or extra tone mapping. Supply that opaque
8-bit sRGB PNG to score (no profile conversion). A training-time eval is not a PLY
round trip. Report linear RGB MAE on patch interiors and signed fractional bias
on the neutral patch; a bias of -0.2 means 20% too dark in that channel.
"""

import argparse
import json
import struct
from pathlib import Path

from PIL import Image

SIZE, FOCAL, DEPTH = (128, 96), 128, 0.5
# Upper-left pixel and reference sRGB8 of each 32 x 24 patch at the held-out pose.
PATCHES = ((20, 16, (118, 118, 118)), (76, 16, (168, 78, 72)),
           (20, 56, (73, 153, 85)), (76, 56, (70, 90, 166)))
TRAIN = ((-6, 0), (0, -6), (-6, -6), (-6, 6), (6, 0), (0, 6), (6, 6), (6, -6))


def linear(code):
    s = code / 255
    return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4


def srgb8(light):
    s = 12.92 * light if light <= 0.0031308 else 1.055 * light ** (1 / 2.4) - 0.055
    return round(255 * s)  # The fixture's palette and gains never clip.


def generate(root, clean):
    root.mkdir()  # Refuse to mix a new split with files from an earlier run.
    # Seed the plane, not its colours. No SfM or random depth guess is needed.
    w, h = SIZE
    points = [struct.pack("<3f", (u - w / 2) * DEPTH / FOCAL, (h / 2 - v) * DEPTH / FOCAL, -DEPTH)
              for v in range(2, h, 4) for u in range(2, w, 4)]
    header = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\nend_header\n")
    (root / "init.ply").write_bytes(header.encode("ascii") + b"".join(points))
    for split, offsets in (("train", TRAIN), ("val", [(0, 0)])):
        frames = []
        for i, (dx, dy) in enumerate(offsets):
            exposure = wb = 1.0
            if split == "train" and not clean:
                exposure = 1.25 if i % 2 == 0 else 1 / 1.25
                wb = 1.2 if i % 4 in (0, 3) else 1 / 1.2  # Balance casts at both radii.
            image = Image.new("RGB", SIZE)
            gain = (exposure * wb, exposure, exposure / wb)
            for x, y, rgb in PATCHES:
                colour = tuple(srgb8(linear(c) * g) for c, g in zip(rgb, gain))
                image.paste(colour, (x - dx, y + dy, x - dx + 32, y + dy + 24))
            name = f"{split}_{i}.png"
            image.save(root / name, compress_level=0)  # Also readable by Brush 0.3's fixed-size header probe.
            # OpenGL camera-to-world; the chart lies in the plane Z = -DEPTH.
            pose = [[1, 0, 0, dx * DEPTH / FOCAL], [0, 1, 0, dy * DEPTH / FOCAL],
                    [0, 0, 1, 0], [0, 0, 0, 1]]
            frames.append({"file_path": name, "transform_matrix": pose})
        scene: dict[str, object] = dict(w=w, h=h, fl_x=FOCAL, fl_y=FOCAL, cx=w / 2, cy=h / 2, frames=frames)
        if split == "train":
            scene["ply_file_path"] = "init.ply"
        (root / f"transforms_{split}.json").write_text(json.dumps(scene), encoding="utf-8")


def score(path):
    mae, neutral = [0.0] * 3, [0.0] * 3
    with Image.open(path) as image:
        if (image.format, image.mode, image.size) != ("PNG", "RGB", SIZE) or "transparency" in image.info:
            raise ValueError(f"expected an opaque RGB PNG at {SIZE[0]}x{SIZE[1]}")
        for i, (x, y, rgb) in enumerate(PATCHES):
            interior = image.crop((x + 4, y + 4, x + 28, y + 20))
            for c, band in enumerate(interior.split()):
                target = linear(rgb[c])
                n = band.width * band.height
                errors = [(linear(k) - target) * count / n
                          for k, count in enumerate(band.histogram()) if count]
                mae[c] += sum(abs(e) for e in errors) / len(PATCHES)
                if i == 0:
                    neutral[c] = sum(errors) / target
    return {"patch_mae_rgb": mae, "neutral_bias_rgb": neutral}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("root", type=Path)
    gen.add_argument("--clean", action="store_true")
    sub.add_parser("score").add_argument("render", type=Path)
    args = parser.parse_args()
    if args.command == "generate":
        generate(args.root, args.clean)
    else:
        print(json.dumps(score(args.render)))
