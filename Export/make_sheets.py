# SPDX-License-Identifier: GPL-3.0-only
"""Cuts your painting of the whole aircraft into the texture files the simulator needs.

    pip install pillow numpy
    python make_sheets.py PAINTING.png TEXTURE_FOLDER              use this if the details (template group 2) are already in your picture
    python make_sheets.py PAINTING.png TEXTURE_FOLDER --details    use this if your picture is paint only; the script adds the details
    python make_sheets.py MY_COMP.png TEXTURE_FOLDER --kind COMP   for your own shine sheet (or --kind NORM for bumps)
    python make_sheets.py --check TEXTURE_FOLDER                   checks that no sheet is missing

PAINTING must be square: 4096, 8192 or 16384 pixels. The script writes these files, each with a small .png.xml next to it:
    DH8D_X_BODY_00_ALBD  DH8D_X_BODY_10_ALBD     the four close-up sheets, one per quarter of the painting. First digit: 0 left, 1 right.
    DH8D_X_BODY_01_ALBD  DH8D_X_BODY_11_ALBD     Second digit: 0 top, 1 bottom. Each overlaps its neighbours a little.
    DH8D_X_BODY_ALBD                          the whole painting at 4096 pixels, used from far away
    DH8D_X_PARTS_ALBD                         only written if you painted the wings, so the spoilers match
Run it again whenever you change the painting."""
import os, sys
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
Image.MAX_IMAGE_PIXELS = None
TILES, EDGE, FAR = ((0, 0), (1, 0), (0, 1), (1, 1)), 1 / 128, 4096
SLOT = {"ALBD": '<BitmapConfiguration><BitmapSlot>MTL_BITMAP_DECAL0</BitmapSlot></BitmapConfiguration>',
        "COMP": '<BitmapConfiguration><BitmapSlot>MTL_BITMAP_METAL_ROUGH_AO</BitmapSlot><ForceNoAlpha>true</ForceNoAlpha></BitmapConfiguration>',
        "NORM": '<BitmapConfiguration><BitmapSlot>MTL_BITMAP_NORMAL</BitmapSlot></BitmapConfiguration>'}
tile_name = lambda t, kind: "DH8D_X_BODY_%d%d_%s.png" % (t[0], t[1], kind)
LIN = np.where(np.arange(256) <= 10, np.arange(256) / 255 / 12.92, ((np.arange(256) / 255 + 0.055) / 1.055) ** 2.4).astype(np.float32)


def cut(im, t, n):
    """Returns tile t = (column, row) at n x n pixels, with a rim of n / 128 on each side. The painting wraps around at its edges."""
    W = im.size[0]; s = n * (1 - 2 * EDGE); k = W / 2 / s; w = n * k
    o = (t[0] * W / 2 - EDGE * n * k, t[1] * W / 2 - EDGE * n * k); m = int(np.ceil(4 * max(k, 1))) + 1
    x0, y0 = int(np.floor(o[0])) - m, int(np.floor(o[1])) - m; e = int(np.ceil(w)) + 2 * m + 1
    big = Image.new(im.mode, (e, e))
    for a in range(x0 // W, (x0 + e - 1) // W + 1):
        for b in range(y0 // W, (y0 + e - 1) // W + 1):
            q = (max(x0, a * W), max(y0, b * W), min(x0 + e, (a + 1) * W), min(y0 + e, (b + 1) * W))
            big.paste(im.crop((q[0] - a * W, q[1] - b * W, q[2] - a * W, q[3] - b * W)), (q[0] - x0, q[1] - y0))
    return big.resize((n, n), Image.LANCZOS if k > 1 else Image.BICUBIC, box=(o[0] - x0, o[1] - y0, o[0] - x0 + w, o[1] - y0 + w))


def over(im, top):
    """Pastes top, a transparent picture of the same size, over im."""
    n = im.size[0]
    for y in range(0, n, 512):
        box = (0, y, n, min(y + 512, n)); d = np.asarray(top.crop(box)); a = d[..., 3:].astype(np.float32) / 255
        c = np.asarray(im.crop(box), np.float32) * (1 - a) + d[..., :3] * a
        im.paste(Image.fromarray((c + 0.5).astype(np.uint8)), box[:2])
    return im


def far(im, colour):
    """Shrinks the whole painting to 4096. Colours are averaged in linear light so thin lines don't go dim."""
    k = im.size[0] // FAR
    if k == 1:
        return im.copy()
    out = Image.new("RGB", (FAR, FAR))
    for y in range(0, FAR, 256):
        a = np.asarray(im.crop((0, y * k, FAR * k, (y + 256) * k)))
        a = (LIN[a] if colour else a.astype(np.float32)).reshape(256, k, FAR, k, 3).mean((1, 3))
        if colour:
            a = np.where(a <= 0.0031308, a * 12.92, 1.055 * np.maximum(a, 1e-6) ** (1 / 2.4) - 0.055) * 255
        out.paste(Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8)), (0, y))
    return out


def sample(a, x, y):
    """Reads picture a at pixel positions x, y, blending between neighbouring pixels."""
    x, y = np.clip(x, 0, a.shape[1] - 1.001), np.clip(y, 0, a.shape[0] - 1.001); i, j = x.astype(int), y.astype(int)
    f, g = (x - i)[:, None], (y - j)[:, None]; p = lambda r, c: a[r, c].astype(np.float32)
    return (p(j, i) * (1 - f) + p(j, i + 1) * f) * (1 - g) + (p(j + 1, i) * (1 - f) + p(j + 1, i + 1) * f) * g


def spoilers(im, details, folder):
    """Spoilers sit on the wing but use the second texture, so copy the wing paint onto them."""
    m = np.load(HERE + "/spoiler_map.npz"); px, py, u, v = m["parts_x"], m["parts_y"], m["body_u"], m["body_v"]
    parts = np.asarray(Image.open(HERE + "/reference/DH8D_X_PARTS_ALBD.png").convert("RGB"), np.float32)
    b = [int(u.min()) - 4, int(v.min()) - 4, int(u.max()) + 6, int(v.max()) + 6]; k = im.size[0] // FAR      # crop to the part of the wings we need
    near = im.crop([c * k for c in b])
    if k == 4:
        near, k = near.reduce(2), 2
    paint = sample(np.asarray(near), (u - b[0] + 0.5) * k - 0.5, (v - b[1] + 0.5) * k - 0.5)
    if details:
        d = sample(np.asarray(details.crop(b).convert("RGBa")), u - b[0], v - b[1]); paint = paint * (1 - d[:, 3:] / 255) + d[:, :3]
    blank = sample(np.asarray(Image.open(HERE + "/blank_white.png").convert("RGB").crop(b)), u - b[0], v - b[1])
    old = parts[py, px]; new = np.clip(old * np.clip(paint / np.maximum(blank, 8), 0, 1.3), 0, 255)
    changed = int((np.abs(new - old).max(-1) > 6).sum()); dst = os.path.join(folder, "DH8D_X_PARTS_ALBD.png")
    if changed < 200 and not os.path.isfile(dst):
        print("no paint on the spoilers: DH8D_X_PARTS_ALBD.png is not needed"); return
    out, done = parts.copy(), np.zeros(parts.shape[:2], bool); out[py, px] = new; done[py, px] = True; light = parts.min(-1) > 150
    for _ in range(6):                               # bleed past the edges a bit, or a white line shows from far away
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0)):
            s = np.roll(done, (dy, dx), (0, 1)) & ~done & light
            out[s] = np.roll(out, (dy, dx), (0, 1))[s]; done |= s
    save(Image.fromarray((out + 0.5).astype(np.uint8)), dst, "ALBD"); print("      ", changed, "spoiler pixels carry your paint")


def save(im, path, kind):
    im.save(path, compress_level=6)
    with open(path + ".xml", "w", newline="") as f:
        f.write(SLOT[kind])
    print("wrote", os.path.basename(path), im.size[0], "x", im.size[1])


def check(folder, kind="ALBD"):
    """Returns the problems found in a texture folder. An empty list means it's fine."""
    bad = []
    for n in [tile_name(t, kind) for t in TILES] + ["DH8D_X_BODY_%s.png" % kind]:
        p = os.path.join(folder, n)
        if not os.path.isfile(p):
            bad.append("missing: " + n); continue
        if not os.path.isfile(p + ".xml"):
            bad.append("missing: " + n + ".xml")
        with Image.open(p) as im:
            w, h = im.size
        if w != h or w & (w - 1) or not 1024 <= w <= 8192:
            bad.append("%s: size %d x %d, must be square: 1024, 2048, 4096 or 8192" % (n, w, h))
    return bad


def main(a):
    if len(a) == 2 and a[0] == "--check":
        bad = check(a[1]); print("\n".join(bad) if bad else "all five body sheets are there"); return 1 if bad else 0
    kind = "ALBD"; lay = "--details" in a
    if lay:
        a.remove("--details")
    if "--kind" in a:
        i = a.index("--kind"); kind = (a[i + 1:i + 2] or ["?"])[0].upper(); del a[i:i + 2]
    if len(a) != 2 or kind not in SLOT or (lay and kind != "ALBD") or not os.path.isfile(a[0]):
        print(__doc__); return 2
    im = Image.open(a[0]); W = im.size[0]; folder = a[1]
    if im.size[0] != im.size[1] or W not in (4096, 8192, 16384):
        print("The painting must be 4096 x 4096, 8192 x 8192 or 16384 x 16384 pixels, this one is %d x %d." % im.size); return 2
    if im.mode in ("RGBA", "LA", "PA") and im.getchannel("A").getextrema()[0] < 255:
        print("The painting has transparent places. Flatten it first (on the layer Base white)."); return 2
    if os.path.abspath(a[0]) == os.path.abspath(os.path.join(folder, "DH8D_X_BODY_%s.png" % kind)) and W != FAR:
        print("Keep your painting outside the texture folder: this file name is for the small sheet the script writes."); return 2
    im = im.convert("RGB"); os.makedirs(folder, exist_ok=True); details = Image.open(HERE + "/details.png").convert("RGBA") if lay else None
    for t in TILES:
        q = cut(im, t, W // 2)
        if lay:
            q = over(q, cut(details, t, W // 2))
        save(q, os.path.join(folder, tile_name(t, kind)), kind); del q
    q = far(im, kind == "ALBD"); save(over(q, details) if lay else q, os.path.join(folder, "DH8D_X_BODY_%s.png" % kind), kind); del q
    if kind == "ALBD":
        spoilers(im, details, folder)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
