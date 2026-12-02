"""Vitral tech con la mascota de Claude (Clawd) para taza de 11 oz.

Salida: PNG 2625x1125 (8,75 x 3,75 in a 300 dpi). Uso: python vitral.py [semilla]
"""
import sys
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.spatial import cKDTree
from scipy.ndimage import binary_dilation, gaussian_filter

W, H = 2625, 1125
SEED = int(sys.argv[1]) if len(sys.argv) > 1 else 7
rng = np.random.default_rng(SEED)

# ---------- mascota (rejilla de pixel-art, unidades de U px) ----------
U = 88
GW, GH = 13, 8
ox, oy = (W - GW * U) // 2, (H - GH * U) // 2 - 10

def rect(d, x0, y0, x1, y1, fill=255):
    d.rectangle([ox + x0 * U, oy + y0 * U, ox + x1 * U - 1, oy + y1 * U - 1], fill=fill)

body = Image.new("L", (W, H), 0)
d = ImageDraw.Draw(body)
rect(d, 1, 0, 12, 6)                      # cuerpo
rect(d, 0, 2, 1, 4); rect(d, 12, 2, 13, 4)  # brazos
for a, b in [(2, 3), (4, 5), (8, 9), (10, 11)]:
    rect(d, a, 6, b, 8)                   # patas
eyes = Image.new("L", (W, H), 0)
d = ImageDraw.Draw(eyes)
rect(d, 3.5, 1.6, 4.5, 3.4); rect(d, 8.5, 1.6, 9.5, 3.4)
mask = np.array(body) > 0
eyem = np.array(eyes) > 0
mask_full = mask  # eyes viven dentro del cuerpo

# ---------- semillas de las celdas ----------
def jitter_grid(x0, y0, x1, y1, step):
    xs = np.arange(x0, x1, step); ys = np.arange(y0, y1, step)
    gx, gy = np.meshgrid(xs, ys)
    p = np.stack([gx.ravel(), gy.ravel()], 1).astype(float)
    p += rng.uniform(-step * .42, step * .42, p.shape)
    return p

bg = jitter_grid(-60, -60, W + 60, H + 60, 118)
# celdas más pequeñas alrededor de la mascota
near = jitter_grid(ox - 120, oy - 120, ox + GW * U + 120, oy + GH * U + 120, 88)
inm = np.zeros(len(near), bool)
for i, (x, y) in enumerate(near):
    xi, yi = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
    inm[i] = mask[yi, xi] or binary_dilation(mask[max(yi-60,0):yi+60, max(xi-60,0):xi+60], iterations=20).any()
seeds = np.vstack([bg, near[inm]])
tree = cKDTree(seeds)
yy, xx = np.mgrid[0:H, 0:W]
_, lab = tree.query(np.stack([xx.ravel(), yy.ravel()], 1), workers=-1)
lab = lab.reshape(H, W)

# la frontera de la mascota y de los ojos también corta las celdas
region = lab.astype(np.int64) * 4 + mask.astype(np.int64) * 2 + eyem.astype(np.int64)
reg_ids, reg = np.unique(region, return_inverse=True)
reg = reg.reshape(H, W)
nreg = len(reg_ids)

# ---------- paletas ----------
def hexrgb(h): return np.array([int(h[i:i+2], 16) for i in (1, 3, 5)], float)

bg_pal = [hexrgb(c) for c in ["#0a1f44", "#0e3b6e", "#0b5d7a", "#13808c", "#3b2a8c",
                               "#5b2d9e", "#1b4fa8", "#0f2a63", "#1d9aa6", "#7a2f9c"]]
claude_pal = [hexrgb(c) for c in ["#d97757", "#e8895f", "#c9623f", "#f0a070", "#d4694a", "#e07b52"]]
eye_pal = [hexrgb("#14110f"), hexrgb("#241a14")]

# posición radial para que el fondo "arda" más cerca de la mascota
cx, cy = W / 2, H / 2
col = np.zeros((nreg, 3))
cent = np.zeros((nreg, 2))
cnt = np.bincount(reg.ravel(), minlength=nreg)
cent[:, 0] = np.bincount(reg.ravel(), xx.ravel(), nreg) / cnt
cent[:, 1] = np.bincount(reg.ravel(), yy.ravel(), nreg) / cnt
for r in range(nreg):
    code = reg_ids[r] % 4
    if code & 1:
        col[r] = eye_pal[rng.integers(len(eye_pal))]
    elif code & 2:
        col[r] = claude_pal[rng.integers(len(claude_pal))]
    else:
        c = bg_pal[rng.integers(len(bg_pal))].copy()
        dist = np.hypot(cent[r, 0] - cx, (cent[r, 1] - cy) * 1.8) / (W / 2)
        glow = np.clip(1.15 - dist, 0, 1) ** 2          # más luz al centro
        c = c * (0.55 + 0.9 * glow) + np.array([255, 190, 140]) * 0.10 * glow
        col[r] = np.clip(c, 0, 255)

img = col[reg]

# ---------- textura de vidrio: degradado por celda + ruido ----------
# degradado dentro de cada celda (más claro hacia un lado aleatorio)
ang = rng.uniform(0, 2 * np.pi, nreg)
dx = xx - cent[reg, 0]; dy = yy - cent[reg, 1]
grad = (dx * np.cos(ang[reg]) + dy * np.sin(ang[reg])) / 90.0
img *= (1 + 0.16 * np.clip(grad, -1, 1))[..., None]
noise = gaussian_filter(rng.normal(0, 1, (H, W)), 3.5)
img *= (1 + 0.12 * noise / noise.std())[..., None]
streak = gaussian_filter(rng.normal(0, 1, (H, W)), (0.8, 14))
img *= (1 + 0.05 * streak / streak.std())[..., None]
# ojos: brillo pequeño para que parezcan vidrio
glint = np.zeros((H, W))
for ex in (3.5, 8.5):
    gx0 = int(ox + (ex + 0.12) * U); gy0 = int(oy + 1.72 * U)
    glint[gy0:gy0 + 22, gx0:gx0 + 16] = 1
img += gaussian_filter(glint, 2)[..., None] * 170

# ---------- emplomado ----------
def edges(a):
    e = np.zeros(a.shape, bool)
    e[:, :-1] |= a[:, :-1] != a[:, 1:]
    e[:-1, :] |= a[:-1, :] != a[1:, :]
    return e

lead = edges(reg)
lead_thin = binary_dilation(lead, iterations=3)
outline = edges(mask.astype(int))
lead_thick = binary_dilation(outline, iterations=7)
eye_out = binary_dilation(edges(eyem.astype(int)), iterations=5)
border = np.zeros((H, W), bool)
border[:26, :] = border[-26:, :] = True; border[:, :26] = border[:, -26:] = True
leadmask = lead_thin | lead_thick | eye_out | border

# plomo con volumen: gris azulado oscuro con bisel suave
soft = gaussian_filter(leadmask.astype(float), 2.0)
lead_col = np.array([22, 26, 36]) + 40 * gaussian_filter(leadmask.astype(float), 4)[..., None] * 0
img = img * (1 - soft[..., None]) + lead_col * soft[..., None]
hi = np.clip(soft - gaussian_filter(soft, 3) * 1.0, 0, 1)   # reflejo en el borde
img += hi[..., None] * 110

# resplandor tenue de la mascota sobre el vidrio de fondo
halo = gaussian_filter(mask.astype(float), 60)
img += (halo * (~mask) * (1 - soft))[..., None] * np.array([70, 30, 8])

out = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))
out.save("taza-vitral-claude.png", dpi=(300, 300))
out.resize((W // 2, H // 2), Image.LANCZOS).save("taza-vitral-claude-preview.png")
print("ok", out.size, "celdas:", nreg)
