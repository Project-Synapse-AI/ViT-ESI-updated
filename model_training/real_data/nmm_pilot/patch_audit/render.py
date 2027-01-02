"""Render atlas labels for the #42 M2 audit. Run with Python, NumPy, SciPy, Pillow and Numba."""
from pathlib import Path
import json

import numpy as np
from numba import njit
from PIL import Image, ImageDraw, ImageFont
from scipy.io import loadmat
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
ATLAS = HERE.parents[3] / "anatomy"


def mat(name):
    return loadmat(ATLAS / (name + ".mat"))


mapping = mat("fs_cortex_20k_region_mapping")
labels = mapping["rm"].ravel().astype(int)
neighbours = np.zeros((994, 994), bool)
for i, nb in enumerate(mapping["nbs"][0]):
    neighbours[i, nb.ravel().astype(int) - 1] = True
dist = mat("dis_matrix_fs_20k")["raw_dis_matrix"]
folded = mat("fs_cortex_20k")
tri = folded["tri"].astype(int) - 1
xyz = folded["pos"]
inflated = mat("fs_cortex_20k_inflated")["pos"]
focus = 0
# M2 focus 0. Check against the local run when available in the worktree.
patch = np.arange(10)
manifest = HERE.parents[2] / "results/m2-frozen-20261223/manifest.json"
if manifest.exists():
    record = next(c for c in json.loads(manifest.read_text())["clips"] if c["center"] == focus)
    assert record["patch"] == patch.tolist()
ring = np.flatnonzero(neighbours[focus])
assert list(ring) == [1, 2, 39, 46, 48]
assert connected_components(neighbours[np.ix_(patch, patch)], directed=False, return_labels=False) == 2
left, right = [folded[k + "_ind"].ravel().astype(int) - 1 for k in ("left", "right")]
assert 7 in labels[left] and 0 in labels[right] and 0 not in labels[left] and 7 not in labels[right]


@njit
def raster(pos, triangles, shading, ids, width, height):
    depth = np.full((height, width), -np.inf)
    light = np.zeros((height, width))
    region = np.full((height, width), -1)
    for a, b, c in triangles:
        x, y, z = pos[a]
        u, v, w = pos[b]
        r, s, t = pos[c]
        det = (v-s)*(x-r) + (r-u)*(y-s)
        if abs(det) < 1e-8:
            continue
        for j in range(max(0, int(min(y,v,s))), min(height, int(max(y,v,s))+1)):
            for i in range(max(0, int(min(x,u,r))), min(width, int(max(x,u,r))+1)):
                l = ((v-s)*(i-r) + (r-u)*(j-s))/det
                m = ((s-y)*(i-r) + (x-r)*(j-s))/det
                n = 1-l-m
                if min(l,m,n) < -1e-9:
                    continue
                d = l*z + m*w + n*t
                if d > depth[j,i]:
                    depth[j,i] = d
                    light[j,i] = l*shading[a]+m*shading[b]+n*shading[c]
                    region[j,i] = ids[a if l >= max(m,n) else b if m >= n else c]
    return light, region


def normalize(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-10)


def normals(coords):
    a,b,c = coords[tri].transpose(1,0,2)
    faces = np.cross(b-a,c-a)
    result = np.zeros_like(coords)
    for col in tri.T:
        np.add.at(result,col,faces)
    if (result*coords).sum() < 0:
        result *= -1
    return normalize(result)


edges = coo_matrix((np.ones(tri.size), (tri.flatten(),np.roll(tri,1,axis=1).flatten())),
                   shape=(len(xyz),len(xyz))).tocsr()
edges = edges.multiply(1/edges.sum(axis=1)).tocsr()
smooth = xyz.copy()
for _ in range(16):
    smooth = edges @ smooth
relief = np.tanh(((xyz-smooth)*normals(xyz)).sum(axis=1)/2)
colors = np.array([[199,210,221], [0,167,166], [244,65,39], [147,75,210]])
bg = (249,251,253)


def render(side, expand, selected):
    indices = left if side == -1 else right
    coords = inflated if expand else xyz
    view = np.array([[0,side,0],[0,0,-1],[side,0,0]]).T
    pos = coords @ view
    normal = normals(coords) @ view
    w,h = 1520,1060
    lo,hi = pos[indices].min(0),pos[indices].max(0)
    pos = (pos-(lo+hi)/2)*min((w-22)/(hi[0]-lo[0]),(h-22)/(hi[1]-lo[1]))+[w/2,h/2,0]
    shading = .81 + .21*(normal @ [-.35,-.48,.78]) + (.145 if expand else .14)*relief
    triangles = tri[np.isin(tri[:,0],indices)]
    light, ids = raster(pos,triangles,shading,labels,w,h)
    lut = np.zeros(994,int)
    lut[selected] = 1
    lut[0] = 2
    if 7 in selected:
        lut[7] = 3
    mask = lut[ids]
    rgb = colors[mask] * np.where(mask==0,light,.65+.35*light)[:,:,None]
    rgb[ids<0] = bg
    return Image.fromarray(np.clip(rgb,0,255).astype('uint8')).resize((760,530),Image.Resampling.LANCZOS)


def font(size,bold=False):
    try:
        return ImageFont.truetype("segoeuib.ttf" if bold else "segoeui.ttf",size)
    except OSError:
        return ImageFont.truetype("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf",size)


def figure(expand,selected,title,subtitle,filename):
    canvas = Image.new("RGB",(1660,924),bg)
    draw = ImageDraw.Draw(canvas)
    ink = "#142E44"
    def text(x,y,content,size,bold=False,fill=ink):
        draw.text((x,y),content,font=font(size,bold),fill=fill)
    text(52,24,title,46,True)
    text(54,95,subtitle,30)
    for i,side in enumerate([-1,1]):
        x=52+i*800
        text(x,162,["LEFT HEMISPHERE","RIGHT HEMISPHERE"][i],23,True,"#516477")
        canvas.paste(render(side,expand,selected),(x,207))
    if expand:
        for xx,yy,caption,col in [(1412,580,"Focus 0","#AB2715"),(417,550,"Region 7","#65339D")]:
            if caption == "Region 7" and 7 not in selected:
                continue
            draw.ellipse((xx-49,yy-49,xx+49,yy+49),outline=col,width=4)
            draw.line((xx-34,yy-36,xx-105,yy-107,xx-265,yy-107),fill=col,width=4)
            draw.rounded_rectangle((xx-270,yy-162,xx-96,yy-109),radius=9,fill=bg)
            text(xx-260,yy-160,caption,31,True,col)
    draw.line((52,755,1608,755),fill="#CBD6DE",width=2)
    items = [(54,2,"Focus 0"),(355,1,"Other selected regions" if 7 in selected else "Direct neighbours of 0")]
    if 7 in selected and not expand:
        text(945,791,"Region 7 is hidden in a fold",30,True,"#65339D")
    if 7 in selected and expand:
        items.append((945,3,"Region 7  ·  %.2f mm from focus" % dist[0,7]))
    for x,i,label in items:
        draw.ellipse((x,802,x+26,828),fill=tuple(colors[i]))
        text(x+43,791,label,30,True)
    text(54,863,"fsaverage5  /  994-region atlas     •     "+("Inflated surface" if expand else "Folded surface")+"     •     Lateral views, both hemispheres shown from outside",25,False,"#516477")
    canvas.save(HERE/filename,optimize=True)


if __name__ == "__main__":
    figure(False,patch,"One source label spans both hemispheres",
           "M2 used regions 0 to 9 for focus 0. Some regions are hidden inside folds.","folded.png")
    figure(True,patch,"The same labels on the inflated cortex",
           "Inflation exposes region 7 on the left. The distance comes from the original atlas.","inherited.png")
    figure(True,np.r_[0,ring],"What one anatomical step looks like",
           "The atlas lists regions 1, 2, 39, 46 and 48 as direct neighbours of focus 0.","neighbours.png")
