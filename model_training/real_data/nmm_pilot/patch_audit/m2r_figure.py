"""Visualize the actual M2 and M2-R focus 0 masks on the project atlas."""
from render import HERE, Image, ImageDraw, bg, colors, dist, font, json, np, patch, render

geometry = HERE.parents[2] / "results/m2r-20261223/geometry.json"
new = np.array(json.loads(geometry.read_text())["patches"][0]["patch"])
assert new[0] == 0 and 7 not in new
canvas = Image.new("RGB", (1650, 842), bg)
draw = ImageDraw.Draw(canvas)
ink = "#142E44"


def text(x, y, caption, size, bold=False, fill=ink):
    draw.text((x,y), caption, font=font(size,bold), fill=fill)


text(45, 20, "M2-R    /    Same spike, different source geometry", 45, True)
text(48, 90, "Focus 0 on the inflated fsaverage5 cortex. Both panels show the left and right hemispheres.", 29)
for x, title, ids in [(40, "M2   ·   Consecutive IDs", patch), (850, "M2-R   ·   Anatomical growth", new)]:
    text(x, 168, title, 34, True)
    text(x, 224, f"{len(ids)} regions    /    Farthest centre {dist[0,ids].max():.2f} mm from focus", 26)
    for k, side in enumerate([-1,1]):
        surface = render(side,True,ids)
        surface = surface.resize((390,272),Image.Resampling.LANCZOS)
        canvas.paste(surface,(x+k*390,316))
        text(x+k*390+185,278,"LR"[k],23,True)
    if 7 in ids:
        draw.ellipse((x+164,474,x+212,522),outline="#74379D",width=4)
        text(x, 618, "Region 7 receives half the focal amplitude.", 29, True, "#74379D")
    else:
        text(x, 618, "All 11 regions connect on the right.", 29, True, "#007D79")
draw.line((44,694,1606,694), fill="#CBD6DE",width=2)
for x,i,label in [(48,2,"Focus 0"),(390,1,"Other active regions"),(1030,3,"Disconnected region 7")]:
    draw.ellipse((x,757,x+26,783),fill=tuple(colors[i]))
    text(x+45,746,label,29,True)
canvas.save(HERE/"m2r.png",optimize=True)
