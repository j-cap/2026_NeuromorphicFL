"""Render the publication overview directly from its editable draw.io master.

Only the diagram's own XML is read. No training, numerical-result loading or
historical figure regeneration is needed. --check requires identical products.
Coordinates and font sizes in the master are publication points (1/72 inch).
"""
from __future__ import annotations

import argparse
from io import BytesIO
import html
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath

PAPER = Path(__file__).resolve().parent
MASTER = PAPER / "figures/event_fedavg_overview.drawio"


def style(cell):
    return dict(part.split("=", 1) for part in cell.get("style", "").split(";") if "=" in part)


def products():
    model = ET.parse(MASTER).find(".//mxGraphModel")
    assert model is not None and model.get("math") == "1"
    width, height = float(model.get("pageWidth")), float(model.get("pageHeight"))
    cells = {c.get("id"): c for c in model.findall("./root/mxCell")}
    vertices = {key: c for key, c in cells.items() if c.get("vertex") == "1"}

    def bounds(cell):
        g = cell.find("mxGeometry")
        x, y, w, h = (float(g.get(k, 0)) for k in ("x", "y", "width", "height"))
        parent = cells.get(cell.get("parent"))
        if parent is not None and parent.get("vertex") == "1":
            px, py, _, _ = bounds(parent)
            x, y = x+px, y+py
        return x, y, w, h

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9,
        "mathtext.fontset": "stix", "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.transparent": False})
    fig = plt.figure(figsize=(width/72, height/72), dpi=144, facecolor="white")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, width), ylim=(height, 0)); ax.axis("off")
    text_artists = []

    # Backgrounds first; text is a separate editable child of each block.
    for cell in vertices.values():
        if cell.get("value", ""):
            continue
        s = style(cell); x, y, w, h = bounds(cell)
        fill, stroke = s.get("fillColor", "none"), s.get("strokeColor", "none")
        if fill == stroke == "none":
            continue
        ax.add_patch(FancyBboxPatch((x, y), w, h,
            boxstyle="round,pad=0,rounding_size=3" if s.get("rounded") == "1" else "square,pad=0",
            facecolor=fill, edgecolor=stroke, linewidth=float(s.get("strokeWidth", .8)), zorder=1))

    for cell in cells.values():
        if cell.get("edge") != "1":
            continue
        s = style(cell); g = cell.find("mxGeometry")
        sx, sy, sw, sh = bounds(cells[cell.get("source")])
        tx, ty, tw, th = bounds(cells[cell.get("target")])
        source = (sx+sw*float(s.get("exitX", .5)), sy+sh*float(s.get("exitY", .5)))
        target = (tx+tw*float(s.get("entryX", .5)), ty+th*float(s.get("entryY", .5)))
        points = [source]+[(float(p.get("x")), float(p.get("y")))
            for p in g.findall("./Array[@as='points']/mxPoint")]+[target]
        color, lw = s.get("strokeColor", "#334155"), float(s.get("strokeWidth", 1))
        dash = (0, (3, 2)) if s.get("dashed") == "1" else "solid"
        if len(points) > 2:
            ax.add_patch(PathPatch(MplPath(points[:-1]), fill=False,
                edgecolor=color, linewidth=lw, linestyle=dash, capstyle="butt", zorder=2))
        ax.add_patch(FancyArrowPatch(points[-2], points[-1],
            arrowstyle="-|>", mutation_scale=8, linewidth=lw, color=color,
            linestyle=dash, shrinkA=0, shrinkB=0, zorder=2))

    for key, cell in vertices.items():
        value = cell.get("value", "")
        if not value:
            continue
        s = style(cell); x, y, w, h = bounds(cell)
        value = html.unescape(re.sub(r"<[^>]+>", "", value))
        value = value.replace(r"\(", "$").replace(r"\)", "$")
        size = float(s.get("fontSize", 9))
        assert size >= 8, (key, "font below eight publication points")
        align = s.get("align", "center")
        artist = ax.text(x if align == "left" else x+w if align == "right" else x+w/2,
            y+h/2, value, ha=align, va="center", fontsize=size,
            color=s.get("fontColor", "#1f2933"),
            fontweight="bold" if s.get("fontStyle") == "1" else "normal",
            rotation=float(s.get("rotation", 0)), zorder=3)
        text_artists.append((key, cell, artist))

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    layout_errors = []
    for key, cell, artist in text_artists:
        b = artist.get_window_extent(renderer)
        corners = ax.transData.inverted().transform([(b.x0, b.y0), (b.x1, b.y1)])
        left, right = min(corners[:, 0]), max(corners[:, 0])
        top, bottom = min(corners[:, 1]), max(corners[:, 1])
        if not (left >= 1 and top >= 1 and right <= width-1 and bottom <= height-1):
            layout_errors.append((key, "outside canvas"))
        parent = vertices.get(cell.get("parent"))
        if parent is not None:
            x, y, w, h = bounds(parent)
            if not (x+2 <= left and right <= x+w-2 and y+1 <= top and bottom <= y+h-1):
                layout_errors.append((key, "text overflows block",
                    tuple(round(float(v), 2) for v in (left, top, right, bottom)), (x, y, w, h)))
    assert not layout_errors, layout_errors

    output = {}
    for extension, options in (("pdf", {"metadata": {"Creator": "Event-FedAvg figure builder",
            "CreationDate": None, "ModDate": None, "Author": None}}),
            ("png", {"dpi": 240, "metadata": {"Software": "Event-FedAvg figure builder"}})):
        stream = BytesIO(); fig.savefig(stream, format=extension, facecolor="white", **options)
        output[f"figures/event_fedavg_overview.{extension}"] = stream.getvalue()
    plt.close(fig)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for name, data in products().items():
        path = PAPER/name
        if args.check:
            assert path.read_bytes() == data, "Stale overview product: "+name
        else:
            path.write_bytes(data)
    print(("Validated" if args.check else "Rebuilt")+
        " publication overview from editable draw.io master; vector PDF, PNG; no experiment inputs.")


if __name__ == "__main__":
    main()
