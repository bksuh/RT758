"""Rebuild the supplied metre-scale URDF/STL set with numpy, shapely 2.1+ and trimesh."""
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import shapely
from shapely.geometry import Point, box
import trimesh

OUT = Path(__file__).resolve().parent / "blocks"
CLEARANCE = 3.0  # perpendicular gap per mating face, mm
DENSITY = 1180.0  # kg/m^3, nominal solid polymer
FAMILIES = ("round", "square", "d_flat", "keyed", "dual")


def circle(x, radius):
    return Point(x, 0).buffer(radius, quad_segs=8)


def profiles(family):
    if family == "round":
        return [circle(0, 15)]
    if family == "square":
        return [box(-13.5, -13.5, 13.5, 13.5)]
    if family == "d_flat":
        return [circle(0, 16.5).intersection(box(-4.5, -18, 18, 18))]
    if family == "keyed":
        return [box(-13.5, -12, 9, 12).union(box(9, -4.5, 18, 4.5))]
    return [circle(-15, 6.75), circle(12, 10.5)]


def convex_cells(poly):
    cells = list(shapely.constrained_delaunay_triangles(poly).geoms)
    # Join adjacent triangles while their union is convex. A socket stays open.
    i = 0
    while i < len(cells):
        for j in range(i+1, len(cells)):
            merged = cells[i].union(cells[j])
            if merged.geom_type == "Polygon" and abs(merged.convex_hull.area - merged.area) < 1e-8:
                cells[i] = merged
                cells.pop(j)
                break
        else:
            i += 1
    return cells


def prism(poly, bottom, top, tip_scale=1.0, center=(0, 0)):
    poly = shapely.orient_polygons(poly)
    def point(xy, z):
        xy = np.asarray(xy)
        if z == top:
            xy = center + (xy - center) * tip_scale
        return [*xy, z]
    faces = []
    for tri in shapely.constrained_delaunay_triangles(poly).geoms:
        pts = list(shapely.orient_polygons(tri).exterior.coords)[:3]
        faces.append([point(p, bottom) for p in reversed(pts)])
        faces.append([point(p, top) for p in pts])
    for ring in (poly.exterior, *poly.interiors):
        pts = list(ring.coords)
        for a, b in zip(pts, pts[1:]):
            lo, hi = point(a, bottom), point(b, top)
            faces.extend(([lo, point(b, bottom), hi], [lo, hi, point(a, top)]))
    verts = np.array(faces).reshape(-1, 3) / 1000
    mesh = trimesh.Trimesh(verts, np.arange(len(verts)).reshape(-1, 3), process=True)
    assert mesh.is_volume, "Expected a closed outward-facing solid"
    return mesh


def export(family, role):
    outlines = profiles(family)
    # Each tuple is a planar section, z bounds and a scale about the peg centre.
    if role == "socket":
        outer = box(-42, -33, 42, 33)
        void = shapely.union_all([p.buffer(CLEARANCE, join_style="mitre") for p in outlines])
        # Broad solid bearing surfaces on both sides support the shoulder on seating.
        # Split the dual bore at its web so no long, thin hull bridges the two pins.
        strips = [box(-42,-33,42,-21),box(-42,21,42,33)]
        edges = [-42,-3,42] if family=="dual" else [-42,42]
        strips += [box(a,-21,b,21).difference(void) for a,b in zip(edges,edges[1:])]
        sections = [(outer, 0, 6, 1, (0, 0))] + [(p,6,39,1,(0,0)) for p in strips]
    else:
        sections = [(box(-36, -27, 36, 27), 0, 21, 1, (0, 0))]
        for p in outlines:
            center = np.array(p.centroid.coords[0])
            sections.extend([(p, 21, 48.75, 1, center), (p, 48.75, 51, .84, center)])

    folder = OUT / (family + "_" + role)
    folder.mkdir(parents=True, exist_ok=True)
    robot = ET.Element("robot", name=folder.name)
    link = ET.SubElement(robot, "link", name="body")
    solids = []
    for section, low, high, scale, center in sections:
        solids.append(prism(section, low, high, scale, center))
        for cell in convex_cells(section):
            hull = prism(cell, low, high, scale, center).convex_hull
            name = f"c{len(link.findall('collision')):02}.stl"
            col = ET.SubElement(link, "collision", name=name[:-4])
            geometry = ET.SubElement(col,"geometry")
            lo,hi = hull.bounds
            if np.isclose(hull.volume,np.prod(hi-lo),rtol=1e-7,atol=1e-14):
                ET.SubElement(col,"origin",xyz=" ".join(map(str,(lo+hi)/2)))
                ET.SubElement(geometry,"box",size=" ".join(map(str,hi-lo)))
            else:
                hull.export(folder / name)
                ET.SubElement(geometry,"mesh",filename=name)

    visual = trimesh.util.concatenate(solids)
    visual.export(folder / "body.stl")
    visual.density = DENSITY
    mesh = ET.SubElement(link, "visual")
    ET.SubElement(ET.SubElement(mesh, "geometry"), "mesh", filename="body.stl")
    color = "0.10 0.40 0.69 1" if role == "peg" else "0.80 0.46 0.15 1"
    ET.SubElement(ET.SubElement(mesh, "material", name=role), "color", rgba=color)
    inertial = ET.SubElement(link, "inertial")
    ET.SubElement(inertial, "origin", xyz=" ".join(f"{v:.10g}" for v in visual.center_mass), rpy="0 0 0")
    ET.SubElement(inertial, "mass", value=f"{visual.mass:.10g}")
    I = visual.moment_inertia
    ET.SubElement(inertial, "inertia", **{"i"+a+b:f"{I[i,j]:.12g}" for i,a in enumerate("xyz")
                                           for j,b in enumerate("xyz") if j >= i})
    ET.indent(robot)
    ET.ElementTree(robot).write(folder / "part.urdf", encoding="utf-8", xml_declaration=True)
    referenced = {m.get("filename") for m in link.findall("collision/geometry/mesh")}
    for stale in folder.glob("c[0-9][0-9].stl"):
        if stale.name not in referenced:
            stale.unlink()


if __name__ == "__main__":
    for family in FAMILIES:
        for role in ("peg", "socket"):
            export(family, role)
    print("Wrote ten rigid bodies to", OUT)
