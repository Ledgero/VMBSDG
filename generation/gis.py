"""Turn OpenStreetMap geometry into a procedural, locally projected city mesh."""

from collections import Counter
import re
import xml.etree.ElementTree as ET

import numpy as np
from pyproj import Transformer
from shapely import constrained_delaunay_triangles, make_valid, orient_polygons
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union


def polygons(shape):
    if shape.is_empty:
        return
    if shape.geom_type == "Polygon":
        yield shape
    elif shape.geom_type in ("MultiPolygon", "GeometryCollection"):
        for part in shape.geoms:
            yield from polygons(part)


class Mesh:
    def __init__(self):
        self.triangles = []
        self.colors = []

    def triangle(self, vertices, color):
        self.triangles.append(vertices)
        self.colors.append(color)

    def quad(self, a, b, c, d, color):
        self.triangle((a, b, c), color)
        self.triangle((a, c, d), color)

    def surface(self, shape, height, color):
        for polygon in polygons(make_valid(shape)):
            for tri in constrained_delaunay_triangles(polygon).geoms:
                points = [(x, y, height) for x, y in list(tri.exterior.coords)[:3]]
                self.triangle(points, color)

    def arrays(self):
        return np.asarray(self.triangles, dtype=float), np.asarray(self.colors, dtype=np.uint8)


def tags(element):
    return {tag.attrib["k"]: tag.attrib["v"] for tag in element.findall("tag")}


def _read_osm(path):
    document = ET.parse(path).getroot()
    bounds = document.find("bounds")
    if bounds is None:
        raise ValueError("OSM XML requires a bounds element")
    west, south, east, north = (float(bounds.attrib[key]) for key in ("minlon", "minlat", "maxlon", "maxlat"))
    lon, lat = (west + east) / 2, (south + north) / 2
    epsg = (32600 if lat >= 0 else 32700) + min(60, int((lon + 180) // 6) + 1)
    transform = Transformer.from_crs(4326, epsg, always_xy=True)
    ox, oy = transform.transform(lon, lat)

    def local(x, y):
        px, py = transform.transform(float(x), float(y))
        return px - ox, py - oy

    nodes = {node.attrib["id"]: local(node.attrib["lon"], node.attrib["lat"])
             for node in document.findall("node")}
    region = Polygon([local(x, y) for x, y in ((west, south), (east, south), (east, north), (west, north))])
    ways = {}
    for way in document.findall("way"):
        refs = [nd.attrib["ref"] for nd in way.findall("nd")]
        if len(refs) >= 2 and all(ref in nodes for ref in refs):
            ways[way.attrib["id"]] = [nodes[ref] for ref in refs], tags(way)
    features, consumed = [], set()
    for relation in document.findall("relation"):
        properties = tags(relation)
        if properties.get("type") != "multipolygon" or not _area_kind(properties):
            continue
        outer, inner, members = [], [], []
        for member in relation.findall("member"):
            ref = member.get("ref")
            if member.get("type") == "way" and member.get("role") in ("outer", "inner", ""):
                if ref not in ways:
                    break
                (inner if member.get("role") == "inner" else outer).append(LineString(ways[ref][0]))
                members.append(ref)
        else:
            shells = list(polygonize(outer))
            if shells:
                geometry = unary_union(shells).difference(unary_union(list(polygonize(inner))))
                features.append((geometry, properties))
                consumed.update(members)
    for ref, (coordinates, properties) in ways.items():
        if "highway" in properties and properties.get("area") != "yes":
            features.append((LineString(coordinates), properties))
        elif ref not in consumed and len(coordinates) >= 4 and coordinates[0] == coordinates[-1] and _area_kind(properties):
            features.append((make_valid(Polygon(coordinates)), properties))
    for node in document.findall("node"):
        if tags(node).get("natural") == "tree":
            features.append((Point(nodes[node.attrib["id"]]), {"natural": "tree"}))
    return features, region, {"crs": f"EPSG:{epsg}", "origin_easting_northing": [ox, oy],
                               "bounds_lonlat": [west, south, east, north],
                               "source_url": document.get("source_url"),
                               "source": "OpenStreetMap contributors (ODbL)"}


def _area_kind(properties):
    if properties.get("building") not in (None, "no"):
        return "buildings"
    if properties.get("leisure") in ("park", "garden") or properties.get("landuse") in ("grass", "forest", "meadow") or properties.get("natural") == "wood":
        return "green_areas"
    return None


def _number(value):
    match = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*(?:m)?\s*", value or "")
    return float(match[1]) if match else None


def _building(mesh, polygon, properties, style, rng):
    floor_height = style["floor_height_m"]
    levels = max(1, round(_number(properties.get("building:levels")) or rng.integers(
        style["floors"][0], style["floors"][1] + 1)))
    height = _number(properties.get("height")) or levels * floor_height
    levels = min(levels, max(1, int(height / .6)))
    polygon = orient_polygons(polygon)
    tint = rng.uniform(.87, 1.09)
    wall = tuple(min(255, int(channel * tint)) for channel in style["wall_color"])
    base = tuple(int(channel * .68) for channel in wall)
    trim = tuple(min(255, int(channel * 1.14)) for channel in wall)
    frame = (53, 59, 62)
    mesh.surface(polygon, height, style["roof_color"])
    terrace_height = style.get("roof_terrace_m", 0)
    if terrace_height > 0:
        for terrace in polygons(polygon.buffer(-2)):
            mesh.surface(terrace, height + terrace_height, style["roof_color"])
            for ring in (terrace.exterior, *terrace.interiors):
                for a, b in zip(ring.coords[:-1], ring.coords[1:]):
                    mesh.quad((*a, height), (*b, height), (*b, height + terrace_height),
                              (*a, height + terrace_height), style["roof_color"])
    for ring in (polygon.exterior, *polygon.interiors):
        coords = np.asarray(ring.coords)
        for a, b in zip(coords[:-1], coords[1:]):
            length = np.linalg.norm(b - a)
            if length < 1e-6:
                continue
            inward = np.array([a[1] - b[1], b[0] - a[0]]) / length

            def point(horizontal, z, inset=0):
                return (*(a + horizontal * (b - a) + inset * inward), z)

            def panel(left, right, bottom, top, color, inset=0):
                mesh.quad(point(left, bottom, inset), point(right, bottom, inset),
                          point(right, top, inset), point(left, top, inset), color)

            if length < 1.5 or height < 1.5:
                panel(0, 1, 0, height, wall)
                continue
            columns = max(1, round(length / style["window_spacing_m"]))
            recess = style.get("window_recess_m", .16)
            for floor in range(levels):
                low, high = height * floor / levels, height * (floor + 1) / levels
                storey = high - low
                sill = low + (.17 if floor == 0 else .28) * storey
                lintel = high - .21 * storey
                band = high - min(.16, .08 * storey)
                masonry = base if floor == 0 else wall
                panel(0, 1, low, sill, masonry)
                panel(0, 1, lintel, band, masonry)
                panel(0, 1, band, high, trim)
                cursor = 0
                for col in range(columns):
                    left, right = (col + .17) / columns, (col + .83) / columns
                    panel(cursor, left, sill, lintel, masonry)
                    corners = ((left, sill), (right, sill), (right, lintel), (left, lintel))
                    for (u, z), (v, w) in zip(corners, corners[1:] + corners[:1]):
                        mesh.quad(point(u, z), point(v, w), point(v, w, recess),
                                  point(u, z, recess), trim)
                    edge = min(.09 / length, (right-left) / 4)
                    frame_height = min(.08, (lintel-sill) / 4)
                    inner_left, inner_right = left+edge, right-edge
                    inner_low, inner_high = sill+frame_height, lintel-frame_height
                    middle = (left + right) / 2
                    panel(left, right, sill, inner_low, frame, recess)
                    panel(left, right, inner_high, lintel, frame, recess)
                    panel(left, inner_left, inner_low, inner_high, frame, recess)
                    panel(inner_right, right, inner_low, inner_high, frame, recess)
                    panel(middle-edge/2, middle+edge/2, inner_low, inner_high, frame, recess)
                    panel(inner_left, middle-edge/2, inner_low, inner_high, style["window_color"], recess)
                    panel(middle+edge/2, inner_right, inner_low, inner_high, style["window_color"], recess)
                    cursor = right
                panel(cursor, 1, sill, lintel, masonry)


def _tree(mesh, point):
    x, y = point.x, point.y
    mesh.surface(point.buffer(.18, quad_segs=1), 2, (91, 63, 40))
    ring = [(x + 1.4, y, 2.4), (x, y + 1.4, 2.4), (x - 1.4, y, 2.4), (x, y - 1.4, 2.4)]
    for a, b in zip(ring, ring[1:] + ring[:1]):
        mesh.triangle((a, b, (x, y, 4.8)), (63, 111, 58))
        mesh.triangle((b, a, (x, y, 1.3)), (48, 87, 49))


def build_gis_scene(path, rules):
    features, region, metadata = _read_osm(path)
    rng = np.random.default_rng(rules["seed"])
    mesh, counts = Mesh(), Counter()
    mesh.surface(region.buffer(20), -.05, (166, 158, 142))
    styles = rules["gis_styles"]
    widths = rules["road_width_m"]
    layout = []
    for geometry, properties in features:
        kind = _area_kind(properties)
        if geometry.geom_type == "LineString" and "highway" in properties:
            kind = "roads"
            width = _number(properties.get("width")) or widths.get(properties["highway"], widths["default"])
            geometry = geometry.buffer(width / 2)
        geometry = geometry.intersection(region)
        if geometry.is_empty:
            continue
        if kind == "buildings":
            style = styles.get(properties["building"], styles["default"])
            for footprint in polygons(geometry):
                if footprint.area >= rules["min_footprint_m2"]:
                    _building(mesh, footprint, properties, style, rng)
                    counts[kind] += 1
                    layout.append((kind, footprint))
        elif kind in ("roads", "green_areas"):
            mesh.surface(geometry, .01 if kind == "roads" else 0, (90, 93, 100) if kind == "roads" else (112, 141, 82))
            counts[kind] += 1
            layout.append((kind, geometry))
        elif geometry.geom_type == "Point":
            _tree(mesh, geometry)
            counts["trees"] += 1
            layout.append(("trees", geometry))
    if not counts["buildings"] or not counts["roads"]:
        raise ValueError("The OSM region must contain mapped building polygons and roads")
    road_surface = unary_union([geometry for kind, geometry in layout if kind == "roads"])
    buildings = unary_union([geometry for kind, geometry in layout if kind == "buildings"])
    pavement = road_surface.buffer(rules.get("sidewalk_width_m", 1.25)).intersection(region)
    pavement = pavement.difference(road_surface.union(buildings))
    mesh.surface(pavement, .15, (169, 168, 158))
    for polygon in polygons(pavement):
        for ring in (polygon.exterior, *polygon.interiors):
            for a, b in zip(ring.coords[:-1], ring.coords[1:]):
                mesh.quad((*a, .01), (*b, .01), (*b, .15), (*a, .15), (142, 142, 138))
    metadata.update(feature_counts=dict(counts), triangle_count=len(mesh.triangles), bounds_m=list(region.bounds))
    return mesh.arrays(), metadata, layout


def export_mesh(triangles, colors, path):
    materials = {}
    with path.open("w") as output:
        output.write(f"mtllib {path.stem}.mtl\n")
        for i, (tri, color) in enumerate(zip(triangles, colors)):
            key = tuple(color)
            if key not in materials:
                materials[key] = len(materials)
            output.write(f"usemtl color_{materials[key]}\n")
            for x, y, z in tri:
                output.write(f"v {x:.6f} {y:.6f} {z:.6f}\n")
            output.write(f"f {3*i+1} {3*i+2} {3*i+3}\n")
    with path.with_suffix(".mtl").open("w") as output:
        for color, index in materials.items():
            output.write(f"newmtl color_{index}\nKd " + " ".join(f"{c/255:.6f}" for c in color) + "\n")


def export_layout(layout, bounds, path):
    """Draw footprints and buffered roads in their common projected coordinates."""
    from PIL import Image, ImageDraw

    xmin, ymin, xmax, ymax = bounds
    scale = 670 / max(xmax - xmin, ymax - ymin)
    image = Image.new("RGB", (round((xmax - xmin) * scale) + 24,
                              round((ymax - ymin) * scale) + 44), (240, 233, 216))
    palette = {"green_areas": (152, 180, 120), "roads": (111, 118, 127), "buildings": (179, 113, 97)}
    def pixel(x, y):
        return (12 + (x - xmin) * scale, 12 + (ymax - y) * scale)
    for kind in ("green_areas", "roads", "buildings", "trees"):
        mask = Image.new("L", image.size)
        draw = ImageDraw.Draw(mask)
        for label, geometry in layout:
            if kind != label:
                continue
            if kind == "trees":
                x, y = pixel(geometry.x, geometry.y)
                draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill=255)
            else:
                for polygon in polygons(geometry):
                    draw.polygon([pixel(x, y) for x, y in polygon.exterior.coords], fill=255)
                    for hole in polygon.interiors:
                        draw.polygon([pixel(x, y) for x, y in hole.coords], fill=0)
        image.paste(palette.get(kind, (44, 97, 55)), (0, 0, *image.size), mask)
    ImageDraw.Draw(image).text((12, image.height - 19), "Map data: OpenStreetMap contributors (ODbL)", fill=(40, 40, 40))
    image.save(path)


def capture_anchors(layout, bounds, spacing, clearance):
    """Snap regular grid points to nearby mapped roads with building clearance."""
    from shapely.geometry import box
    from shapely.ops import nearest_points

    roads = unary_union([shape.buffer(-.35) for kind, shape in layout if kind == "roads"])
    buildings = unary_union([shape for kind, shape in layout if kind == "buildings"])
    open_road = roads.intersection(box(*bounds)).difference(buildings.buffer(clearance))
    if open_road.is_empty:
        raise ValueError("No mapped road space meets the configured building clearance")
    xmin, ymin, xmax, ymax = bounds
    anchors = []
    for x in np.arange(xmin, xmax, spacing):
        for y in np.arange(ymin, ymax, spacing):
            sample = Point(x, y)
            snapped = nearest_points(sample, open_road)[1]
            xy = np.array([snapped.x, snapped.y])
            if sample.distance(snapped) <= spacing and all(np.linalg.norm(xy-p) >= spacing*.55 for p in anchors):
                anchors.append(xy)
    if not anchors:
        raise ValueError("No reachable road-space anchors in the capture grid")
    return anchors
