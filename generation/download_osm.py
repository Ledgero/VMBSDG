"""Fetch a small OpenStreetMap XML extract by lon/lat bounding box."""

import argparse
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen
import xml.etree.ElementTree as ET

API = "https://api.openstreetmap.org/api/0.6/map"


def fetch_snapshot(bounds, output):
    west, south, east, north = bounds
    if not (-180 <= west < east <= 180 and -80 <= south < north <= 84
            and (east - west) * (north - south) <= .01):
        raise ValueError("Use an ordered west south east north bounding box in a small UTM-compatible area")
    url = f"{API}?{urlencode({'bbox': ','.join(map(str, bounds))})}"
    request = Request(url, headers={"User-Agent": "SynLoc-GIS-demo/1.0 (Ledgero/VMBSDG)"})
    with urlopen(request, timeout=45) as response:
        document = ET.parse(response).getroot()
    save_snapshot(document, output, url)


def save_snapshot(document, output, source_url):
    if document.tag != "osm" or document.find("bounds") is None:
        raise ValueError("Source did not return an OpenStreetMap map extract")
    document.set("source_url", source_url)
    for element in document:
        for key in ("user", "uid", "changeset"):
            element.attrib.pop(key, None)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as file:
        ET.ElementTree(document).write(file, encoding="utf-8", xml_declaration=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bbox", type=float, nargs=4, required=True, metavar=("W", "S", "E", "N"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fetch_snapshot(args.bbox, args.output)


if __name__ == "__main__":
    main()
