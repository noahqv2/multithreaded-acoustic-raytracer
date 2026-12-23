import json
from pathlib import Path


def load_obj_triangles(obj_path: Path) -> list:
    """Reads an .obj file as triangles of three [x, y, z] corners.

    Faces with more than three corners are split into a triangle fan.
    """
    vertices = []
    triangles = []

    with obj_path.open(encoding="utf-8") as file:
        for line in file:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v":
                vertices.append([float(value) for value in parts[1:4]])
            elif parts[0] == "f":
                # "7/1/3" means vertex/texture/normal; only the vertex matters here
                indices = [int(corner.split("/")[0]) for corner in parts[1:]]
                # OBJ counts from 1; negative indices count back from the latest vertex
                corners = [vertices[i - 1 if i > 0 else i] for i in indices]
                for second, third in zip(corners[1:], corners[2:]):
                    triangles.append([corners[0], second, third])
    return triangles


def export_room_geometry(obj_path: Path, out_path: Path) -> int:
    """Converts an .obj file to room_geometry.json and returns the triangle count."""
    triangles = [
        {"v0": v0, "v1": v1, "v2": v2} for v0, v1, v2 in load_obj_triangles(obj_path)
    ]
    out_path.write_text(json.dumps({"triangles": triangles}, indent=2), encoding="utf-8")
    return len(triangles)
