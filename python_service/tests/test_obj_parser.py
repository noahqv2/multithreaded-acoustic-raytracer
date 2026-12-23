from python_service.obj_parser import load_obj_triangles
from python_service.paths import DATA_DIR

SQUARE = "v 0 0 0\nv 1 0 0\nv 1 1 0\nv 0 1 0\n"
TWO_TRIANGLES = [
    [[0, 0, 0], [1, 0, 0], [1, 1, 0]],
    [[0, 0, 0], [1, 1, 0], [0, 1, 0]],
]


def parse(tmp_path, face):
    path = tmp_path / "square.obj"
    path.write_text(SQUARE + face)
    return load_obj_triangles(path)


def test_quad_becomes_two_triangles(tmp_path):
    assert parse(tmp_path, "f 1/1/1 2/2/1 3/3/1 4/4/1\n") == TWO_TRIANGLES


def test_negative_indices_count_from_the_end(tmp_path):
    assert parse(tmp_path, "f -4 -3 -2 -1\n") == TWO_TRIANGLES


def test_bundled_room_has_twelve_triangles():
    assert len(load_obj_triangles(DATA_DIR / "room.obj")) == 12
