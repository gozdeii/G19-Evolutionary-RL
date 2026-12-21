"""
maps.py - Egitim ve test haritalari

TRAIN_MAPS: GA ve parametre ayari SADECE bunlarla yapilir.
TEST_MAPS : Hic gorulmemis haritalar. Sadece en sonda, genelleme olcmek icin kullanilir.
Boylece "ezberledi mi, yoksa gercekten iyi ayar mi buldu?" sorusunu cevaplayabiliriz.
"""

from evorl.env import GridWorld

TRAIN_LAYOUTS = {
    "train_1": [
        "S.....",
        ".##.#.",
        "...H..",
        ".#..#.",
        ".H.#..",
        "...#.G",
    ],
    "train_2": [
        "S..#...",
        ".#.#.H.",
        ".#...#.",
        ".##H.#.",
        "...#...",
        ".H...#.",
        "..#...G",
    ],
    "train_3": [
        "S...H...",
        "###.#.#.",
        "....#.#.",
        ".##...#.",
        ".#..H.#.",
        ".#.####.",
        ".#.H....",
        "...#...G",
    ],
    "train_4": [
        "S.#....",
        "..#.##.",
        "H...#..",
        ".##.#.#",
        "....H..",
        ".#.##..",
        ".#....G",
    ],
}

TEST_LAYOUTS = {
    "test_1": [
        "S...#.",
        ".##...",
        ".H..#.",
        "..#.#H",
        "#...#.",
        "..H..G",
    ],
    "test_2": [
        "S.....#",
        "####.#.",
        "...H...",
        ".#####.",
        ".....#.",
        "H##.#..",
        "......G",
    ],
    "test_3": [
        "S.#.....",
        "..#.##.#",
        "H...#H.#",
        ".##.#..#",
        "....#.##",
        ".##...#.",
        "..#H#...",
        "#.....#G",
    ],
    "test_4": [
        "S......",
        "#####..",
        "...H#..",
        ".#....#",
        ".#.####",
        ".#...H.",
        "...#..G",
    ],
}


# Haritalari GridWorld nesnelerine cevirir
def make_maps(layouts, slip=0.2):
    return [GridWorld(layout, slip=slip, name=name) for name, layout in layouts.items()]


def train_maps(slip=0.2):
    return make_maps(TRAIN_LAYOUTS, slip)


def test_maps(slip=0.2):
    return make_maps(TEST_LAYOUTS, slip)
