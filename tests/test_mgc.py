import numpy as np
import pytest

from mgc import cnn, data, probe, stats

INDEX = """## header
blues.00000.wav ::: John Lee Hooker ::: Boom
blues.00001.wav ::: John Lee Hooker :::
blues.00002.wav ::: Robert Johnson ::: Cross Road Blues
jazz.00001.wav :::  :::
jazz.00054.wav ::: Somebody ::: Broken file
"""


@pytest.fixture
def folder(tmp_path):
    (tmp_path / "GTZANindex.txt").write_text(INDEX)
    (tmp_path / "train_filtered.txt").write_text("blues/blues.00000.wav\njazz/jazz.00054.wav\n")
    (tmp_path / "valid_filtered.txt").write_text("blues/blues.00002.wav\n")
    (tmp_path / "test_filtered.txt").write_text("jazz/jazz.00001.wav\n")
    return tmp_path


def test_table(folder):
    table = {clip.id: clip for clip in data.clips(folder)}
    assert "jazz.00054" not in table
    assert table["blues.00000"].split == "train" and table["blues.00001"].split == ""
    assert table["blues.00000"].group == table["blues.00001"].group == "john lee hooker"
    assert table["jazz.00001"].group == "unknown jazz"
    assert data.shared_artists(list(table.values())) == set()


def test_an_artist_on_two_sides_is_found(folder):
    (folder / "test_filtered.txt").write_text("blues/blues.00001.wav\n")
    assert data.shared_artists(data.clips(folder)) == {"john lee hooker"}


def test_a_changed_file_is_refused(folder):
    with pytest.raises(ValueError, match="not the file"):
        data.fetch(folder)


def pieces(songs=60, artists=20):
    y = np.arange(songs) % 2
    artist = np.array([f"{genre}-{i % artists}" for i, genre in enumerate(y)])
    return np.repeat(y, 10), np.repeat(np.arange(songs), 10), np.repeat(artist, 10)


@pytest.mark.parametrize("way", cnn.WAYS)
def test_what_each_way_keeps_apart(way):
    y, song, artist = pieces()
    seen = np.zeros(len(y), int)
    song_leaks = artist_leaks = 0
    for fit, held in cnn.folds(way, y, song, artist, seed=0):
        seen[held] += 1
        song_leaks += len(set(song[fit]) & set(song[held]))
        artist_leaks += len(set(artist[fit]) & set(artist[held]))
    assert (seen == 1).all()
    assert (song_leaks > 0) == (way == "pieces")
    assert (artist_leaks == 0) == (way == "artists")


def test_the_network_is_the_one_of_2025():
    torch = pytest.importorskip("torch")
    net = cnn.network(10)
    assert net(torch.zeros(2, 1, 128, 128)).shape == (2, 10)
    assert sum(p.numel() for p in net.parameters()) == 103_722


def test_the_choice_finds_the_layer_with_the_genre():
    rng = np.random.default_rng(0)
    y = np.arange(90) % 3
    groups = np.array([f"{genre}-{i // 9}" for i, genre in enumerate(y)])
    noise = rng.normal(size=(90, 3, 4, 6)).astype("float32")
    noise[:, :, 2, :3] += 4 * np.eye(3)[y][:, None]
    choice = probe.choose({"a": noise, "b": rng.normal(size=(90, 3, 1, 6))}, y, groups, log=lambda *_: None)
    assert choice["singles"]["a"]["layer"] == 2 and "a" in choice["best"]
    assert choice["scores"]["a"] > 0.9


def test_interval_counts_artists_not_songs():
    right = np.repeat([1, 0, 1, 1], 25).astype(bool)
    few = stats.bootstrap(right, np.repeat(np.arange(4), 25))
    many = stats.bootstrap(right, np.arange(100))
    assert few[0] < many[0] <= 0.75 <= many[1] <= few[1]


def test_mcnemar():
    a = np.array([True] * 10 + [False] * 5)
    assert stats.mcnemar(a, a) == 1.0
    assert stats.mcnemar(np.ones(8, bool), np.zeros(8, bool)) == pytest.approx(2 / 2**8)
