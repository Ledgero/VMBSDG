import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from eval.test_mega1500 import load_scenes


class PortableMegaDepthTests(unittest.TestCase):
    def test_archive_layout_is_explicit_and_numeric_pair_ids_are_normalized(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            images = root / "images"
            images.mkdir()
            (images / "a.jpg").touch()
            (images / "b.jpg").touch()
            source = root / "split.npz"
            np.savez(source, image_paths=["a.jpg", "b.jpg"], poses=[np.eye(4)] * 2,
                     intrinsics=[np.eye(3)] * 2, pair_infos=[[[0., 1.], [0.4, 0.0]]])
            self.assertEqual(load_scenes(images, [source])[0]["pair_infos"], [((0, 1),)])
            converted = root / "official-style.npz"
            with np.load(source) as archive, converted.open("wb") as file:
                pickle.dump(dict(archive), file)
            self.assertEqual(load_scenes(images, [converted])[0]["pair_infos"], [((0, 1),)])
            (images / "b.jpg").unlink()
            with self.assertRaisesRegex(FileNotFoundError, "b.jpg"):
                load_scenes(images, [source])
