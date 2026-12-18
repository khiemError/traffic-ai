import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app.detector import available_models, class_map_from_names


class ClassMapTests(unittest.TestCase):
    def test_model_menu_excludes_archived_and_retired_files(self):
        with TemporaryDirectory() as folder, patch("app.detector.MODEL_DIR", Path(folder)):
            root = Path(folder)
            (root / "archive").mkdir()
            (root / "archive" / "old.pt").touch()
            for name in ("vn5_label_review.pt", "vn5_minibus_v8n.pt", "vn5_ua_detrac39.pt",
                         "custom.pt", "vn5_v8n_e50.pt"):
                (root / name).touch()
            self.assertEqual(available_models(), ["vn5_v8n_e50.pt", "custom.pt"])

    def test_coco_ids_are_detected_from_names(self):
        names = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}
        self.assertEqual(
            class_map_from_names(names),
            {1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"},
        )

    def test_fine_tuned_five_class_ids_are_detected_from_names(self):
        names = ["bicycle", "car", "motorbike", "bus", "truck"]
        self.assertEqual(
            class_map_from_names(names),
            {0: "bicycle", 1: "car", 2: "motorcycle", 3: "bus", 4: "truck"},
        )

    def test_vietnamese_names_are_normalised(self):
        self.assertEqual(
            class_map_from_names({3: "Xe máy", 4: "xe tải"}),
            {3: "motorcycle", 4: "truck"},
        )


if __name__ == "__main__":
    unittest.main()
