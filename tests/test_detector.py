import unittest

from app.detector import class_map_from_names


class ClassMapTests(unittest.TestCase):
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
