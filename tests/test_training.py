from training.prepare_dataset import ALIASES, norm


def test_dataset_class_names_accept_vietnamese_diacritics():
    assert ALIASES[norm("Xe máy")] == "motorcycle"
    assert ALIASES[norm("Xe tải")] == "truck"
    assert ALIASES[norm("Xe đạp")] == "bicycle"


def test_dataset_class_names_accept_common_model_aliases():
    assert ALIASES[norm("motor-bike")] == "motorcycle"
    assert ALIASES[norm("  CAR  ")] == "car"
