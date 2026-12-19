import pandas as pd
import pytest
import torch

from bcd.data.breakhis import (
    assert_no_patient_leakage,
    build_manifest,
    parse_filename,
    split_manifest,
)
from bcd.data.dataset import HistologyDataset, eval_transforms, train_transforms


@pytest.mark.parametrize(
    ("name", "label", "subtype", "patient", "mag"),
    [
        ("SOB_B_TA-14-4659-40-001.png", 0, "TA", "14-4659", "40X"),
        ("SOB_M_DC-14-11031-200-001.png", 1, "DC", "14-11031", "200X"),
        ("SOB_B_A-14-22549AB-40-013.png", 0, "A", "14-22549AB", "40X"),
        ("SOB_M_MC-14-13418DE-400-007.png", 1, "MC", "14-13418DE", "400X"),
    ],
)
def test_parse_real_breakhis_names(name, label, subtype, patient, mag):
    meta = parse_filename(name)
    assert (meta["label"], meta["subtype"], meta["patient_id"], meta["magnification"]) == (label, subtype, patient, mag)


def test_non_breakhis_files_are_ignored():
    assert parse_filename("thumbs.png") is None


def test_manifest_filters_magnification(data_root):
    df = build_manifest(data_root, "40X")
    assert set(df.magnification) == {"40X"}
    assert len(build_manifest(data_root, "all")) == 2 * len(df)


def test_missing_root_has_helpful_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="make data"):
        build_manifest(tmp_path / "nope")


def test_patient_split_has_no_leakage_and_both_classes(data_root):
    df = split_manifest(build_manifest(data_root), "patient", 0.2, 0.25, seed=1)
    assert_no_patient_leakage(df)
    for split in ("train", "val", "test"):
        assert set(df[df.split == split].label) == {0, 1}, split


def test_image_split_is_stratified(data_root):
    df = split_manifest(build_manifest(data_root), "image", 0.2, 0.2, seed=1)
    assert set(df.split) == {"train", "val", "test"}
    assert df[df.split == "test"].label.nunique() == 2


def test_leakage_detector_catches_shared_patient():
    df = pd.DataFrame({"patient_id": ["p1", "p1"], "split": ["train", "test"]})
    with pytest.raises(AssertionError):
        assert_no_patient_leakage(df)


def test_dataset_and_transforms(data_root):
    df = build_manifest(data_root).head(4)
    for tf in (train_transforms(64, 72), eval_transforms(64, 72)):
        x, y = HistologyDataset(df, tf)[0]
        assert x.shape == (3, 64, 64) and x.dtype == torch.float32 and y in (0, 1)
