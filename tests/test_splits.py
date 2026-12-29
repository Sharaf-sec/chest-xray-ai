import numpy as np
import pytest

pytest.importorskip("sklearn")
from splits import calibration_half, groups_for, patient_id, train_val_indices  # noqa: E402


def test_patient_ids():
    assert patient_id("PNEUMONIA/person12_bacteria_40.jpeg") == "person12"
    assert patient_id("NORMAL/IM-0115-0001.jpeg") == "IM-0115"
    assert patient_id("NORMAL/NORMAL2-IM-0115-0001-0002.jpeg") == "NORMAL2-IM-0115"
    with pytest.raises(ValueError):
        patient_id("PNEUMONIA/other.jpeg")


def test_shared_files_merge_patients():
    g = groups_for(["person1_virus_1", "person2_virus_2", "person3_virus_3"], ["a", "a", "b"])
    assert g[0] == g[1] != g[2]


def test_no_patient_on_both_sides():
    paths = [f"PNEUMONIA/person{i // 3}_virus_{i}.jpeg" for i in range(300)]
    paths += [f"NORMAL/IM-{i // 2:04d}-0001.jpeg" for i in range(200)]
    y = np.array([1] * 300 + [0] * 200)
    train, val = train_val_indices(paths, [str(i) for i in range(500)], y)
    assert not {patient_id(paths[i]) for i in train} & {patient_id(paths[i]) for i in val}
    assert len(train) + len(val) == 500


def test_calibration_half_keeps_patients_together():
    paths = [f"PNEUMONIA/person{i // 3}_virus_{i}.jpeg" for i in range(90)]
    paths += [f"NORMAL/IM-{i // 2:04d}-0001.jpeg" for i in range(60)]
    half = calibration_half(paths)
    ids = np.array([patient_id(p) for p in paths])
    assert not set(ids[half]) & set(ids[~half])
    assert half[:90].sum() == 45 and half[90:].sum() == 30
