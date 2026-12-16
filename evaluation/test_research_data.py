import numpy as np

from framework.data.research_data import prepare, prevent_duplicate_crossing, stratified_cap, temporal_partitions


def test_prepare_cleans_feature_arrays_under_copy_on_write_pandas(tmp_path):
    # Synthetic two-class capture (never the real dataset). With one shared feature dtype, pandas 3
    # returns a read-only array from to_numpy(), so the in-place NaN and signed-zero cleanup must run on a copy.
    rows = ["label1,label4,timestamp_start,timestamp_end,device_name,network_a,network_b"]
    for k, (binary, fine) in enumerate([("benign", "benign"), ("attack", "ddos")]):
        for i in range(40):
            a = "inf" if i == 0 else ("-0.0" if i == 1 else str(i))
            rows.append(f"{binary},{fine},2026-01-01T00:{i:02d}:00Z,2026-01-01T00:{i:02d}:30Z,d{k},{a},{2 * i + k}.5")
    source = tmp_path / "capture.csv"
    source.write_text("\n".join(rows) + "\n", encoding="utf-8")
    (tmp_path / "artifacts").mkdir()
    prepare(source, tmp_path / "prepared", tmp_path / "artifacts")
    train = np.load(tmp_path / "prepared" / "X_train.npy")
    assert np.isnan(train[:, 0]).sum() == 2  # each class's inf became NaN
    zeros = train[train == 0]
    assert len(zeros) and not np.signbit(zeros).any()  # -0.0 canonicalised to 0.0


def test_overlapping_windows_do_not_cross_temporal_boundaries():
    labels = np.repeat([0, 1], 100)
    starts = np.tile(np.arange(100), 2)
    ends = starts + 4
    split, _ = temporal_partitions(labels, starts, ends)
    for label in [0, 1]:
        assert ends[(labels == label) & (split == 0)].max() < starts[(labels == label) & (split == 1)].min()
        assert ends[(labels == label) & (split == 1)].max() < starts[(labels == label) & (split == 2)].min()
    assert (split == -1).any()


def test_feature_duplicates_are_excluded_from_later_splits():
    split, count = prevent_duplicate_crossing(np.array([0, 1, 2, 1, -1]), np.array([5, 5, 7, 7, 8]))
    np.testing.assert_equal(split, [0, -1, -1, 1, -1])
    assert count == 2


def test_stratified_cap_retains_rare_class_and_is_deterministic():
    labels = np.array([0] * 1000 + [1] * 2 + [2])
    ids = np.arange(len(labels))
    a = stratified_cap(ids, labels, 30, 42)
    b = stratified_cap(ids, labels, 30, 42)
    np.testing.assert_equal(a, b)
    assert len(a) == 30 and set(labels[a]) == {0, 1, 2}
