"""파이프라인 핵심 동작 검증.

    pytest -q
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.deduplicator import deduplicate, normalize_event_time
from src.features import BASE_FEATURES, build_rolling_features, feature_columns
from src.leakage_safe_split import (
    LeakageSafePreprocessor,
    assert_no_leakage,
    time_ordered_split,
)
from src.ood_detector import OODDetector
from src.synthetic import (
    attach_maintenance,
    corrupt_event_time,
    make_out_of_range_rows,
    make_process_log,
)

TARGET = "thickness_nm"


@pytest.fixture(scope="module")
def log_frames():
    """작은 합성 로그: 기준 80행 → 정비 이력 5배 복제 → 타임스탬프 표기 혼재."""
    base = make_process_log(n_lots=8, wafers_per_lot=10, seed=1)
    joined = attach_maintenance(base, rows_per_chamber=5, seed=2)
    raw = corrupt_event_time(joined, seed=3)
    normalized, ts_report = normalize_event_time(raw)
    return base, raw, normalized, ts_report


@pytest.fixture(scope="module")
def feature_frame():
    base = make_process_log(n_lots=80, wafers_per_lot=12, seed=5)
    frame = build_rolling_features(base, BASE_FEATURES)
    return frame, feature_columns(frame, BASE_FEATURES)


def test_timestamp_formats_collapse_to_one_instant():
    frame = pd.DataFrame(
        {
            "event_time": [
                "2026-01-05 08:00:00",
                "2026/01/05 08:00:00",
                "2026-01-05T08:00:00+09:00",
            ]
        }
    )
    out, report = normalize_event_time(frame)
    assert out["event_time"].nunique() == 1
    assert report.unparsable == 0
    assert report.formats["ISO8601"] == 1
    assert report.formats["slash"] == 1


def test_unparsable_timestamp_is_dropped():
    frame = pd.DataFrame({"event_time": ["2026-01-05 08:00:00", "N/A", ""]})
    out, report = normalize_event_time(frame)
    assert report.unparsable == 2
    assert len(out) == 1


def test_join_fanout_is_detected_and_removed(log_frames):
    base, raw, normalized, _ = log_frames
    assert len(raw) == len(base) * 5

    result = deduplicate(normalized, normalize=False)

    assert result.report.key_column == "log_id"
    assert result.report.repeat_factor == pytest.approx(5.0, rel=0.02)
    assert set(result.report.payload_columns) == {"maint_id", "maint_date", "technician"}
    assert len(result.data) == len(base)
    assert result.data["log_id"].duplicated().sum() == 0
    # 측정값은 그대로 보존된다
    assert np.allclose(
        np.sort(result.data["thickness_nm"].to_numpy()),
        np.sort(base["thickness_nm"].to_numpy()),
    )
    # 조인으로 붙은 컬럼은 정리 후 남지 않는다
    assert not {"maint_id", "maint_date", "technician"} & set(result.data.columns)


def test_rolling_features_do_not_cross_lot_boundary(feature_frame):
    frame, _ = feature_frame
    first_rows = frame.sort_values(["event_time"]).groupby("lot_id").head(1)
    for column in ["chamber_temp_c_lot_mean3", "dep_time_sec_lot_mean3"]:
        assert first_rows[column].isna().all(), column

    lot = sorted(frame["lot_id"].unique())[1]
    part = frame[frame["lot_id"] == lot].sort_values("event_time")
    expected = part["chamber_temp_c"].iloc[:2].mean()
    assert part["chamber_temp_c_lot_mean3"].iloc[2] == pytest.approx(expected)


def test_time_split_has_zero_leakage(feature_frame):
    frame, _ = feature_frame
    train, val, test, summary = time_ordered_split(frame, val_ratio=0.2, test_ratio=0.2)

    checks = assert_no_leakage(train, val, test)
    assert all(checks.values()), checks
    assert train["event_time"].max() <= val["event_time"].min()
    assert val["event_time"].max() <= test["event_time"].min()
    assert not set(train["lot_id"]) & set(test["lot_id"])
    assert len(train) + len(val) + len(test) == len(frame)
    assert summary.groups["train"] + summary.groups["val"] + summary.groups["test"] == 80


def test_preprocessor_uses_train_statistics_only(feature_frame):
    frame, features = feature_frame
    train, val, test, _ = time_ordered_split(frame, val_ratio=0.2, test_ratio=0.2)
    prep = LeakageSafePreprocessor(features, target_column=TARGET, n_features=4).fit(train)

    assert prep.fit_rows_ == len(train)
    pd.testing.assert_series_equal(prep.medians_, train[features].median())
    assert len(prep.selected_features_) == 4
    assert set(prep.selected_features_) <= set(features)

    train_mean = train[features].fillna(prep.medians_).to_numpy().mean(axis=0)
    assert np.allclose(prep.scaler_.mean_, train_mean)

    # 평가 데이터를 크게 바꿔도 train에서 정한 기준은 변하지 않는다
    changed = test.copy()
    changed[features[0]] = 1e6
    prep.transform(changed)
    assert np.allclose(prep.scaler_.mean_, train_mean)


def test_ood_flags_out_of_range_inputs(feature_frame):
    frame, features = feature_frame
    train, _, _, _ = time_ordered_split(frame, val_ratio=0.2, test_ratio=0.2)
    detector = OODDetector(features, level=0.99).fit(train)

    bad = make_out_of_range_rows(train, n_rows=25, seed=9)
    flagged = detector.score(bad)
    assert flagged["is_ood"].all()
    assert flagged["is_out_of_range"].all()

    normal = detector.score(train.sample(300, random_state=1))
    assert normal["is_ood"].mean() < 0.05


def test_ood_catches_joint_shift_inside_single_feature_range(feature_frame):
    """값 하나하나는 학습 범위 안이지만 여러 센서가 동시에 어긋난 경우."""
    frame, features = feature_frame
    train, _, _, _ = time_ordered_split(frame, val_ratio=0.2, test_ratio=0.2)
    detector = OODDetector(features, level=0.99).fit(train)

    corner = train[features].quantile(0.995).to_frame().T
    corner = pd.concat([corner] * 20, ignore_index=True)
    scored = detector.score(corner)

    assert not scored["is_out_of_range"].any()  # 범위 검사로는 안 걸린다
    assert scored["is_ood"].mean() >= 0.9  # 다변량 거리로는 걸린다
