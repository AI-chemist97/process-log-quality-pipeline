"""로그에서 모델 입력(특성)을 만드는 단계.

중복이 남아 있으면 이 단계가 그대로 배로 느려진다. 전처리 시간이 24시간에서
2시간으로 줄었다는 이야기의 실제 병목이 여기(그룹별 롤링 집계)였다.
"""

from __future__ import annotations

import pandas as pd

BASE_FEATURES = [
    "chamber_temp_c",
    "chamber_pressure_torr",
    "gas_flow_sccm",
    "rf_power_w",
    "dep_time_sec",
]


def build_rolling_features(
    df: pd.DataFrame,
    sensor_columns: list[str] | None = None,
    time_column: str = "event_time",
    group_column: str = "lot_id",
    window: int = 3,
) -> pd.DataFrame:
    """로트 안에서 직전 웨이퍼들의 센서 평균을 붙인다.

    같은 로트 안에서 센서가 서서히 흔들리는 것을 잡기 위한 특성이다.
    현재 웨이퍼 값을 쓰지 않도록 `shift(1)`을 먼저 적용하고, 롤링도 로트 안에서만
    계산한다(로트 경계를 넘어 이전 로트 값을 끌어오면 그 자체가 누수다).
    """
    sensor_columns = sensor_columns or BASE_FEATURES
    out = df.sort_values([group_column, time_column]).copy()

    for column in sensor_columns:
        previous = out.groupby(group_column, sort=False)[column].shift(1)
        rolled = (
            previous.groupby(out[group_column], sort=False)
            .rolling(window, min_periods=1)
            .mean()
            .reset_index(level=0, drop=True)
            .sort_index()
        )
        out[f"{column}_lot_mean{window}"] = rolled.to_numpy()
    return out.sort_values(time_column).reset_index(drop=True)


def feature_columns(df: pd.DataFrame, sensor_columns: list[str] | None = None, window: int = 3) -> list[str]:
    """모델에 넣을 특성 컬럼 목록(원본 센서 + 롤링 평균)."""
    sensor_columns = sensor_columns or BASE_FEATURES
    rolling = [f"{c}_lot_mean{window}" for c in sensor_columns]
    return [c for c in sensor_columns + rolling if c in df.columns]
