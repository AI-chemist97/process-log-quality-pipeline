"""시간 순서를 지킨 분할 + 학습 구간에서만 적합하는 전처리.

검증에서 반복되는 두 가지 실수를 막는다.

1. 행을 무작위로 섞어 나누기
   → 같은 로트, 같은 시점의 웨이퍼가 학습과 평가에 동시에 들어간다.
   → 미래 구간까지 학습에 섞여 성능이 낙관적으로 나온다.
2. 전처리를 전체 데이터로 먼저 적합하기
   → 결측 대체값·스케일·특성 선택이 평가 데이터의 분포를 미리 본다.

그래서 이 모듈은 (a) 로트 단위로 시간을 따라 train → val → test를 자르고,
(b) 결측 대체·표준화·특성 선택을 모두 train에만 적합한다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.feature_selection import mutual_info_regression
from sklearn.preprocessing import StandardScaler


@dataclass
class SplitSummary:
    """분할 결과 요약."""

    rows: dict[str, int]
    groups: dict[str, int]
    time_range: dict[str, tuple[pd.Timestamp, pd.Timestamp]] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "rows": self.rows,
            "groups": self.groups,
            "time_range": {
                k: (str(v[0]), str(v[1])) for k, v in self.time_range.items()
            },
        }


def time_ordered_split(
    df: pd.DataFrame,
    time_column: str = "event_time",
    group_column: str = "lot_id",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitSummary]:
    """로트 단위로 시간을 따라 train/val/test를 자른다.

    한 로트의 웨이퍼가 여러 구간에 걸치지 않도록 로트 단위로 나눈다.
    로트는 첫 측정 시각 순으로 정렬해 앞에서부터 배정하므로, 학습 구간의
    시각은 항상 검증·평가 구간보다 앞선다.
    """
    if not 0 < val_ratio < 1 or not 0 < test_ratio < 1:
        raise ValueError("val_ratio and test_ratio must be between 0 and 1")
    if val_ratio + test_ratio >= 1:
        raise ValueError("val_ratio + test_ratio must be < 1")

    ordered_groups = (
        df.groupby(group_column, sort=False)[time_column].min().sort_values(kind="mergesort").index.tolist()
    )
    n_groups = len(ordered_groups)
    if n_groups < 3:
        raise ValueError("need at least 3 groups to split")

    n_val = max(1, int(round(n_groups * val_ratio)))
    n_test = max(1, int(round(n_groups * test_ratio)))
    n_train = n_groups - n_val - n_test
    if n_train < 1:
        raise ValueError("not enough groups for a train split")

    train_groups = ordered_groups[:n_train]
    val_groups = ordered_groups[n_train : n_train + n_val]
    test_groups = ordered_groups[n_train + n_val :]

    train = df[df[group_column].isin(train_groups)].copy()
    val = df[df[group_column].isin(val_groups)].copy()
    test = df[df[group_column].isin(test_groups)].copy()

    summary = SplitSummary(
        rows={"train": len(train), "val": len(val), "test": len(test)},
        groups={"train": len(train_groups), "val": len(val_groups), "test": len(test_groups)},
        time_range={
            "train": (train[time_column].min(), train[time_column].max()),
            "val": (val[time_column].min(), val[time_column].max()),
            "test": (test[time_column].min(), test[time_column].max()),
        },
    )

    checks = assert_no_leakage(train, val, test, time_column=time_column, group_column=group_column)
    if not all(checks.values()):
        raise AssertionError(f"leakage check failed: {checks}")
    return train, val, test, summary


def assert_no_leakage(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: pd.DataFrame,
    time_column: str = "event_time",
    group_column: str = "lot_id",
) -> dict[str, bool]:
    """분할에 미래 정보·그룹 중복이 없는지 확인한다.

    반환값이 전부 True여야 한다. 테스트에서도 이 함수를 그대로 쓴다.
    """
    return {
        "non_empty": all(len(part) > 0 for part in (train, val, test)),
        "train_before_val": bool(train[time_column].max() <= val[time_column].min()),
        "val_before_test": bool(val[time_column].max() <= test[time_column].min()),
        "groups_disjoint": not (
            set(train[group_column]) & set(val[group_column])
            or set(val[group_column]) & set(test[group_column])
            or set(train[group_column]) & set(test[group_column])
        ),
    }


def random_row_split(
    df: pd.DataFrame,
    test_ratio: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """비교용: 행을 무작위로 섞어 나누는 흔한(그리고 위험한) 방식."""
    shuffled = df.sample(frac=1.0, random_state=random_state)
    n_test = max(1, int(round(len(shuffled) * test_ratio)))
    return shuffled.iloc[n_test:].copy(), shuffled.iloc[:n_test].copy()


class LeakageSafePreprocessor:
    """결측 대체 → 표준화 → 특성 선택을 train에만 적합하는 전처리기."""

    def __init__(
        self,
        feature_columns: list[str],
        target_column: str = "thickness_nm",
        n_features: int = 8,
        random_state: int = 42,
        max_rows_for_selection: int = 20_000,
    ) -> None:
        self.feature_columns = list(feature_columns)
        self.target_column = target_column
        self.n_features = n_features
        self.random_state = random_state
        # 특성 순위 추정은 kNN 기반이라 수십만 행에서는 느리다. 학습 데이터에서
        # 최대 2만 행만 표집해 추정한다(중복이 남아 있어도 순위는 거의 같다).
        self.max_rows_for_selection = max_rows_for_selection

        self.medians_: pd.Series | None = None
        self.scaler_: StandardScaler | None = None
        self.mutual_info_: dict[str, float] = {}
        self.selected_features_: list[str] = []
        self.fit_rows_: int = 0
        self.fit_time_range_: tuple[pd.Timestamp, pd.Timestamp] | None = None

    def _impute(self, df: pd.DataFrame) -> pd.DataFrame:
        if self.medians_ is None:
            raise RuntimeError("fit() must be called before transform()")
        return df[self.feature_columns].fillna(self.medians_)

    def fit(self, train: pd.DataFrame, time_column: str = "event_time") -> "LeakageSafePreprocessor":
        """train 구간만 보고 중앙값·평균/표준편차·특성 순위를 정한다."""
        if train[self.target_column].isna().any():
            raise ValueError("train target contains NaN; drop or fill before fitting")

        self.medians_ = train[self.feature_columns].median()
        imputed = self._impute(train)
        self.scaler_ = StandardScaler().fit(imputed)

        scaled = self.scaler_.transform(imputed)
        y = train[self.target_column].to_numpy()
        if len(train) > self.max_rows_for_selection:
            rng = np.random.default_rng(self.random_state)
            picked = rng.choice(len(train), size=self.max_rows_for_selection, replace=False)
            mi_input, mi_target = scaled[picked], y[picked]
        else:
            mi_input, mi_target = scaled, y
        mi = mutual_info_regression(mi_input, mi_target, random_state=self.random_state)
        order = np.argsort(mi)[::-1][: self.n_features]

        self.mutual_info_ = {
            name: float(score) for name, score in zip(self.feature_columns, mi)
        }
        self.selected_features_ = [self.feature_columns[i] for i in order]
        self.fit_rows_ = len(train)
        if time_column in train.columns:
            self.fit_time_range_ = (train[time_column].min(), train[time_column].max())
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """train에서 정한 기준으로만 변환한다."""
        if self.scaler_ is None:
            raise RuntimeError("fit() must be called before transform()")
        scaled = self.scaler_.transform(self._impute(df))
        index = [self.feature_columns.index(c) for c in self.selected_features_]
        return scaled[:, index]

    def describe(self) -> dict:
        """면접에서 바로 설명할 수 있게 적합 근거를 남긴다."""
        return {
            "fit_rows": self.fit_rows_,
            "fit_time_range": (
                str(self.fit_time_range_[0]) if self.fit_time_range_ else None,
                str(self.fit_time_range_[1]) if self.fit_time_range_ else None,
            ),
            "selected_features": list(self.selected_features_),
            "top_mutual_info": dict(
                sorted(self.mutual_info_.items(), key=lambda x: x[1], reverse=True)[:5]
            ),
        }
