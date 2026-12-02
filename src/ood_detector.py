"""학습 범위 밖 입력 진단.

모델은 학습한 범위 안의 입력에서만 믿을 수 있다. 센서가 물리적 범위를 벗어나거나
(온도 980도, 압력 -1.2 torr), 값 하나하나는 정상 범위지만 여러 센서가 동시에
어긋나면(다변량 이탈) 예측값은 조용히 틀린다. 그래서 예측 전에 두 가지를 본다.

1. 범위 검사: 학습 구간의 최소·최대에서 IQR의 일정 비율만큼 여유를 둔 경계
2. 마할라노비스 거리: 센서들 사이의 상관관계까지 반영한 거리

둘 중 하나라도 걸리면 `is_ood=True`로 표시하고, 왜 걸렸는지 이유를 남긴다.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import chi2


@dataclass
class OODSummary:
    """진단 결과 요약."""

    n_rows: int
    n_flagged: int
    threshold: float
    range_violations: dict[str, int] = field(default_factory=dict)

    @property
    def flagged_ratio(self) -> float:
        return 0.0 if self.n_rows == 0 else self.n_flagged / self.n_rows

    def as_dict(self) -> dict:
        return {
            "n_rows": self.n_rows,
            "n_flagged": self.n_flagged,
            "flagged_ratio": round(self.flagged_ratio, 4),
            "threshold": round(self.threshold, 3),
            "range_violations": self.range_violations,
        }


class OODDetector:
    """범위 검사 + 마할라노비스 거리로 학습 범위 밖 입력을 표시한다."""

    def __init__(
        self,
        feature_columns: list[str],
        level: float = 0.995,
        range_margin: float = 0.1,
    ) -> None:
        self.feature_columns = list(feature_columns)
        self.level = level
        self.range_margin = range_margin

        self.medians_: pd.Series | None = None
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.cov_inv_: np.ndarray | None = None
        self.lower_: pd.Series | None = None
        self.upper_: pd.Series | None = None
        self.threshold_: float = float("nan")
        self.chi2_threshold_: float = float("nan")

    def _matrix(self, df: pd.DataFrame) -> np.ndarray:
        if self.medians_ is None:
            raise RuntimeError("fit() must be called before scoring")
        values = df[self.feature_columns].astype(float).fillna(self.medians_)
        return values.to_numpy()

    def _mahalanobis(self, matrix: np.ndarray) -> np.ndarray:
        centered = (matrix - self.mean_) / self.std_
        return np.sqrt(np.einsum("ij,jk,ik->i", centered, self.cov_inv_, centered))

    def fit(self, df: pd.DataFrame) -> "OODDetector":
        """정상 구간(학습 데이터)의 분포로 경계와 거리 기준을 정한다."""
        raw = df[self.feature_columns].astype(float)
        self.medians_ = raw.median()
        matrix = raw.fillna(self.medians_).to_numpy()

        self.mean_ = matrix.mean(axis=0)
        std = matrix.std(axis=0, ddof=1)
        self.std_ = np.where(std == 0, 1.0, std)
        covariance = np.cov((matrix - self.mean_) / self.std_, rowvar=False)
        self.cov_inv_ = np.linalg.pinv(covariance)

        distances = self._mahalanobis(matrix)
        # 정상 데이터에서도 먼 점은 있으므로, 경험적 분위수로 경계를 잡는다.
        # 카이제곱 이론값은 참고용으로 함께 남긴다.
        self.threshold_ = float(np.quantile(distances, self.level))
        self.chi2_threshold_ = float(chi2.ppf(self.level, df=len(self.feature_columns)))

        iqr = raw.quantile(0.75) - raw.quantile(0.25)
        self.lower_ = raw.min() - self.range_margin * iqr
        self.upper_ = raw.max() + self.range_margin * iqr
        return self

    def score(self, df: pd.DataFrame) -> pd.DataFrame:
        """행마다 거리·범위 위반·판정 이유를 담은 표를 돌려준다."""
        if self.lower_ is None:
            raise RuntimeError("fit() must be called before scoring")

        matrix = self._matrix(df)
        distance = self._mahalanobis(matrix)

        values = df[self.feature_columns].astype(float)
        out_of_range = (values.lt(self.lower_)) | (values.gt(self.upper_))
        out_of_range = out_of_range.fillna(False)

        far = distance > self.threshold_

        reasons = []
        for i in range(len(df)):
            violated = [c for c in self.feature_columns if bool(out_of_range.iloc[i][c])]
            parts = []
            if violated:
                parts.append("범위 밖: " + ", ".join(violated[:3]) + (" 외" if len(violated) > 3 else ""))
            if far[i]:
                parts.append(f"분포 이탈(거리 {distance[i]:.1f} > {self.threshold_:.1f})")
            reasons.append(" | ".join(parts))

        result = pd.DataFrame(
            {
                "mahalanobis_distance": distance,
                "is_far": far,
                "is_out_of_range": out_of_range.any(axis=1).to_numpy(),
                "is_ood": far | out_of_range.any(axis=1).to_numpy(),
                "reason": reasons,
            },
            index=df.index,
        )
        return result

    def summary(self, scored: pd.DataFrame, raw: pd.DataFrame | None = None) -> OODSummary:
        """범위 위반이 어느 센서에서 몇 건 났는지까지 집계한다."""
        violations: dict[str, int] = {}
        if raw is not None and self.lower_ is not None:
            values = raw[self.feature_columns].astype(float)
            mask = (values.lt(self.lower_)) | (values.gt(self.upper_))
            violations = {c: int(mask[c].sum()) for c in self.feature_columns if mask[c].any()}
        return OODSummary(
            n_rows=len(scored),
            n_flagged=int(scored["is_ood"].sum()),
            threshold=self.threshold_,
            range_violations=violations,
        )
