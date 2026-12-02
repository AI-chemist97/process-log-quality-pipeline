"""중복 로그 탐지·제거.

실무에서 로그가 부풀어 오르는 가장 흔한 원인은 조인 팬아웃(fan-out)이다.
설비 마스터나 정비 이력처럼 한 키에 여러 행이 있는 테이블을 `chamber_id`로만
붙이면, 측정 1건이 정비 이력 수만큼 복제된다. 그 상태로 전처리를 돌리면
같은 계산을 10번 하게 되고, 검증에서는 같은 측정값이 학습과 평가에 동시에
들어가 성능이 부풀려진다.

이 모듈은 다음 순서로 동작한다.

1. 타임스탬프 표기를 정규화한다(같은 시각이 문자열로는 달라 보이는 문제 제거).
2. 값이 k번씩 정확히 반복되는 컬럼을 찾아 팬아웃 배수를 역추적한다.
3. 그 그룹 안에서 센서 측정값이 완전히 같은지 확인해, 진짜 중복인지 검증한다.
4. 중복을 제거하고 before/after 행 수와 소요 시간을 리포트한다.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Iterable

import pandas as pd

TIMESTAMP_PATTERNS = (
    (re.compile(r"^\d{4}-\d{2}-\d{2}T"), "ISO8601"),
    (re.compile(r"^\d{4}/\d{2}/\d{2}"), "slash"),
    (re.compile(r"^\d{4}-\d{2}-\d{2} "), "dash"),
)
TZ_SUFFIX = re.compile(r"(?:Z|[+-]\d{2}:?\d{2})$")


@dataclass
class TimestampReport:
    """타임스탬프 정규화 결과."""

    column: str
    rows_before: int
    unparsable: int
    formats: dict[str, int] = field(default_factory=dict)


@dataclass
class DuplicateKeyCandidate:
    """조인 팬아웃 후보 키."""

    column: str
    repeat_factor: float
    modal_share: float
    n_groups: int
    varying_columns: list[str]

    def as_dict(self) -> dict:
        return {
            "column": self.column,
            "repeat_factor": round(self.repeat_factor, 2),
            "modal_share": round(self.modal_share, 4),
            "n_groups": self.n_groups,
            "varying_columns": self.varying_columns,
        }


@dataclass
class DedupReport:
    """중복 제거 결과 리포트."""

    rows_before: int
    rows_after: int
    rows_removed: int
    duplicate_rows_removed: int
    unparsable_time_rows_removed: int
    repeat_factor: float
    key_column: str | None
    payload_columns: list[str]
    elapsed_sec: float

    @property
    def removed_ratio(self) -> float:
        if self.rows_before == 0:
            return 0.0
        return self.rows_removed / self.rows_before

    def as_dict(self) -> dict:
        return {
            "rows_before": self.rows_before,
            "rows_after": self.rows_after,
            "rows_removed": self.rows_removed,
            "duplicate_rows_removed": self.duplicate_rows_removed,
            "unparsable_time_rows_removed": self.unparsable_time_rows_removed,
            "repeat_factor": round(self.repeat_factor, 2),
            "key_column": self.key_column,
            "payload_columns": self.payload_columns,
            "elapsed_sec": round(self.elapsed_sec, 4),
        }


@dataclass
class DedupResult:
    """정리된 데이터와 리포트."""

    data: pd.DataFrame
    report: DedupReport


def _looks_like_identifier(name: str) -> bool:
    lowered = name.lower()
    return (
        lowered.endswith("_id")
        or lowered.endswith("_no")
        or lowered in {"id", "index", "no", "seq"}
    )


def measurement_columns(df: pd.DataFrame, exclude: Iterable[str] = ()) -> list[str]:
    """측정값(센서) 컬럼. 식별자성 이름과 제외 목록은 뺀다."""
    exclude = set(exclude)
    return [
        c
        for c in df.columns
        if c not in exclude
        and pd.api.types.is_numeric_dtype(df[c])
        and not _looks_like_identifier(c)
    ]


def normalize_event_time(
    df: pd.DataFrame,
    column: str = "event_time",
    timezone: str = "Asia/Seoul",
    drop_unparsable: bool = True,
) -> tuple[pd.DataFrame, TimestampReport]:
    """섞인 타임스탬프 표기를 하나의 시각으로 정규화하고 시간순으로 정렬한다.

    표기 없는 값은 로컬 시각(기본 Asia/Seoul)으로, 오프셋이 붙은 값은 그 오프셋을
    적용해 같은 시각으로 맞춘다. `utc=True`로 한 번에 파싱하면 표기 없는 값이
    UTC로 해석돼 9시간씩 어긋나므로, 두 경우를 나눠 처리한다.
    """
    out = df.copy().reset_index(drop=True)
    raw = out[column].astype("string")
    formats: dict[str, int] = {}
    for pattern, label in TIMESTAMP_PATTERNS:
        formats[label] = int(raw.str.match(pattern, na=False).sum())
    formats["broken"] = int(len(raw) - sum(formats.values()))

    has_offset = raw.str.contains(TZ_SUFFIX, regex=True, na=False)
    parsed = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    if (~has_offset).any():
        parsed[~has_offset] = pd.to_datetime(
            raw[~has_offset], format="mixed", errors="coerce"
        )
    if has_offset.any():
        parsed[has_offset] = (
            pd.to_datetime(raw[has_offset], format="mixed", errors="coerce", utc=True)
            .dt.tz_convert(timezone)
            .dt.tz_localize(None)
        )
    unparsable = int(parsed.isna().sum())

    out[column] = parsed
    out = out.sort_values(column, kind="mergesort")
    if drop_unparsable:
        out = out[out[column].notna()]
    out = out.reset_index(drop=True)

    report = TimestampReport(
        column=column,
        rows_before=len(df),
        unparsable=unparsable,
        formats=formats,
    )
    return out, report


def detect_duplicate_key(
    df: pd.DataFrame,
    sensor_columns: list[str] | None = None,
    time_column: str = "event_time",
    min_repeat: float = 2.0,
    modal_share_min: float = 0.9,
) -> DuplicateKeyCandidate | None:
    """조인 팬아웃으로 생긴 중복 키를 찾는다.

    후보 조건
      - 어떤 컬럼의 값이 k번씩(전체 값의 90% 이상) 똑같이 반복되고
      - 그 값으로 묶은 그룹 안에서 센서 측정값이 전부 동일할 것

    두 번째 조건이 핵심이다. `chamber_id`나 `lot_id`도 여러 행이 반복되지만,
    그 안에서는 센서값이 서로 다르다. 반면 `log_id`는 조인으로 복제된 행끼리
    측정값이 완전히 같으므로 진짜 중복 키다.
    """
    sensor_columns = sensor_columns or measurement_columns(df)
    candidates: list[tuple[float, str, float, int, list[str]]] = []

    for column in df.columns:
        if pd.api.types.is_datetime64_any_dtype(df[column]):
            continue  # 같은 시각에 여러 측정이 있을 수 있어 키로 쓰지 않는다
        if pd.api.types.is_float_dtype(df[column]):
            continue  # 연속형 측정값 자체는 식별자가 아니다
        series = df[column]
        if series.isna().any() or series.nunique() < 2:
            continue

        counts = series.value_counts(dropna=False)
        modal = counts.mode()
        if modal.empty:
            continue
        modal_count = int(modal.iloc[0])
        share = float((counts == modal_count).mean())
        factor = len(df) / len(counts)
        if factor < min_repeat or share < modal_share_min:
            continue
        candidates.append((factor, column, share, len(counts), []))

    if not candidates:
        return None

    # 반복 배수가 큰 후보부터 확인하되, 측정값이 그룹 안에서 일정한 후보만 인정한다.
    for factor, column, share, n_groups, _ in sorted(candidates, reverse=True):
        if not sensor_columns:
            return DuplicateKeyCandidate(column, factor, share, n_groups, [])
        nunique = df.groupby(column, sort=False)[sensor_columns].nunique()
        if bool((nunique.max() <= 1).all()):
            varying = [
                c
                for c in df.columns
                if c != column
                and c != time_column
                and c not in sensor_columns
                and df.groupby(column, sort=False)[c].nunique().max() > 1
            ]
            return DuplicateKeyCandidate(column, factor, share, n_groups, varying)

    return None


def deduplicate(
    df: pd.DataFrame,
    key_column: str | None = None,
    sensor_columns: list[str] | None = None,
    time_column: str = "event_time",
    drop_payload: bool = True,
    normalize: bool = True,
) -> DedupResult:
    """중복 행을 제거한다.

    키를 지정하지 않으면 `detect_duplicate_key`로 조인 팬아웃을 역추적한다.
    키를 찾지 못하면 완전히 같은 행만 제거하는 안전한 기본 동작으로 떨어진다.
    """
    started = time.perf_counter()
    rows_before = len(df)

    time_lost = 0
    if normalize and time_column in df.columns:
        df, ts_report = normalize_event_time(df, column=time_column)
        time_lost = ts_report.unparsable

    candidate = None
    if key_column is None:
        candidate = detect_duplicate_key(df, sensor_columns=sensor_columns)
        key_column = candidate.column if candidate else None

    payload: list[str] = []
    if key_column is not None:
        key_series = df[key_column]
        payload = candidate.varying_columns if candidate else []
        before_dedup = len(df)
        # 정렬된 상태에서 첫 행을 남겨, 같은 키의 행 중 가장 이른 기록을 보존한다.
        df = df.drop_duplicates(subset=[key_column], keep="first")
        duplicates_removed = before_dedup - len(df)
        if drop_payload and payload:
            df = df.drop(columns=payload)
        repeat_factor = rows_before / len(df) if len(df) else 0.0
    else:
        before_dedup = len(df)
        df = df.drop_duplicates(keep="first")
        duplicates_removed = before_dedup - len(df)
        repeat_factor = 1.0

    df = df.reset_index(drop=True)
    elapsed = time.perf_counter() - started
    report = DedupReport(
        rows_before=rows_before,
        rows_after=len(df),
        rows_removed=rows_before - len(df),
        duplicate_rows_removed=duplicates_removed,
        unparsable_time_rows_removed=time_lost,
        repeat_factor=repeat_factor,
        key_column=key_column,
        payload_columns=payload,
        elapsed_sec=elapsed,
    )
    return DedupResult(data=df, report=report)
