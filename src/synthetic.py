"""합성 공정 로그 생성기.

실제 공정·회사 데이터를 쓰지 않는다. 증착 공정에서 알려진 경향
(증착 시간·기판 온도·가스 유량이 박막 두께에 영향을 준다)만 흉내 낸
가짜 데이터를 만들고, 실무에서 로그를 망가뜨리는 세 가지를 일부러 주입한다.

1. 조인 팬아웃: 설비 정비 이력(설비당 10행)을 붙여 측정 1건을 10건으로 복제
2. 타임스탬프 표기 혼재: `-`, `/`, ISO(+09:00) 표기가 섞이고 일부는 깨진 값
3. 범위 밖 센서값: 온도 980도, 압력 -1.2 torr, 가스 유량 0 sccm 같은 비정상 입력
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SENSOR_COLUMNS = [
    "chamber_temp_c",
    "chamber_pressure_torr",
    "gas_flow_sccm",
    "rf_power_w",
    "dep_time_sec",
]
MAINT_COLUMNS = ["maint_id", "maint_date", "technician"]

RECIPES = ("R-A", "R-B", "R-C")


def make_process_log(
    n_lots: int = 300,
    wafers_per_lot: int = 80,
    n_chambers: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """정상 상태의 공정 로그를 만든다(중복·노이즈 없음).

    로트 1개 = 설비 1대에서 웨이퍼 80장을 연속 처리. 로트마다 설비와 레시피가
    고정되고, 설비 노화에 따라 온도 기준선이 아주 조금씩 올라간다.
    """
    rng = np.random.default_rng(seed)
    n = n_lots * wafers_per_lot

    lot_index = np.repeat(np.arange(n_lots), wafers_per_lot)
    wafer_no = np.tile(np.arange(1, wafers_per_lot + 1), n_lots)
    chamber_id = rng.integers(1, n_chambers + 1, size=n_lots)[lot_index]
    recipe_id = rng.choice(RECIPES, size=n_lots)[lot_index]

    start = pd.Timestamp("2026-01-05 08:00:00")
    # 로트 안에서 웨이퍼를 2분 간격으로 처리하고, 로트 사이에는 20분을 비운다.
    lot_span = pd.Timedelta(minutes=2 * (wafers_per_lot - 1) + 20)
    event_time = (
        start
        + pd.to_timedelta(lot_index, unit="m") * int(lot_span / pd.Timedelta(minutes=1))
        + pd.to_timedelta(wafer_no - 1, unit="m") * 2
        + pd.to_timedelta(rng.integers(0, 40, size=n), unit="s")
    )

    # 설비·로트 단위 편차 + 웨이퍼 단위 잡음 + 완만한 설비 드리프트
    lot_bias_temp = rng.normal(0.0, 4.0, size=n_lots)[lot_index]
    lot_bias_pressure = rng.normal(0.0, 0.02, size=n_lots)[lot_index]
    drift = 0.012 * lot_index  # 300 로트 동안 약 +3.6도

    chamber_temp_c = 400.0 + drift + lot_bias_temp + rng.normal(0.0, 3.5, size=n)
    chamber_pressure_torr = 2.0 + lot_bias_pressure + rng.normal(0.0, 0.035, size=n)
    gas_flow_sccm = 120.0 + rng.normal(0.0, 7.0, size=n)
    rf_power_w = 300.0 + rng.normal(0.0, 9.0, size=n)
    dep_time_sec = 60.0 + rng.normal(0.0, 1.8, size=n)

    # 두께(품질 지표): 센서값의 선형 결합 + 로트 고유 편차 + 설비 노화 + 잡음
    thickness_nm = (
        55.0
        + 0.55 * (dep_time_sec - 60.0)
        + 0.16 * (chamber_temp_c - 400.0)
        + 0.075 * (gas_flow_sccm - 120.0)
        - 3.0 * (chamber_pressure_torr - 2.0)
        + 0.02 * (rf_power_w - 300.0)
        + rng.normal(0.0, 0.8, size=n_lots)[lot_index]
        - 0.002 * lot_index
        + rng.normal(0.0, 0.50, size=n)
    )

    return pd.DataFrame(
        {
            "log_id": [f"LG-{i:07d}" for i in range(n)],
            "lot_id": [f"LOT-{i + 1:04d}" for i in lot_index],
            "wafer_no": wafer_no,
            "chamber_id": chamber_id,
            "recipe_id": recipe_id,
            "event_time": event_time,
            "chamber_temp_c": chamber_temp_c.round(2),
            "chamber_pressure_torr": chamber_pressure_torr.round(4),
            "gas_flow_sccm": gas_flow_sccm.round(2),
            "rf_power_w": rf_power_w.round(2),
            "dep_time_sec": dep_time_sec.round(2),
            "thickness_nm": thickness_nm.round(3),
        }
    )


def attach_maintenance(
    df: pd.DataFrame,
    rows_per_chamber: int = 10,
    seed: int = 7,
) -> pd.DataFrame:
    """설비 정비 이력을 조인해 로그를 rows_per_chamber 배로 복제한다.

    정비 이력 테이블은 설비 1대당 여러 행을 가진다. 조인 키를 정비 이력 쪽에서
    유일하게 잡지 않고 `chamber_id`로만 붙이면 측정 1건이 정비 이력 수만큼
    복제된다(조인 팬아웃). 실무에서 전처리 시간을 가장 많이 잡아먹는 형태.
    """
    rng = np.random.default_rng(seed)
    technicians = ["김정비", "이정비", "박정비", "최정비"]

    chambers = df["chamber_id"].unique()
    records = []
    for chamber in sorted(chambers):
        for k in range(rows_per_chamber):
            records.append(
                {
                    "chamber_id": chamber,
                    "maint_id": f"MT-{chamber:02d}-{k + 1:03d}",
                    "maint_date": pd.Timestamp("2025-11-01")
                    + pd.Timedelta(days=int(chamber * 3 + k * 11)),
                    "technician": technicians[(chamber + k) % len(technicians)],
                }
            )
    maintenance = pd.DataFrame(records)

    merged = df.merge(maintenance, on="chamber_id", how="left")
    # 재적재 과정에서 정렬이 섞인 상황을 흉내 낸다.
    return merged.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def corrupt_event_time(
    df: pd.DataFrame,
    column: str = "event_time",
    slash_ratio: float = 0.08,
    iso_ratio: float = 0.05,
    n_broken: int = 3,
    seed: int = 11,
) -> pd.DataFrame:
    """타임스탬프 표기를 섞고 일부를 깨진 값으로 만든다.

    표기가 다르면 같은 시각이 문자열로는 달라서, 정규화 없이 `drop_duplicates`를
    돌리면 중복이 남는다.
    """
    rng = np.random.default_rng(seed)
    out = df.copy()
    ts = pd.to_datetime(out[column])
    n = len(out)
    which = rng.random(n)

    text = ts.dt.strftime("%Y-%m-%d %H:%M:%S")
    text = text.where(which >= slash_ratio, ts.dt.strftime("%Y/%m/%d %H:%M:%S"))
    iso_mask = (which >= slash_ratio) & (which < slash_ratio + iso_ratio)
    text = text.where(~iso_mask, ts.dt.strftime("%Y-%m-%dT%H:%M:%S+09:00"))

    broken_idx = rng.choice(n, size=min(n_broken, n), replace=False)
    text.iloc[broken_idx] = rng.choice(["", "N/A", "0000-00-00 00:00:00"], size=len(broken_idx))

    out[column] = text.to_numpy()
    return out


def make_out_of_range_rows(
    templates: pd.DataFrame,
    n_rows: int = 30,
    seed: int = 13,
) -> pd.DataFrame:
    """정상 행을 복사해 센서만 망가뜨린 별도 로그 행을 만든다.

    같은 로트·같은 시점에 비정상 계측이 한 건 더 들어온 상황이다.
    새 `log_id`를 주므로 진짜 측정값을 덮어쓰지 않는다.
    """
    rng = np.random.default_rng(seed)
    picked = templates.sample(n=min(n_rows, len(templates)), random_state=seed).reset_index(drop=True).copy()
    n = len(picked)

    picked["log_id"] = [f"LG-BAD{i:05d}" for i in range(n)]
    picked["chamber_temp_c"] = rng.uniform(880.0, 990.0, size=n)
    picked["chamber_pressure_torr"] = rng.uniform(-1.5, -0.4, size=n)
    picked["gas_flow_sccm"] = rng.choice([0.0, 5.0, 400.0], size=n)
    picked["rf_power_w"] = rng.uniform(0.0, 30.0, size=n)
    # 이런 입력에 대한 품질값은 신뢰할 수 없다는 뜻으로 결측 처리
    picked["thickness_nm"] = np.nan
    return picked


def inject_out_of_range(
    df: pd.DataFrame,
    n_rows: int = 30,
    seed: int = 13,
) -> pd.DataFrame:
    """센서가 범위를 벗어난 행을 로그에 덧붙인다."""
    extra = make_out_of_range_rows(df, n_rows=n_rows, seed=seed)
    return pd.concat([df, extra], ignore_index=True)
