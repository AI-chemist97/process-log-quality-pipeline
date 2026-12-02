#!/usr/bin/env python3
"""공정 로그 품질 검증 파이프라인 전체 실행 데모.

    python scripts/run_demo.py

합성 로그를 만들어 중복을 주입하고, 정리 → 시간 순서 분할 → 범위 밖 입력 진단 →
품질 예측까지 한 번에 실행한다. 마지막에 중복 처리와 분할 방식을 바꿔 가며
성능이 어떻게 달라지는지 2×2로 비교한다.
"""

from __future__ import annotations

import argparse
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 일부 컨테이너 환경에서 joblib이 물리 코어 수를 못 찾아 경고를 띄운다(결과와 무관).
warnings.filterwarnings("ignore", message=".*Could not find the number of physical cores.*")

from src.deduplicator import deduplicate, normalize_event_time  # noqa: E402
from src.features import BASE_FEATURES, build_rolling_features, feature_columns  # noqa: E402
from src.leakage_safe_split import (  # noqa: E402
    LeakageSafePreprocessor,
    assert_no_leakage,
    random_row_split,
    time_ordered_split,
)
from src.ood_detector import OODDetector  # noqa: E402
from src.synthetic import (  # noqa: E402
    attach_maintenance,
    corrupt_event_time,
    inject_out_of_range,
    make_out_of_range_rows,
    make_process_log,
)

TARGET = "thickness_nm"
WINDOW = 3


def banner(title: str) -> None:
    print()
    print("=" * 70)
    print(title)
    print("=" * 70)


def make_model() -> HistGradientBoostingRegressor:
    """비교 실험에서 조건을 같게 유지하기 위해 모델은 하나만 쓴다.

    공정 데이터처럼 표 형태이고 크기가 큰 입력에는 부스팅이 빠르고 안정적이다.
    """
    return HistGradientBoostingRegressor(
        max_iter=200,
        learning_rate=0.06,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        random_state=42,
    )


def fit_and_score(
    train: pd.DataFrame,
    eval_df: pd.DataFrame,
    features: list[str],
    label: str,
) -> dict:
    """주어진 분할에서 전처리·학습·평가를 수행한다."""
    train = train.dropna(subset=[TARGET])
    eval_df = eval_df.dropna(subset=[TARGET])
    prep = LeakageSafePreprocessor(
        features, target_column=TARGET, n_features=min(8, len(features))
    ).fit(train)
    model = make_model().fit(prep.transform(train), train[TARGET].to_numpy())
    prediction = model.predict(prep.transform(eval_df))
    return {
        "label": label,
        "r2": float(r2_score(eval_df[TARGET], prediction)),
        "rmse": float(np.sqrt(mean_squared_error(eval_df[TARGET], prediction))),
        "preprocessor": prep,
        "model": model,
        "n_train": len(train),
        "n_eval": len(eval_df),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-plot", action="store_true", help="차트 생성을 건너뛴다")
    args = parser.parse_args()

    # ------------------------------------------------------------------
    banner("[1] 합성 공정 로그 생성 (실제 공정·회사 데이터 아님)")
    base = make_process_log(n_lots=500, wafers_per_lot=120, seed=args.seed)
    joined = attach_maintenance(base, rows_per_chamber=10)
    raw = inject_out_of_range(corrupt_event_time(joined), n_rows=30, seed=args.seed + 1)

    print(f"  기준 측정(lot×wafer)      : {len(base):,} 행 / {base['lot_id'].nunique():,} 로트")
    print(f"  정비 이력 조인 후         : {len(joined):,} 행  ({len(joined) / len(base):.1f}배 복제)")
    print(f"  범위 밖 센서 입력         : 30 행 추가 → 전체 {len(raw):,} 행")
    print("  (온도 880~990도, 압력 -1.5~-0.4 torr, 가스 유량 0/5/400 sccm)")

    # ------------------------------------------------------------------
    banner("[2] 로그 정리 — 타임스탬프 정규화 + 조인 중복 제거")
    normalized, ts_report = normalize_event_time(raw)
    formats = {k: v for k, v in ts_report.formats.items() if k != "broken" and v}
    print("  타임스탬프 표기          : " + ", ".join(f"{k} {v:,}건" for k, v in formats.items()))
    print(f"  시각 해석 불가 행        : {ts_report.unparsable} 행 제거")

    started = time.perf_counter()
    dedup = deduplicate(normalized, normalize=False)
    dedup_elapsed = time.perf_counter() - started

    report = dedup.report
    clean = dedup.data
    print(f"  탐지된 중복 키           : {report.key_column}  (반복 배수 {report.repeat_factor:.1f}배)")
    print(f"  조인으로 붙은 컬럼       : {', '.join(report.payload_columns)}")
    print(f"  행 수                    : {report.rows_before:,} → {report.rows_after:,} "
          f"({report.rows_removed:,} 행, {report.removed_ratio:.1%} 제거)")
    print(f"  중복 탐지·제거 소요      : {dedup_elapsed:.2f} s")
    assert clean[report.key_column].duplicated().sum() == 0, "중복이 남아 있다"

    # ------------------------------------------------------------------
    banner("[3] 특성 생성 시간 — 중복이 남아 있을 때 vs 정리 후")
    build_rolling_features(normalized.head(1_000), BASE_FEATURES)  # 워밍업

    started = time.perf_counter()
    duplicate_features = build_rolling_features(normalized, BASE_FEATURES, window=WINDOW)
    time_duplicated = time.perf_counter() - started

    started = time.perf_counter()
    clean_features = build_rolling_features(clean, BASE_FEATURES, window=WINDOW)
    time_clean = time.perf_counter() - started

    features = feature_columns(clean_features, BASE_FEATURES, window=WINDOW)
    saved = 1 - time_clean / time_duplicated if time_duplicated else 0.0
    print(f"  중복 포함 {len(duplicate_features):>7,} 행 : {time_duplicated:.2f} s")
    print(f"  정리 후   {len(clean_features):>7,} 행 : {time_clean:.2f} s")
    print(f"  같은 코드 기준 단축      : {saved:.1%}")

    # ------------------------------------------------------------------
    banner("[4] 분할 — 로트 단위, 시간 순서 유지")
    train, val, test, split = time_ordered_split(
        clean_features, time_column="event_time", group_column="lot_id",
        val_ratio=0.15, test_ratio=0.15,
    )
    for part in ("train", "val", "test"):
        start, end = split.time_range[part]
        print(f"  {part:<5} {split.rows[part]:>7,} 행 / {split.groups[part]:>3} 로트  "
              f"({start:%Y-%m-%d} ~ {end:%Y-%m-%d})")
    checks = assert_no_leakage(train, val, test)
    print(f"  누수 검사                : {checks}")

    # ------------------------------------------------------------------
    banner("[5] 학습 범위 밖 입력 진단 — 학습 데이터에서 먼저 격리")
    ood_first = OODDetector(features, level=0.995).fit(train)
    train_flags = ood_first.score(train)
    n_flagged_train = int(train_flags["is_ood"].sum())
    print(f"  1차 적합 → 학습 데이터 격리: {n_flagged_train:,} 행 ({train_flags['is_ood'].mean():.2%})")

    train_clean = train[~train_flags["is_ood"].to_numpy()].dropna(subset=[TARGET])
    ood = OODDetector(features, level=0.995).fit(train_clean)
    print(f"  재적합 기준 거리         : {ood.threshold_:.2f} "
          f"(카이제곱 참고값 {ood.chi2_threshold_:.2f})")
    print(f"  학습 사용 행             : {len(train_clean):,} 행 "
          f"(범위 밖 + 품질값 결측 {len(train) - len(train_clean):,} 행 제외)")

    # ------------------------------------------------------------------
    banner("[6] 검증 방식 2×2 비교 — 같은 모델, 같은 특성")
    naive_train, naive_test = random_row_split(duplicate_features, test_ratio=0.2, random_state=42)
    dedup_train, dedup_test = random_row_split(clean_features, test_ratio=0.2, random_state=42)
    dup_time_train, _, dup_time_test, _ = time_ordered_split(
        duplicate_features, time_column="event_time", group_column="lot_id"
    )

    experiments = {
        "dup_random": fit_and_score(naive_train, naive_test, features, "중복 포함 + 랜덤"),
        "clean_random": fit_and_score(dedup_train, dedup_test, features, "중복 제거 + 랜덤"),
        "dup_time": fit_and_score(dup_time_train, dup_time_test, features, "중복 포함 + 시간순"),
        "clean_time": fit_and_score(train_clean, test, features, "중복 제거 + 시간순"),
    }

    print(f"  {'':<16}{'랜덤 분할':>14}{'시간순 분할':>16}")
    print(f"  {'중복 포함':<16}{experiments['dup_random']['r2']:>14.3f}{experiments['dup_time']['r2']:>16.3f}")
    print(f"  {'중복 제거':<16}{experiments['clean_random']['r2']:>14.3f}{experiments['clean_time']['r2']:>16.3f}")
    print()
    for key in ("clean_random", "clean_time"):
        exp = experiments[key]
        print(f"  {exp['label']:<22} RMSE {exp['rmse']:.3f} nm  "
              f"(학습 {exp['n_train']:,} / 평가 {exp['n_eval']:,} 행)")
    gap = experiments["dup_random"]["r2"] - experiments["clean_random"]["r2"]
    print(f"  → 중복을 남긴 랜덤 분할은 R²를 {gap:+.3f} 부풀린다 "
          f"(같은 측정값이 학습·평가에 동시에 들어감)")

    # ------------------------------------------------------------------
    banner("[7] 최종 성능 — 누수 없는 조건 (중복 제거 + 시간순 + 범위 밖 격리)")
    pipeline_result = experiments["clean_time"]
    prep = pipeline_result["preprocessor"]
    model = pipeline_result["model"]
    for name, part in (("val", val), ("test", test)):
        part = part.dropna(subset=[TARGET])
        prediction = model.predict(prep.transform(part))
        print(f"  {name:<5} R² {r2_score(part[TARGET], prediction):.3f}   "
              f"RMSE {np.sqrt(mean_squared_error(part[TARGET], prediction)):.3f} nm")
    print(f"  선택 특성 {len(prep.selected_features_)}개       : {', '.join(prep.selected_features_)}")
    print(f"  전처리 적합 구간         : {prep.fit_rows_:,} 행 / "
          f"{prep.fit_time_range_[0]:%Y-%m-%d} ~ {prep.fit_time_range_[1]:%Y-%m-%d}")

    # ------------------------------------------------------------------
    banner("[8] 범위 밖 입력 진단 결과")
    test_scored = ood.score(test)
    print(f"  정상 test {len(test):,} 행 중 플래그: {int(test_scored['is_ood'].sum()):,} 행 "
          f"({test_scored['is_ood'].mean():.2%})")

    ood_batch_raw = make_out_of_range_rows(test, n_rows=100, seed=args.seed + 2)
    ood_batch = ood.score(ood_batch_raw)
    print(f"  범위 밖 100 행 중 플래그  : {int(ood_batch['is_ood'].sum())} 행 "
          f"({ood_batch['is_ood'].mean():.0%})")
    ood_summary = ood.summary(ood_batch, ood_batch_raw)
    print("  위반 센서                : "
          + ", ".join(f"{k} {v}건" for k, v in ood_summary.range_violations.items()))
    if ood_batch["is_ood"].any():
        example = ood_batch[ood_batch["is_ood"]].iloc[0]
        print(f"  예시 판정                : {example['reason']}")

    # ------------------------------------------------------------------
    if not args.no_plot:
        path = ROOT / "assets" / "pipeline_summary.png"
        try:
            plot_summary(
                path,
                rows_before=report.rows_before,
                rows_after=report.rows_after,
                time_duplicated=time_duplicated,
                time_clean=time_clean,
                experiments=experiments,
                test_distances=test_scored["mahalanobis_distance"].to_numpy(),
                ood_distances=ood_batch["mahalanobis_distance"].to_numpy(),
                threshold=ood.threshold_,
            )
            print(f"\n차트 저장: {path.relative_to(ROOT)}")
        except ImportError:
            print("\nmatplotlib이 없어 차트를 건너뛴다 (pip install matplotlib)")

    banner("요약")
    print(f"  로그 {report.rows_before:,} → {report.rows_after:,} 행, 특성 생성 {saved:.1%} 단축")
    print(f"  중복 포함 랜덤 분할 R² {experiments['dup_random']['r2']:.3f} → "
          f"누수 없는 조건 {experiments['clean_time']['r2']:.3f}")
    print(f"  범위 밖 입력 {int(ood_batch['is_ood'].sum())}/100 탐지, "
          f"정상 test 오탐 {test_scored['is_ood'].mean():.2%}")
    return 0


def plot_summary(
    path: Path,
    rows_before: int,
    rows_after: int,
    time_duplicated: float,
    time_clean: float,
    experiments: dict,
    test_distances: np.ndarray,
    ood_distances: np.ndarray,
    threshold: float,
) -> None:
    """결과를 한 장으로 정리한다."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    for name in ("Noto Sans CJK KR", "NanumGothic", "Malgun Gothic", "AppleGothic"):
        if any(f.name == name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = name
            break
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    fig.suptitle("공정 로그 품질 검증 파이프라인 — 실행 결과", fontsize=14)

    ax = axes[0, 0]
    ax.bar(["정리 전", "정리 후"], [rows_before, rows_after], color=["#c44e52", "#4c72b0"])
    for i, value in enumerate([rows_before, rows_after]):
        ax.text(i, value, f"{value:,}", ha="center", va="bottom", fontsize=10)
    ax.set_title("로그 행 수")
    ax.set_ylabel("행")
    ax.set_ylim(0, rows_before * 1.15)
    ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:,.0f}"))

    ax = axes[0, 1]
    ax.bar(["중복 포함", "정리 후"], [time_duplicated, time_clean], color=["#c44e52", "#4c72b0"])
    for i, value in enumerate([time_duplicated, time_clean]):
        ax.text(i, value, f"{value:.2f}s", ha="center", va="bottom", fontsize=10)
    ax.set_title(f"특성 생성 소요 시간 ({1 - time_clean / time_duplicated:.0%} 단축)")
    ax.set_ylabel("초")
    ax.set_ylim(0, max(time_duplicated, time_clean) * 1.25)

    ax = axes[1, 0]
    x = np.arange(2)
    width = 0.36
    dup_values = [experiments["dup_random"]["r2"], experiments["dup_time"]["r2"]]
    clean_values = [experiments["clean_random"]["r2"], experiments["clean_time"]["r2"]]
    ax.bar(x - width / 2, dup_values, width, label="중복 포함", color="#c44e52")
    ax.bar(x + width / 2, clean_values, width, label="중복 제거", color="#4c72b0")
    for xs, values in ((x - width / 2, dup_values), (x + width / 2, clean_values)):
        for xi, value in zip(xs, values):
            ax.text(xi, value, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, ["랜덤 분할", "시간순 분할"])
    ax.set_title("분할 방식별 test R²")
    ax.set_ylim(0, 1.0)
    ax.legend(fontsize=9)

    ax = axes[1, 1]
    rng = np.random.default_rng(0)
    ax.scatter(test_distances, rng.normal(0, 0.03, size=len(test_distances)),
               s=4, alpha=0.35, color="#4c72b0", label=f"정상 test ({len(test_distances):,}행)")
    ax.scatter(ood_distances, rng.normal(1, 0.03, size=len(ood_distances)),
               s=8, alpha=0.8, color="#c44e52", label=f"범위 밖 입력 ({len(ood_distances)}행)")
    ax.axvline(threshold, color="black", linestyle="--", linewidth=1, label=f"기준 {threshold:.1f}")
    ax.set_xscale("log")
    ax.set_yticks([0, 1], ["정상 test", "범위 밖 입력"])
    ax.set_ylim(-0.3, 1.3)
    ax.set_title("마할라노비스 거리 (로그 축)")
    ax.set_xlabel("거리")
    ax.legend(fontsize=8, loc="upper center")

    fig.tight_layout(rect=(0, 0, 1, 0.95))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
