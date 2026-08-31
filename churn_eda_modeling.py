"""Uber Eats merchant churn: SQL feature mart, EDA, modeling, and interpretation.

Run:
    python churn_eda_modeling.py

Optional SHAP outputs are created when the ``shap`` package is installed.
"""

from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import clone
from sklearn.calibration import CalibrationDisplay
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    classification_report,
    confusion_matrix,
    log_loss,
    precision_recall_curve,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


RANDOM_SEED = 42
DEFAULT_DATA_DIR = Path("outputs/mockdata_v3")
DEFAULT_OUTPUT_DIR = Path("outputs/churn_modeling")
CUTOFF_DATES = ["2026-03-01", "2026-04-01", "2026-05-01", "2026-06-01"]
VALIDATION_CUTOFF = pd.Timestamp("2026-05-01")
TEST_CUTOFF = pd.Timestamp("2026-06-01")
OUTREACH_FRACTION = 0.05

ADDITIONAL_FEATURES = [
    "account_age_days",
    "city",
    "segment",
    "competitor_presence",
    "days_since_last_order",
]

# 缺失值不只有一种业务含义，因此分组处理，而不是统一填同一个统计量。
BUSINESS_CONSTANT_IMPUTATION = {
    # SQL 只回看 cutoff 前 28 天；缺失表示窗口内没有完成订单。
    "days_since_last_order": 29,
}
STRUCTURAL_ZERO_FEATURES = [
    # 没有可计算的促销/客服事件时，用 0 占位，并同时保留 missing indicator。
    "promotion_roi_30d",
    "unresolved_ticket_rate_30d",
]

RAW_SHEETS = {
    "merchant_dim": "merchant_dim.csv",
    "merchant_daily": "merchant_daily_sample.csv",
    "orders": "orders_sample.csv",
    "support": "support_fact.csv",
    "promotion": "promotion_fact.csv",
}

CORE_FEATURES = [
    "weekly_orders_7d",
    "order_trend_vs_prev3w",
    "gmv_28d",
    "aov_28d",
    "unique_customers_28d",
    "new_customer_ratio_28d",
    "menu_ready",
    "promotion_participation_30d",
    "store_open_days_28d",
    "business_hours_consistency_28d",
    "temporary_closure_days_28d",
    "cancellation_rate_28d",
    "merchant_delay_rate_28d",
    "avg_preparation_time_28d",
    "prep_time_std_28d",
    "late_delivery_rate_28d",
    "refund_rate_28d",
    "average_rating_28d",
    "one_star_review_rate_28d",
    "complaint_rate_28d",
    "repeat_customer_rate_28d",
    "commission_paid_28d",
    "profit_margin_28d",
    "promotion_cost_ratio_30d",
    "promotion_roi_30d",
    "dispute_rate_28d",
    "support_ticket_count_30d",
    "issue_resolution_time_hours",
    "unresolved_ticket_rate_30d",
    "failed_payment_rate_28d",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--skip-shap", action="store_true")
    return parser.parse_args()


def load_raw_tables(data_dir: Path) -> dict[str, pd.DataFrame]:
    """读取 V3 的五张原始业务表；标签也由这些表现场计算。"""
    if not data_dir.is_dir():
        raise FileNotFoundError(f"V3 data directory not found: {data_dir.resolve()}")
    tables: dict[str, pd.DataFrame] = {}
    for sql_name, file_name in RAW_SHEETS.items():
        file_path = data_dir / file_name
        if not file_path.exists():
            raise FileNotFoundError(f"Missing V3 raw table: {file_path.resolve()}")
        tables[sql_name] = pd.read_csv(file_path)
    return tables


def register_sql_tables(
    raw_tables: dict[str, pd.DataFrame],
) -> tuple[sqlite3.Connection, pd.DataFrame]:
    """检查主键并将 DataFrame 注册为 SQLite 表。"""
    key_map = {
        "merchant_dim": "merchant_id",
        "orders": "order_id",
        "support": "ticket_id",
        "promotion": "promotion_id",
    }
    key_quality = pd.DataFrame(
        [
            {
                "table": table,
                "key": key,
                "rows": len(raw_tables[table]),
                "duplicate_rows": int(raw_tables[table].duplicated(key).sum()),
            }
            for table, key in key_map.items()
        ]
    )
    non_order_duplicates = key_quality.loc[
        key_quality["table"] != "orders", "duplicate_rows"
    ]
    if non_order_duplicates.gt(0).any():
        raise ValueError("Unexpected duplicate primary keys outside orders table")

    connection = sqlite3.connect(":memory:")
    for name, dataframe in raw_tables.items():
        sql_ready = dataframe.copy()
        if name == "orders":
            sql_ready = sql_ready.drop_duplicates("order_id", keep="first")
        for column in sql_ready.columns:
            if "date" in column or column in {"created_at", "resolved_at"}:
                sql_ready[column] = pd.to_datetime(
                    sql_ready[column], errors="coerce"
                ).astype("string")
        sql_ready.to_sql(name, connection, index=False, if_exists="replace")
    return connection, key_quality


def build_feature_mart(connection: sqlite3.Connection) -> pd.DataFrame:
    """用 SQL 构建 merchant × cutoff 粒度的 Feature Mart。"""
    cohort_sql = " UNION ALL ".join(
        f"SELECT DATE('{cutoff}') AS cutoff_date" for cutoff in CUTOFF_DATES
    )
    feature_sql = f"""
    WITH cohorts AS (
        {cohort_sql}
    ),
    base AS (
        SELECT
            m.merchant_id,
            c.cutoff_date,
            STRFTIME('%Y-%m', c.cutoff_date) AS cohort,
            m.city,
            m.cuisine_type,
            m.segment,
            m.menu_ready,
            m.competitor_presence,
            CAST(JULIANDAY(c.cutoff_date) - JULIANDAY(m.join_date) AS INTEGER)
                AS account_age_days
        FROM merchant_dim AS m
        CROSS JOIN cohorts AS c
    ),
    order_raw AS (
        SELECT
            b.merchant_id,
            b.cutoff_date,
            SUM(CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) >= DATE(b.cutoff_date, '-7 day')
                      AND DATE(o.order_date) < DATE(b.cutoff_date)
                     THEN 1 ELSE 0 END) AS weekly_orders_7d,
            SUM(CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) >= DATE(b.cutoff_date, '-28 day')
                      AND DATE(o.order_date) < DATE(b.cutoff_date, '-7 day')
                     THEN 1 ELSE 0 END) AS previous_orders_21d,
            MAX(CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) < DATE(b.cutoff_date)
                     THEN DATE(o.order_date) END) AS last_order_date,
            SUM(CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) < DATE(b.cutoff_date)
                     THEN 1 ELSE 0 END) AS completed_orders_28d,
            SUM(CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) < DATE(b.cutoff_date)
                     THEN o.gross_sales ELSE 0 END) AS gmv_28d,
            COUNT(DISTINCT CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) < DATE(b.cutoff_date)
                     THEN o.customer_id END) AS unique_customers_28d,
            SUM(CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.new_customer_flag = 1
                     THEN 1 ELSE 0 END) AS new_orders_28d,
            SUM(CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.repeat_customer_flag = 1
                     THEN 1 ELSE 0 END) AS repeat_orders_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.accepted_flag = 1 THEN 1 ELSE 0 END)
                AS accepted_orders_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.cancelled_flag = 1 THEN 1 ELSE 0 END)
                AS cancelled_orders_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.merchant_delay_flag = 1 THEN 1 ELSE 0 END)
                AS delayed_orders_28d,
            AVG(CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) < DATE(b.cutoff_date)
                     THEN o.prep_time_minutes END) AS avg_prep_28d,
            AVG(CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) < DATE(b.cutoff_date)
                     THEN o.prep_time_minutes * o.prep_time_minutes END)
                AS avg_prep_sq_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.late_delivery_flag = 1 THEN 1 ELSE 0 END)
                AS late_orders_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.refund_requested_flag = 1 THEN 1 ELSE 0 END)
                AS refund_orders_28d,
            AVG(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                     THEN o.customer_rating END) AS avg_rating_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.customer_rating = 1 THEN 1 ELSE 0 END)
                AS one_star_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.customer_rating IS NOT NULL THEN 1 ELSE 0 END)
                AS rated_orders_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.complaint_flag = 1 THEN 1 ELSE 0 END)
                AS complaints_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                     THEN COALESCE(o.commission_amount, 0) ELSE 0 END)
                AS commission_paid_28d,
            SUM(CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) < DATE(b.cutoff_date)
                     THEN COALESCE(o.merchant_profit, 0) ELSE 0 END)
                AS profit_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.merchant_dispute_flag = 1 THEN 1 ELSE 0 END)
                AS disputes_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                      AND o.payment_failed_flag = 1 THEN 1 ELSE 0 END)
                AS failed_payments_28d,
            SUM(CASE WHEN DATE(o.order_date) < DATE(b.cutoff_date)
                     THEN 1 ELSE 0 END) AS all_orders_28d,
            SUM(CASE WHEN o.completed_flag = 1
                      AND DATE(o.order_date) >= DATE(b.cutoff_date)
                      AND DATE(o.order_date) < DATE(b.cutoff_date, '+28 day')
                     THEN 1 ELSE 0 END) AS future_orders_28d
        FROM base AS b
        LEFT JOIN orders AS o
          ON b.merchant_id = o.merchant_id
         AND DATE(o.order_date) >= DATE(b.cutoff_date, '-28 day')
         AND DATE(o.order_date) < DATE(b.cutoff_date, '+28 day')
        GROUP BY b.merchant_id, b.cutoff_date
    ),
    order_features AS (
        SELECT
            *,
            CASE WHEN previous_orders_21d > 0
                 THEN (weekly_orders_7d - previous_orders_21d / 3.0)
                      / (previous_orders_21d / 3.0) END
                AS order_trend_vs_prev3w,
            CASE WHEN last_order_date IS NOT NULL
                 THEN CAST(JULIANDAY(cutoff_date) - JULIANDAY(last_order_date)
                           AS INTEGER) END AS days_since_last_order,
            gmv_28d / NULLIF(completed_orders_28d, 0) AS aov_28d,
            new_orders_28d * 1.0 / NULLIF(completed_orders_28d, 0)
                AS new_customer_ratio_28d,
            cancelled_orders_28d * 1.0 / NULLIF(accepted_orders_28d, 0)
                AS cancellation_rate_28d,
            delayed_orders_28d * 1.0 / NULLIF(completed_orders_28d, 0)
                AS merchant_delay_rate_28d,
            SQRT(MAX(avg_prep_sq_28d - avg_prep_28d * avg_prep_28d, 0))
                AS prep_time_std_28d,
            late_orders_28d * 1.0 / NULLIF(completed_orders_28d, 0)
                AS late_delivery_rate_28d,
            refund_orders_28d * 1.0 / NULLIF(all_orders_28d, 0)
                AS refund_rate_28d,
            one_star_28d * 1.0 / NULLIF(rated_orders_28d, 0)
                AS one_star_review_rate_28d,
            complaints_28d * 1.0 / NULLIF(all_orders_28d, 0)
                AS complaint_rate_28d,
            repeat_orders_28d * 1.0 / NULLIF(completed_orders_28d, 0)
                AS repeat_customer_rate_28d,
            profit_28d / NULLIF(gmv_28d, 0) AS profit_margin_28d,
            disputes_28d * 1.0 / NULLIF(all_orders_28d, 0)
                AS dispute_rate_28d,
            failed_payments_28d * 1.0 / NULLIF(all_orders_28d, 0)
                AS failed_payment_rate_28d
        FROM order_raw
    ),
    daily_features AS (
        SELECT
            b.merchant_id,
            b.cutoff_date,
            SUM(CASE WHEN d.is_open = 1 THEN 1 ELSE 0 END)
                AS store_open_days_28d,
            AVG(d.business_hours_consistency)
                AS business_hours_consistency_28d,
            SUM(CASE WHEN d.temporary_closure_flag = 1 THEN 1 ELSE 0 END)
                AS temporary_closure_days_28d
        FROM base AS b
        LEFT JOIN merchant_daily AS d
          ON b.merchant_id = d.merchant_id
         AND DATE(d.date) >= DATE(b.cutoff_date, '-28 day')
         AND DATE(d.date) < DATE(b.cutoff_date)
        GROUP BY b.merchant_id, b.cutoff_date
    ),
    support_features AS (
        SELECT
            b.merchant_id,
            b.cutoff_date,
            COUNT(s.ticket_id) AS support_ticket_count_30d,
            AVG(CASE WHEN s.resolved_flag = 1 THEN s.resolution_hours END)
                AS issue_resolution_time_hours,
            SUM(CASE WHEN s.ticket_id IS NOT NULL
                      AND COALESCE(s.resolved_flag, 0) = 0 THEN 1 ELSE 0 END)
                * 1.0 / NULLIF(COUNT(s.ticket_id), 0)
                AS unresolved_ticket_rate_30d
        FROM base AS b
        LEFT JOIN support AS s
          ON b.merchant_id = s.merchant_id
         AND DATETIME(s.created_at) >= DATETIME(b.cutoff_date, '-30 day')
         AND DATETIME(s.created_at) < DATETIME(b.cutoff_date)
        GROUP BY b.merchant_id, b.cutoff_date
    ),
    promotion_features AS (
        SELECT
            b.merchant_id,
            b.cutoff_date,
            COUNT(p.promotion_id) AS promotion_participation_30d,
            SUM(COALESCE(p.promo_spend, 0)) AS promotion_spend_30d,
            (SUM(COALESCE(p.promotion_return, 0))
             - SUM(COALESCE(p.promo_spend, 0)))
             / NULLIF(SUM(COALESCE(p.promo_spend, 0)), 0)
                AS promotion_roi_30d
        FROM base AS b
        LEFT JOIN promotion AS p
          ON b.merchant_id = p.merchant_id
         AND DATE(p.start_date) < DATE(b.cutoff_date)
         AND DATE(p.end_date) >= DATE(b.cutoff_date, '-30 day')
        GROUP BY b.merchant_id, b.cutoff_date
    )
    SELECT
        b.merchant_id, b.cutoff_date, b.cohort,
        b.city, b.cuisine_type, b.segment,
        COALESCE(o.weekly_orders_7d, 0) AS weekly_orders_7d,
        o.order_trend_vs_prev3w,
        COALESCE(o.gmv_28d, 0) AS gmv_28d,
        o.aov_28d,
        COALESCE(o.unique_customers_28d, 0) AS unique_customers_28d,
        o.new_customer_ratio_28d,
        b.menu_ready,
        COALESCE(p.promotion_participation_30d, 0)
            AS promotion_participation_30d,
        COALESCE(d.store_open_days_28d, 0) AS store_open_days_28d,
        d.business_hours_consistency_28d,
        COALESCE(d.temporary_closure_days_28d, 0)
            AS temporary_closure_days_28d,
        o.cancellation_rate_28d,
        o.merchant_delay_rate_28d,
        o.avg_prep_28d AS avg_preparation_time_28d,
        o.prep_time_std_28d,
        o.late_delivery_rate_28d,
        o.refund_rate_28d,
        o.avg_rating_28d AS average_rating_28d,
        o.one_star_review_rate_28d,
        o.complaint_rate_28d,
        o.repeat_customer_rate_28d,
        COALESCE(o.commission_paid_28d, 0) AS commission_paid_28d,
        o.profit_margin_28d,
        p.promotion_spend_30d / NULLIF(o.gmv_28d, 0)
            AS promotion_cost_ratio_30d,
        p.promotion_roi_30d,
        o.dispute_rate_28d,
        COALESCE(s.support_ticket_count_30d, 0)
            AS support_ticket_count_30d,
        s.issue_resolution_time_hours,
        s.unresolved_ticket_rate_30d,
        o.failed_payment_rate_28d,
        b.account_age_days,
        b.competitor_presence,
        o.days_since_last_order,
        COALESCE(o.future_orders_28d, 0) AS future_orders_28d,
        CASE WHEN COALESCE(o.future_orders_28d, 0) = 0 THEN 1 ELSE 0 END
            AS churn_label
    FROM base AS b
    LEFT JOIN order_features AS o
      ON b.merchant_id = o.merchant_id AND b.cutoff_date = o.cutoff_date
    LEFT JOIN daily_features AS d
      ON b.merchant_id = d.merchant_id AND b.cutoff_date = d.cutoff_date
    LEFT JOIN support_features AS s
      ON b.merchant_id = s.merchant_id AND b.cutoff_date = s.cutoff_date
    LEFT JOIN promotion_features AS p
      ON b.merchant_id = p.merchant_id AND b.cutoff_date = p.cutoff_date
    ORDER BY b.cutoff_date, b.merchant_id
    """
    feature_mart = pd.read_sql_query(feature_sql, connection)
    feature_mart["cutoff_date"] = pd.to_datetime(feature_mart["cutoff_date"])
    return feature_mart


def get_feature_lists(
    feature_mart: pd.DataFrame,
) -> tuple[list[str], list[str], list[str]]:
    """返回 30 个正式指标和 5 个补充指标。"""
    if len(CORE_FEATURES) != 30:
        raise ValueError(f"Expected 30 core features, found {len(CORE_FEATURES)}")
    model_features = CORE_FEATURES + ADDITIONAL_FEATURES
    missing = sorted(set(model_features) - set(feature_mart.columns))
    if missing:
        raise ValueError(f"Feature mart is missing fields: {missing}")
    categorical = ["city", "segment"]
    numeric = [feature for feature in model_features if feature not in categorical]
    return model_features, numeric, categorical


def validate_feature_mart(
    feature_mart: pd.DataFrame, model_features: list[str]
) -> None:
    duplicates = feature_mart.duplicated(["merchant_id", "cutoff_date"]).sum()
    if duplicates:
        raise ValueError(f"Duplicate merchant × cutoff rows: {duplicates}")
    if feature_mart["churn_label"].isna().any():
        raise ValueError("Missing churn labels")
    leakage = {"future_orders_28d", "churn_label"} & set(model_features)
    if leakage:
        raise ValueError(f"Leakage columns found in X: {sorted(leakage)}")


def save_eda(
    feature_mart: pd.DataFrame,
    model_features: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
    output_dir: Path,
) -> None:
    """输出可审计的 EDA 表格与图形。"""
    output_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid")

    cohort_summary = (
        feature_mart.groupby("cohort", as_index=False)
        .agg(
            rows=("merchant_id", "size"),
            merchants=("merchant_id", "nunique"),
            churners=("churn_label", "sum"),
            churn_rate=("churn_label", "mean"),
            avg_future_orders=("future_orders_28d", "mean"),
        )
    )
    cohort_summary.to_csv(output_dir / "eda_cohort_summary.csv", index=False)

    label_quality = pd.DataFrame(
        {
            "metric": [
                "merchant_snapshot_rows",
                "churn_rate_from_orders",
                "label_definition_consistency",
            ],
            "value": [
                len(feature_mart),
                feature_mart["churn_label"].mean(),
                feature_mart["churn_label"]
                .eq(feature_mart["future_orders_28d"].eq(0).astype(int))
                .mean(),
            ],
        }
    )
    label_quality.to_csv(output_dir / "eda_label_quality.csv", index=False)

    missing = pd.DataFrame(
        {
            "feature": model_features,
            "missing_rows": feature_mart[model_features].isna().sum().values,
            "missing_rate": feature_mart[model_features].isna().mean().values,
            "dtype": feature_mart[model_features].dtypes.astype(str).values,
            "unique_values": feature_mart[model_features]
            .nunique(dropna=True)
            .values,
        }
    ).sort_values("missing_rate", ascending=False)
    missing.to_csv(output_dir / "eda_missingness.csv", index=False)

    numeric_profile = feature_mart[numeric_features].describe(
        percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]
    ).T
    numeric_profile.to_csv(output_dir / "eda_numeric_profile.csv")

    group_profile = feature_mart.groupby("churn_label")[numeric_features].median().T
    group_profile.columns = ["non_churn_median", "churn_median"]
    group_profile["absolute_gap"] = (
        group_profile["churn_median"] - group_profile["non_churn_median"]
    ).abs()
    group_profile.sort_values("absolute_gap", ascending=False).to_csv(
        output_dir / "eda_churn_group_medians.csv"
    )

    category_rows = []
    for feature in categorical_features:
        summary = (
            feature_mart.assign(
                **{feature: feature_mart[feature].fillna("Unknown")}
            )
            .groupby(feature, dropna=False)
            .agg(rows=("merchant_id", "size"), churn_rate=("churn_label", "mean"))
            .reset_index()
        )
        summary.insert(0, "feature", feature)
        summary = summary.rename(columns={feature: "category"})
        category_rows.append(summary)
    pd.concat(category_rows, ignore_index=True).to_csv(
        output_dir / "eda_categorical_churn_rate.csv", index=False
    )

    plt.figure(figsize=(8, 4.5))
    sns.barplot(data=cohort_summary, x="cohort", y="churn_rate", color="#3478F6")
    plt.title("Churn Rate by Cohort")
    plt.ylabel("Churn rate")
    plt.xlabel("Cutoff cohort")
    plt.tight_layout()
    plt.savefig(output_dir / "eda_churn_rate_by_cohort.png", dpi=160)
    plt.close()

    top_missing = missing.head(15).sort_values("missing_rate")
    plt.figure(figsize=(9, 6))
    sns.barplot(data=top_missing, x="missing_rate", y="feature", color="#15A98C")
    plt.title("Top Missing Features")
    plt.xlabel("Missing rate")
    plt.ylabel("")
    plt.tight_layout()
    plt.savefig(output_dir / "eda_missingness.png", dpi=160)
    plt.close()

    correlation = feature_mart[numeric_features + ["churn_label"]].corr(
        method="spearman"
    )
    target_correlation = (
        correlation["churn_label"]
        .drop("churn_label")
        .abs()
        .sort_values(ascending=False)
        .head(15)
        .index
    )
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        correlation.loc[target_correlation, target_correlation],
        cmap="vlag",
        center=0,
        square=True,
    )
    plt.title("Spearman Correlation: Top Churn Signals")
    plt.tight_layout()
    plt.savefig(output_dir / "eda_correlation_heatmap.png", dpi=160)
    plt.close()


def split_data(
    feature_mart: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Merchant holdout + future validation/test window。"""
    merchant_ids = np.array(sorted(feature_mart["merchant_id"].unique()))
    rng = np.random.default_rng(RANDOM_SEED)
    rng.shuffle(merchant_ids)
    holdout_size = int(np.ceil(len(merchant_ids) * 0.20))
    test_merchants = set(merchant_ids[:holdout_size])
    development_merchants = set(merchant_ids[holdout_size:])

    train = feature_mart[
        feature_mart["merchant_id"].isin(development_merchants)
        & (feature_mart["cutoff_date"] < VALIDATION_CUTOFF)
    ].copy()
    validation = feature_mart[
        feature_mart["merchant_id"].isin(development_merchants)
        & (feature_mart["cutoff_date"] == VALIDATION_CUTOFF)
    ].copy()
    test = feature_mart[
        feature_mart["merchant_id"].isin(test_merchants)
        & (feature_mart["cutoff_date"] == TEST_CUTOFF)
    ].copy()

    if set(train["merchant_id"]) & set(test["merchant_id"]):
        raise ValueError("Merchant leakage between train and test")
    if validation.empty or test.empty:
        raise ValueError("Validation or test split is empty")
    return train, validation, test


def make_preprocessor(
    numeric_features: list[str], categorical_features: list[str], scale: bool
) -> ColumnTransformer:
    constant_features = [
        feature
        for feature in BUSINESS_CONSTANT_IMPUTATION
        if feature in numeric_features
    ]
    structural_zero_features = [
        feature for feature in STRUCTURAL_ZERO_FEATURES if feature in numeric_features
    ]
    median_features = [
        feature
        for feature in numeric_features
        if feature not in constant_features
        and feature not in structural_zero_features
    ]

    median_steps = [
        ("imputer", SimpleImputer(strategy="median", add_indicator=True)),
    ]
    if scale:
        median_steps.append(("scaler", StandardScaler()))
    transformers = [("numeric_median", Pipeline(median_steps), median_features)]

    for feature in constant_features:
        constant_steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy="constant",
                    fill_value=BUSINESS_CONSTANT_IMPUTATION[feature],
                    add_indicator=True,
                ),
            )
        ]
        if scale:
            constant_steps.append(("scaler", StandardScaler()))
        transformers.append(
            (f"business_constant_{feature}", Pipeline(constant_steps), [feature])
        )

    zero_steps = [
        (
            "imputer",
            SimpleImputer(strategy="constant", fill_value=0, add_indicator=True),
        )
    ]
    if scale:
        zero_steps.append(("scaler", StandardScaler()))
    if structural_zero_features:
        transformers.append(
            (
                "structural_zero",
                Pipeline(zero_steps),
                structural_zero_features,
            )
        )

    categorical_pipeline = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )
    transformers.append(
        ("categorical_unknown", categorical_pipeline, categorical_features)
    )
    return ColumnTransformer(
        transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_models(
    numeric_features: list[str], categorical_features: list[str]
) -> dict[str, Pipeline]:
    linear_preprocessor = make_preprocessor(
        numeric_features, categorical_features, scale=True
    )
    tree_preprocessor = make_preprocessor(
        numeric_features, categorical_features, scale=False
    )
    return {
        "dummy_prevalence": Pipeline(
            [
                ("preprocessor", clone(linear_preprocessor)),
                ("model", DummyClassifier(strategy="prior")),
            ]
        ),
        "logistic_unweighted": Pipeline(
            [
                ("preprocessor", clone(linear_preprocessor)),
                (
                    "model",
                    LogisticRegression(max_iter=3000, random_state=RANDOM_SEED),
                ),
            ]
        ),
        "logistic_balanced": Pipeline(
            [
                ("preprocessor", clone(linear_preprocessor)),
                (
                    "model",
                    LogisticRegression(
                        max_iter=3000,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "random_forest_balanced": Pipeline(
            [
                ("preprocessor", clone(tree_preprocessor)),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=400,
                        min_samples_leaf=8,
                        max_features="sqrt",
                        class_weight="balanced_subsample",
                        random_state=RANDOM_SEED,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def ranking_metrics(
    y_true: pd.Series, probability: np.ndarray, fraction: float
) -> dict[str, float]:
    y_array = np.asarray(y_true)
    k = max(1, int(np.ceil(len(y_array) * fraction)))
    ranked = np.argsort(-probability, kind="stable")
    selected = ranked[:k]
    positives = y_array.sum()
    threshold = float(probability[selected].min())
    return {
        "contacted": int(k),
        "threshold_at_capacity": threshold,
        "precision_at_capacity": float(y_array[selected].mean()),
        "recall_at_capacity": float(
            y_array[selected].sum() / positives if positives else np.nan
        ),
    }


def evaluate_model(
    model_name: str,
    model: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    split_name: str,
) -> tuple[dict[str, float | str], np.ndarray]:
    probability = model.predict_proba(X)[:, 1]
    capacity = ranking_metrics(y, probability, OUTREACH_FRACTION)
    row: dict[str, float | str] = {
        "model": model_name,
        "split": split_name,
        "rows": len(y),
        "positive_rate": float(y.mean()),
        "pr_auc": float(average_precision_score(y, probability)),
        "roc_auc": float(roc_auc_score(y, probability)),
        "brier_score": float(brier_score_loss(y, probability)),
        "log_loss": float(log_loss(y, probability, labels=[0, 1])),
        **capacity,
    }
    return row, probability


def tune_and_test_models(
    train: pd.DataFrame,
    validation: pd.DataFrame,
    test: pd.DataFrame,
    model_features: list[str],
    numeric_features: list[str],
    categorical_features: list[str],
    output_dir: Path,
) -> tuple[str, Pipeline, dict[str, Pipeline], pd.DataFrame, np.ndarray]:
    X_train, y_train = train[model_features], train["churn_label"].astype(int)
    X_validation = validation[model_features]
    y_validation = validation["churn_label"].astype(int)
    X_test, y_test = test[model_features], test["churn_label"].astype(int)

    models = build_models(numeric_features, categorical_features)
    validation_rows = []
    fitted_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        fitted_models[name] = model
        row, _ = evaluate_model(
            name, model, X_validation, y_validation, "validation"
        )
        validation_rows.append(row)

    validation_metrics = pd.DataFrame(validation_rows).sort_values(
        ["pr_auc", "recall_at_capacity"], ascending=False
    )
    validation_metrics.to_csv(output_dir / "model_validation_metrics.csv", index=False)
    winner_name = str(validation_metrics.iloc[0]["model"])

    development = pd.concat([train, validation], ignore_index=True)
    winner = clone(models[winner_name])
    winner.fit(
        development[model_features], development["churn_label"].astype(int)
    )
    test_row, test_probability = evaluate_model(
        winner_name, winner, X_test, y_test, "test"
    )
    pd.DataFrame([test_row]).to_csv(
        output_dir / "model_final_test_metrics.csv", index=False
    )

    threshold = float(test_row["threshold_at_capacity"])
    prediction = (test_probability >= threshold).astype(int)
    report = classification_report(
        y_test, prediction, output_dict=True, zero_division=0
    )
    (output_dir / "model_classification_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    pd.DataFrame(
        confusion_matrix(y_test, prediction),
        index=["actual_0", "actual_1"],
        columns=["predicted_0", "predicted_1"],
    ).to_csv(output_dir / "model_confusion_matrix.csv")

    scored = test[
        ["merchant_id", "cutoff_date", "cohort", "churn_label"]
    ].copy()
    scored["risk_score"] = test_probability
    scored = scored.sort_values(
        ["risk_score", "merchant_id"], ascending=[False, True]
    )
    scored["selected_for_outreach"] = scored["risk_score"] >= threshold
    scored.to_csv(output_dir / "model_test_scores.csv", index=False)

    plt.figure(figsize=(7, 5))
    for name, model in fitted_models.items():
        probability = model.predict_proba(X_validation)[:, 1]
        precision, recall, _ = precision_recall_curve(y_validation, probability)
        score = average_precision_score(y_validation, probability)
        plt.plot(recall, precision, label=f"{name} ({score:.3f})")
    plt.axhline(y_validation.mean(), color="gray", linestyle="--", label="prevalence")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Validation Precision-Recall Curves")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "model_validation_pr_curves.png", dpi=160)
    plt.close()

    CalibrationDisplay.from_predictions(
        y_test, test_probability, n_bins=6, strategy="quantile"
    )
    plt.title(f"Test Calibration: {winner_name}")
    plt.tight_layout()
    plt.savefig(output_dir / "model_test_calibration.png", dpi=160)
    plt.close()
    return winner_name, winner, fitted_models, validation_metrics, test_probability


def save_logistic_interpretation(
    fitted_models: dict[str, Pipeline], output_dir: Path
) -> None:
    logistic = fitted_models["logistic_balanced"]
    feature_names = logistic.named_steps["preprocessor"].get_feature_names_out()
    coefficients = logistic.named_steps["model"].coef_[0]
    explanation = pd.DataFrame(
        {
            "feature": feature_names,
            "coefficient": coefficients,
            "odds_ratio": np.exp(coefficients),
            "absolute_coefficient": np.abs(coefficients),
        }
    ).sort_values("absolute_coefficient", ascending=False)
    explanation.to_csv(output_dir / "explain_logistic_coefficients.csv", index=False)

    top = explanation.head(20).sort_values("coefficient")
    colors = np.where(top["coefficient"] >= 0, "#FF4D6D", "#169BD5")
    plt.figure(figsize=(9, 7))
    plt.barh(top["feature"], top["coefficient"], color=colors)
    plt.axvline(0, color="black", linewidth=0.8)
    plt.title("Balanced Logistic Regression: Top Coefficients")
    plt.xlabel("Coefficient (positive = higher churn risk)")
    plt.tight_layout()
    plt.savefig(output_dir / "explain_logistic_coefficients.png", dpi=160)
    plt.close()


def save_permutation_importance(
    winner: Pipeline,
    test: pd.DataFrame,
    model_features: list[str],
    output_dir: Path,
) -> None:
    result = permutation_importance(
        winner,
        test[model_features],
        test["churn_label"].astype(int),
        scoring="average_precision",
        n_repeats=20,
        random_state=RANDOM_SEED,
        n_jobs=-1,
    )
    importance = pd.DataFrame(
        {
            "feature": model_features,
            "importance_mean": result.importances_mean,
            "importance_std": result.importances_std,
        }
    ).sort_values("importance_mean", ascending=False)
    importance.to_csv(output_dir / "explain_permutation_importance.csv", index=False)

    top = importance.head(20).sort_values("importance_mean")
    plt.figure(figsize=(9, 7))
    plt.barh(top["feature"], top["importance_mean"], color="#3478F6")
    plt.xlabel("Decrease in test PR-AUC after permutation")
    plt.title("Global Permutation Importance")
    plt.tight_layout()
    plt.savefig(output_dir / "explain_permutation_importance.png", dpi=160)
    plt.close()


def save_shap_explanations(
    fitted_models: dict[str, Pipeline],
    test: pd.DataFrame,
    model_features: list[str],
    output_dir: Path,
) -> str:
    """对 Random Forest 生成 global 与 local SHAP 解释。"""
    try:
        import shap
    except ImportError:
        return "Skipped: install shap to create SHAP plots."

    forest = fitted_models["random_forest_balanced"]
    preprocessor = forest.named_steps["preprocessor"]
    model = forest.named_steps["model"]
    transformed = preprocessor.transform(test[model_features])
    feature_names = preprocessor.get_feature_names_out()
    transformed_frame = pd.DataFrame(transformed, columns=feature_names)

    sample = transformed_frame.sample(
        n=min(250, len(transformed_frame)), random_state=RANDOM_SEED
    )
    explainer = shap.TreeExplainer(model)
    values = explainer(sample)
    if values.values.ndim == 3:
        values = values[:, :, 1]

    shap.plots.bar(values, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(output_dir / "explain_shap_global_bar.png", dpi=160, bbox_inches="tight")
    plt.close()

    shap.plots.beeswarm(values, max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(
        output_dir / "explain_shap_beeswarm.png", dpi=160, bbox_inches="tight"
    )
    plt.close()

    risk = forest.predict_proba(test[model_features])[:, 1]
    highest_risk_position = int(np.argmax(risk))
    local_row = transformed_frame.iloc[[highest_risk_position]]
    local_values = explainer(local_row)
    if local_values.values.ndim == 3:
        local_values = local_values[:, :, 1]
    shap.plots.waterfall(local_values[0], max_display=20, show=False)
    plt.tight_layout()
    plt.savefig(
        output_dir / "explain_shap_highest_risk_waterfall.png",
        dpi=160,
        bbox_inches="tight",
    )
    plt.close()
    return "Created SHAP global bar, beeswarm, and local waterfall plots."


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    raw_tables = load_raw_tables(args.data_dir)
    connection, key_quality = register_sql_tables(raw_tables)
    key_quality.to_csv(args.output_dir / "data_key_quality.csv", index=False)
    try:
        feature_mart = build_feature_mart(connection)
    finally:
        connection.close()

    model_features, numeric_features, categorical_features = get_feature_lists(
        feature_mart
    )
    validate_feature_mart(feature_mart, model_features)
    feature_mart.to_csv(args.output_dir / "feature_mart_from_sql.csv", index=False)

    save_eda(
        feature_mart,
        model_features,
        numeric_features,
        categorical_features,
        args.output_dir,
    )
    train, validation, test = split_data(feature_mart)
    split_summary = pd.DataFrame(
        [
            {
                "split": name,
                "rows": len(frame),
                "merchants": frame["merchant_id"].nunique(),
                "min_cutoff": frame["cutoff_date"].min(),
                "max_cutoff": frame["cutoff_date"].max(),
                "churn_rate": frame["churn_label"].mean(),
            }
            for name, frame in [
                ("train", train),
                ("validation", validation),
                ("test", test),
            ]
        ]
    )
    split_summary.to_csv(args.output_dir / "model_split_summary.csv", index=False)

    winner_name, winner, fitted_models, validation_metrics, _ = tune_and_test_models(
        train,
        validation,
        test,
        model_features,
        numeric_features,
        categorical_features,
        args.output_dir,
    )
    save_logistic_interpretation(fitted_models, args.output_dir)
    save_permutation_importance(winner, test, model_features, args.output_dir)
    shap_status = (
        "Skipped by --skip-shap."
        if args.skip_shap
        else save_shap_explanations(
            fitted_models, test, model_features, args.output_dir
        )
    )

    print("\nFeature mart:", feature_mart.shape)
    print("Model features:", len(model_features))
    print("\nSplit summary:\n", split_summary.to_string(index=False))
    print("\nValidation metrics:\n", validation_metrics.to_string(index=False))
    print("\nSelected model:", winner_name)
    print("SHAP:", shap_status)
    print("Outputs:", args.output_dir.resolve())


if __name__ == "__main__":
    main()
