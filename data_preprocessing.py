"""
数据预处理与滑窗构建模块

本模块只负责数据处理流程，不包含任何模型与训练逻辑。
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

try:
    from environment import setup_logging
except ImportError:
    setup_logging = None


LOGGER_NAME = "experiment"
_NON_FEATURE_COLUMNS = {"date", "entity_id", "item_id"}


def _get_logger() -> logging.Logger:
    """获取项目统一日志器；若未初始化则按默认参数初始化。"""
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers and setup_logging is not None:
        setup_logging(log_level="INFO", log_file=None)
        logger = logging.getLogger(LOGGER_NAME)
    return logger


def _log_raw_schema(logger: logging.Logger, dataset_name: str, raw_df: pd.DataFrame) -> List[str]:
    """记录输入列名、dtype，并返回 object/string 列。"""
    logger.info("[load_dataset] Raw columns for %s: %s", dataset_name, list(raw_df.columns))
    dtypes_map = {col: str(dtype) for col, dtype in raw_df.dtypes.items()}
    logger.info("[load_dataset] Raw dtypes for %s: %s", dataset_name, dtypes_map)

    object_cols = [
        col
        for col in raw_df.columns
        if pd.api.types.is_object_dtype(raw_df[col]) or pd.api.types.is_string_dtype(raw_df[col])
    ]
    if object_cols:
        logger.warning("Detected mixed/object dtype columns: %s", object_cols)
    return object_cols


def _coerce_numeric_column(df: pd.DataFrame, col: str, logger: logging.Logger, dataset_name: str) -> None:
    """将列强制清洗为数值并记录清洗前后信息。"""
    before_dtype = str(df[col].dtype)
    raw_series = df[col]

    cleaned = raw_series.astype("string").str.strip()
    cleaned = cleaned.replace(r"^\s*$", pd.NA, regex=True)
    cleaned = cleaned.replace(r"(?i)^(NA|N/A|-|NULL|NONE|NAN)$", pd.NA, regex=True)
    cleaned = cleaned.str.replace(",", "", regex=False)
    cleaned = cleaned.str.replace(r"[^\d\.+\-eE]", "", regex=True)
    cleaned = cleaned.replace(r"^\s*$", pd.NA, regex=True)

    numeric = pd.to_numeric(cleaned, errors="coerce")
    coercion_nan_count = int((raw_series.notna() & numeric.isna()).sum())
    df[col] = numeric

    logger.info(
        "[load_dataset] Dataset2 column cleaned: column=%s before_dtype=%s after_dtype=%s coercion_nan_count=%d",
        col,
        before_dtype,
        str(df[col].dtype),
        coercion_nan_count,
    )


def _clean_dataset2_raw_columns(raw_df: pd.DataFrame, logger: logging.Logger) -> pd.DataFrame:
    """最小清洗 Dataset2 混合类型列，避免 object/mixed 污染后续流程。"""
    cleaned_df = raw_df.copy()
    object_cols = _log_raw_schema(logger, "Dataset2", cleaned_df)
    if not object_cols:
        return cleaned_df

    # Dataset2 中这些字段应为数值（含可转为数值的假日编码），统一按数值清洗。
    expected_numeric_cols = {
        "Store",
        "DayOfWeek",
        "Sales",
        "Customers",
        "Open",
        "Promo",
        "StateHoliday",
        "SchoolHoliday",
    }

    for col in object_cols:
        if col in expected_numeric_cols:
            _coerce_numeric_column(cleaned_df, col, logger, dataset_name="Dataset2")
        else:
            before_dtype = str(cleaned_df[col].dtype)
            cleaned_df[col] = cleaned_df[col].astype("string")
            logger.info(
                "[load_dataset] Dataset2 column cleaned: column=%s before_dtype=%s after_dtype=%s coercion_nan_count=%d",
                col,
                before_dtype,
                str(cleaned_df[col].dtype),
                0,
            )

    return cleaned_df


def _ensure_base_columns(df: pd.DataFrame) -> pd.DataFrame:
    """校验标准字段是否齐全。"""
    required = {"date", "entity_id", "item_id", "sales"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return df


def _safe_int(value: Any, default: int) -> int:
    """将值安全转换为整数。"""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def _get_cfg(config: Any, key: str, default: Any = None) -> Any:
    """统一读取 dict 或 Config 对象中的配置值。"""
    if config is None:
        return default

    if hasattr(config, "get"):
        try:
            value = config.get(key, default)
            return default if value is None else value
        except TypeError:
            pass

    current = config
    for part in key.split("."):
        if isinstance(current, dict):
            current = current.get(part)
        else:
            current = getattr(current, part, None)
        if current is None:
            return default
    return current


def _standardize_dataset1(df: pd.DataFrame) -> pd.DataFrame:
    """标准化 Dataset1 字段。"""
    col_map = {
        "date": "date",
        "store": "entity_id",
        "item": "item_id",
        "sales": "sales",
    }
    renamed = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    return renamed


def _standardize_dataset2(df: pd.DataFrame) -> pd.DataFrame:
    """标准化 Dataset2 字段。"""
    col_map = {
        "Date": "date",
        "Store": "item_id",
        "Sales": "sales",
        "Promo": "promo",
        "Open": "store_open",
        "Customers": "customer_count",
        "StateHoliday": "holiday",
    }
    renamed = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})
    renamed["entity_id"] = 1
    if "SchoolHoliday" in df.columns and "holiday" in renamed.columns:
        renamed["holiday"] = (
            pd.to_numeric(renamed["holiday"], errors="coerce").fillna(0)
            + pd.to_numeric(df["SchoolHoliday"], errors="coerce").fillna(0)
        ).clip(upper=1)
    elif "SchoolHoliday" in df.columns:
        renamed["holiday"] = pd.to_numeric(df["SchoolHoliday"], errors="coerce").fillna(0)
    return renamed


def _standardize_dataset3(df: pd.DataFrame) -> pd.DataFrame:
    """将 Dataset3 宽表转换为长表并标准化字段。"""
    date_col = "DATE" if "DATE" in df.columns else "date"
    qty_cols = [c for c in df.columns if c.upper().startswith("QTY_")]
    promo_cols = [c for c in df.columns if c.upper().startswith("PROMO_")]

    if not qty_cols:
        raise ValueError("Dataset3 requires QTY_* columns")

    qty_long = df[[date_col] + qty_cols].melt(
        id_vars=[date_col], var_name="qty_key", value_name="sales"
    )
    qty_meta = qty_long["qty_key"].str.extract(r"QTY_(B\d+)_(\d+)")
    qty_long["entity_id"] = qty_meta[0]
    qty_long["item_id"] = pd.to_numeric(qty_meta[1], errors="coerce")

    if promo_cols:
        promo_long = df[[date_col] + promo_cols].melt(
            id_vars=[date_col], var_name="promo_key", value_name="promo"
        )
        promo_meta = promo_long["promo_key"].str.extract(r"PROMO_(B\d+)_(\d+)")
        promo_long["entity_id"] = promo_meta[0]
        promo_long["item_id"] = pd.to_numeric(promo_meta[1], errors="coerce")
        merged = qty_long.merge(
            promo_long[[date_col, "entity_id", "item_id", "promo"]],
            on=[date_col, "entity_id", "item_id"],
            how="left",
        )
    else:
        merged = qty_long

    merged = merged.rename(columns={date_col: "date"})
    return merged


def load_dataset(dataset_name: str, data_path: str) -> pd.DataFrame:
    """
    读取并标准化数据集。

    Args:
        dataset_name: 数据集名称，支持 Dataset1 / Dataset2 / Dataset3
        data_path: CSV 文件路径

    Returns:
        标准字段DataFrame，至少包含 date/entity_id/item_id/sales
    """
    logger = _get_logger()
    logger.info("[load_dataset] Start loading dataset=%s from %s", dataset_name, data_path)

    raw_df = pd.read_csv(data_path, low_memory=False)
    name = dataset_name.strip().lower()

    if name != "dataset2":
        _log_raw_schema(logger, dataset_name, raw_df)

    if name == "dataset1":
        df = _standardize_dataset1(raw_df)
    elif name == "dataset2":
        raw_df = _clean_dataset2_raw_columns(raw_df, logger)
        df = _standardize_dataset2(raw_df)
    elif name == "dataset3":
        df = _standardize_dataset3(raw_df)
    else:
        raise ValueError("Unsupported dataset_name. Use Dataset1, Dataset2, or Dataset3.")

    df = _ensure_base_columns(df).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    before_drop = len(df)
    df = df.dropna().sort_values(["date", "entity_id", "item_id"]).reset_index(drop=True)
    logger.info(
        "[load_dataset] Finished. rows_before_dropna=%d rows_after_dropna=%d columns=%s",
        before_drop,
        len(df),
        list(df.columns),
    )
    return df


def extract_datetime_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    提取时间字段 year/month/week/day。

    Args:
        df: 含 date 列的DataFrame

    Returns:
        增强后的DataFrame
    """
    logger = _get_logger()
    logger.info("[extract_datetime_features] Start.")

    out = df.copy()
    out["date"] = pd.to_datetime(out["date"], errors="coerce")
    out["year"] = out["date"].dt.year
    out["month"] = out["date"].dt.month
    out["week"] = out["date"].dt.isocalendar().week.astype(int)
    out["day"] = out["date"].dt.day
    out = out.dropna().sort_values(["date", "entity_id", "item_id"]).reset_index(drop=True)

    logger.info("[extract_datetime_features] Finished. columns=%s", list(out.columns))
    return out


def _infer_source_target_items(df: pd.DataFrame, config: Any) -> Tuple[List[int], List[int]]:
    """根据配置或默认规则推断 source/target 的 item_id 列表。"""
    unique_items = sorted(pd.Series(df["item_id"]).dropna().unique().tolist())
    if not unique_items:
        raise ValueError("No item_id values found.")

    source_items = _get_cfg(config, "preprocessing.source_item_ids", None)
    target_items = _get_cfg(config, "preprocessing.target_item_ids", None)

    if source_items and target_items:
        return [int(x) for x in source_items], [int(x) for x in target_items]

    target_item_from_cfg = _get_cfg(config, "dataset.target_product_id", None)
    if target_item_from_cfg is not None:
        target_item = _safe_int(target_item_from_cfg, default=int(unique_items[-1]))
    elif 10 in unique_items:
        target_item = 10
    else:
        target_item = int(unique_items[-1])

    target = [target_item]

    # 兼容论文 Dataset1 示例：当 target=10 且 item 1-9 全存在时，默认 source=1..9。
    default_source_block = list(range(1, 10))
    if target_item == 10 and all(item in unique_items for item in default_source_block):
        source = default_source_block
    else:
        source = [int(x) for x in unique_items if int(x) not in target]

    return source, target


def build_source_target_split(df: pd.DataFrame, config: Any) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    构建 Source/Target 子集。

    规则:
    - Source: 使用完整历史
    - Target: 仅保留最近约7个月，其中前约1个月用于 train+val，后约6个月用于 test

    Args:
        df: 标准化后的DataFrame
        config: 配置对象或字典

    Returns:
        (source_df, target_df)
    """
    logger = _get_logger()
    logger.info("[build_source_target_split] Start.")

    sorted_df = df.sort_values(["date", "entity_id", "item_id"]).reset_index(drop=True)
    source_items, target_items = _infer_source_target_items(sorted_df, config)

    source_df = sorted_df[sorted_df["item_id"].isin(source_items)].copy()
    target_df = sorted_df[sorted_df["item_id"].isin(target_items)].copy()

    target_train_val_days = _safe_int(_get_cfg(config, "preprocessing.target_train_val_days", 30), 30)
    target_test_days = _safe_int(_get_cfg(config, "preprocessing.target_test_days", 180), 180)
    total_days = target_train_val_days + target_test_days

    if not target_df.empty:
        target_max_date = target_df["date"].max()
        target_min_date = target_max_date - pd.Timedelta(days=total_days - 1)
        target_df = target_df[target_df["date"] >= target_min_date].copy()

        target_df.attrs["split_role"] = "target"
        target_df.attrs["split_mode"] = _get_cfg(config, "preprocessing.target_split_mode", "ratio")
        target_df.attrs["split_config"] = {
            "train_ratio": _get_cfg(config, "preprocessing.target_train_ratio", 0.067),
            "val_ratio": _get_cfg(config, "preprocessing.target_val_ratio", 0.067),
            "test_ratio": _get_cfg(config, "preprocessing.target_test_ratio", 0.866),
            "date_boundaries": _get_cfg(config, "preprocessing.target_date_boundaries", {}),
        }

    source_df.attrs["split_role"] = "source"
    source_df.attrs["split_mode"] = _get_cfg(config, "preprocessing.source_split_mode", "ratio")
    source_df.attrs["split_config"] = {
        "train_ratio": _get_cfg(config, "preprocessing.source_train_ratio", 0.8),
        "val_ratio": _get_cfg(config, "preprocessing.source_val_ratio", 0.1),
        "test_ratio": _get_cfg(config, "preprocessing.source_test_ratio", 0.1),
        "date_boundaries": _get_cfg(config, "preprocessing.source_date_boundaries", {}),
    }

    logger.info(
        "[build_source_target_split] source_items=%s target_items=%s source_rows=%d target_rows=%d",
        source_items,
        target_items,
        len(source_df),
        len(target_df),
    )
    return source_df, target_df


def _split_by_ratio(df: pd.DataFrame, train_ratio: float, val_ratio: float) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按时间比例划分数据集。"""
    ordered = df.sort_values(["date", "entity_id", "item_id"]).reset_index(drop=True)
    unique_dates = ordered["date"].drop_duplicates().sort_values().to_numpy()
    n_dates = len(unique_dates)
    if n_dates < 3:
        raise ValueError("At least 3 unique dates are required for temporal split.")

    train_end = max(1, int(n_dates * train_ratio))
    val_end = max(train_end + 1, int(n_dates * (train_ratio + val_ratio)))
    val_end = min(val_end, n_dates - 1)

    train_dates = unique_dates[:train_end]
    val_dates = unique_dates[train_end:val_end]
    test_dates = unique_dates[val_end:]

    train_df = ordered[ordered["date"].isin(train_dates)].copy()
    val_df = ordered[ordered["date"].isin(val_dates)].copy()
    test_df = ordered[ordered["date"].isin(test_dates)].copy()

    return train_df, val_df, test_df


def _split_by_dates(df: pd.DataFrame, date_boundaries: Dict[str, Any]) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """按明确日期边界划分数据集。"""
    ordered = df.sort_values(["date", "entity_id", "item_id"]).reset_index(drop=True)

    train_end = pd.to_datetime(date_boundaries.get("train_end"), errors="coerce")
    val_end = pd.to_datetime(date_boundaries.get("val_end"), errors="coerce")

    if pd.isna(train_end) or pd.isna(val_end):
        raise ValueError("For date split, split_config.date_boundaries must include train_end and val_end.")

    train_df = ordered[ordered["date"] <= train_end].copy()
    val_df = ordered[(ordered["date"] > train_end) & (ordered["date"] <= val_end)].copy()
    test_df = ordered[ordered["date"] > val_end].copy()
    return train_df, val_df, test_df


def temporal_split_by_ratio_or_dates(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    时间序列切分，支持日期边界模式和比例模式。

    行为说明:
    - 当 df.attrs["split_mode"] == "dates" 时按日期切分
    - 否则按比例切分
    - 若无显式配置，根据 split_role 使用默认比例
      source: 0.8/0.1/0.1
      target: 0.067/0.067/0.866

    Args:
        df: 输入DataFrame

    Returns:
        (train_df, val_df, test_df)
    """
    logger = _get_logger()
    role = str(df.attrs.get("split_role", "source")).lower()
    mode = str(df.attrs.get("split_mode", "ratio")).lower()
    split_config = df.attrs.get("split_config", {}) or {}

    logger.info("[temporal_split_by_ratio_or_dates] Start. role=%s mode=%s", role, mode)

    if mode == "dates":
        boundaries = split_config.get("date_boundaries", {}) if isinstance(split_config, dict) else {}
        train_df, val_df, test_df = _split_by_dates(df, boundaries)
    else:
        if role == "target":
            train_ratio = float(split_config.get("train_ratio", 0.067))
            val_ratio = float(split_config.get("val_ratio", 0.067))
        else:
            train_ratio = float(split_config.get("train_ratio", 0.8))
            val_ratio = float(split_config.get("val_ratio", 0.1))
        train_df, val_df, test_df = _split_by_ratio(df, train_ratio, val_ratio)

    logger.info(
        "[temporal_split_by_ratio_or_dates] Finished. train=%d val=%d test=%d",
        len(train_df),
        len(val_df),
        len(test_df),
    )
    return train_df, val_df, test_df


def _infer_feature_columns(df: pd.DataFrame) -> List[str]:
    """推断用于归一化与建模的数值特征列。"""
    exclude = {"date"}
    num_cols = [c for c in df.columns if c not in exclude and pd.api.types.is_numeric_dtype(df[c])]
    if "sales" in num_cols:
        ordered = ["sales"] + [c for c in num_cols if c != "sales"]
        return ordered
    return num_cols


def _assert_no_object_feature_columns(df: pd.DataFrame, where: str) -> None:
    """严格校验建模候选列，禁止 object/string 混入。"""
    candidate_cols = [c for c in df.columns if c not in _NON_FEATURE_COLUMNS]
    bad_cols = [
        c
        for c in candidate_cols
        if pd.api.types.is_object_dtype(df[c]) or pd.api.types.is_string_dtype(df[c])
    ]
    if bad_cols:
        dtype_map = {c: str(df[c].dtype) for c in bad_cols}
        raise ValueError(
            f"Non-numeric feature candidates detected before {where}: {dtype_map}. "
            "Please clean or drop these columns from feature_cols."
        )


def normalize_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, MinMaxScaler, List[str]]:
    """
    对数值特征进行 MinMax 归一化。

    约束:
    - 只在 train 上 fit
    - val/test 使用同一 scaler transform

    Args:
        train_df: 训练集
        val_df: 验证集
        test_df: 测试集

    Returns:
        (train_scaled, val_scaled, test_scaled, scaler, feature_columns)
    """
    logger = _get_logger()
    logger.info("[normalize_features] Start.")

    _assert_no_object_feature_columns(train_df, where="normalize_features(train_df)")
    _assert_no_object_feature_columns(val_df, where="normalize_features(val_df)")
    _assert_no_object_feature_columns(test_df, where="normalize_features(test_df)")

    feature_columns = _infer_feature_columns(train_df)
    if not feature_columns:
        raise ValueError("No numeric feature columns found for normalization.")

    scaler = MinMaxScaler()
    train_scaled = train_df.copy()
    val_scaled = val_df.copy()
    test_scaled = test_df.copy()

    # 先显式转为float，避免将浮点归一化结果写回整型列触发兼容性告警。
    for frame in (train_scaled, val_scaled, test_scaled):
        for col in feature_columns:
            frame[col] = frame[col].astype(np.float64)

    scaler.fit(train_df[feature_columns])

    train_values = scaler.transform(train_df[feature_columns])
    val_values = scaler.transform(val_df[feature_columns])
    test_values = scaler.transform(test_df[feature_columns])

    for idx, col in enumerate(feature_columns):
        train_scaled[col] = train_values[:, idx]
        val_scaled[col] = val_values[:, idx]
        test_scaled[col] = test_values[:, idx]

    logger.info("[normalize_features] Finished. features=%s", feature_columns)
    return train_scaled, val_scaled, test_scaled, scaler, feature_columns


def build_tabular_sequence(
    df: pd.DataFrame,
    horizon: int,
    window_size: int = 10,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    构建滑窗序列数据。

    定义:
    - X: (samples, window_size, num_features)
    - y: (samples,)
    - y_t = t + horizon 的 sales

    Args:
        df: 输入DataFrame
        horizon: 预测步长
        window_size: 历史窗口长度

    Returns:
        (X, y)
    """
    logger = _get_logger()
    logger.info("[build_tabular_sequence] Start. horizon=%d window_size=%d", horizon, window_size)

    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if window_size <= 0:
        raise ValueError("window_size must be positive")

    ordered = df.sort_values(["entity_id", "item_id", "date"]).reset_index(drop=True)
    _assert_no_object_feature_columns(ordered, where="build_tabular_sequence")
    feature_columns = _infer_feature_columns(ordered)
    if "sales" not in feature_columns:
        raise ValueError("sales column is required to build targets")

    group_cols = ["entity_id", "item_id"]
    x_list: List[np.ndarray] = []
    y_list: List[float] = []

    for _, group in ordered.groupby(group_cols, sort=False):
        g = group.sort_values("date").reset_index(drop=True)
        values = g[feature_columns].to_numpy(dtype=np.float32)
        sales_values = g["sales"].to_numpy(dtype=np.float32)
        n = len(g)
        max_end = n - horizon

        for end_idx in range(window_size - 1, max_end):
            start_idx = end_idx - window_size + 1
            target_idx = end_idx + horizon
            if target_idx >= n:
                continue
            x_list.append(values[start_idx : end_idx + 1])
            y_list.append(float(sales_values[target_idx]))

    if x_list:
        X = np.asarray(x_list, dtype=np.float32)
        y = np.asarray(y_list, dtype=np.float32)
    else:
        X = np.empty((0, window_size, len(feature_columns)), dtype=np.float32)
        y = np.empty((0,), dtype=np.float32)

    logger.info("[build_tabular_sequence] Finished. X_shape=%s y_shape=%s", X.shape, y.shape)
    return X, y


def to_cnn_tensor(X: np.ndarray) -> np.ndarray:
    """
    将输入转换为 CNN 所需 3D 张量。

    Args:
        X: 输入数组

    Returns:
        形状为 (samples, window_size, num_features) 的 float32 数组
    """
    logger = _get_logger()
    arr = np.asarray(X, dtype=np.float32)
    if arr.ndim != 3:
        raise ValueError(f"Expected 3D tensor, got shape {arr.shape}")
    logger.info("[to_cnn_tensor] Tensor ready. shape=%s", arr.shape)
    return arr
