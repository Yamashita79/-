"""
Module 5: Similar Source Selection (KNN-style + Distance Weights)

本模块仅负责：
1. 为 target 从 source pool 中选择 top-k 相似源
2. 计算欧氏距离
3. 根据距离计算权重

不包含多源迁移训练逻辑。
"""

from __future__ import annotations

import logging
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

try:
    from environment import setup_logging
except ImportError:
    setup_logging = None


LOGGER_NAME = "experiment"


def _get_logger() -> logging.Logger:
    """获取项目统一日志器；若未初始化则按默认参数初始化。"""
    logger = logging.getLogger(LOGGER_NAME)
    if not logger.handlers and setup_logging is not None:
        setup_logging(log_level="INFO", log_file=None)
        logger = logging.getLogger(LOGGER_NAME)
    return logger


class SourceSelector:
    """相似源选择器：构建签名、计算距离、生成 top-k 与权重。"""

    def _validate_feature_columns(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> List[str]:
        """校验特征列是否存在并返回列表。"""
        cols = list(feature_cols)
        if not cols:
            raise ValueError("feature_cols must not be empty")
        missing = [c for c in cols if c not in df.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        return cols

    def _signature_from_df(self, df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
        """
        从单个序列 DataFrame 构建固定维度签名。

        说明：
        - 为避免序列长度不同导致向量维度不一致，默认使用统计签名。
        - 每个特征拼接 5 个统计量: mean/std/min/max/last。
        - 后续可替换为时间展开向量或更复杂表示。
        """
        if df.empty:
            return np.zeros(len(feature_cols) * 5, dtype=np.float64)

        ordered = df.sort_values("date") if "date" in df.columns else df.copy()
        signature_parts: List[float] = []

        for col in feature_cols:
            values = pd.to_numeric(ordered[col], errors="coerce").to_numpy(dtype=np.float64)
            values = values[~np.isnan(values)]
            if values.size == 0:
                signature_parts.extend([0.0, 0.0, 0.0, 0.0, 0.0])
                continue

            signature_parts.extend(
                [
                    float(np.mean(values)),
                    float(np.std(values)),
                    float(np.min(values)),
                    float(np.max(values)),
                    float(values[-1]),
                ]
            )

        return np.asarray(signature_parts, dtype=np.float64)

    def build_target_signature(self, target_df: pd.DataFrame, feature_cols: Sequence[str]) -> np.ndarray:
        """
        从 target 的短期历史构造相似性签名。

        Args:
            target_df: 某个 target 序列的 DataFrame。
            feature_cols: 用于构造签名的特征列。

        Returns:
            一维 numpy 向量。
        """
        logger = _get_logger()
        cols = self._validate_feature_columns(target_df, feature_cols)
        logger.info("[build_target_signature] Start. rows=%d features=%s", len(target_df), cols)

        signature = self._signature_from_df(target_df, cols)

        logger.info("[build_target_signature] Finished. signature_dim=%d", signature.shape[0])
        return signature

    def build_source_signatures(
        self,
        source_df: pd.DataFrame,
        feature_cols: Sequence[str],
        group_cols: Tuple[str, str] = ("entity_id", "item_id"),
    ) -> Tuple[List[Tuple], np.ndarray]:
        """
        对 source pool 按 group_cols 分组并构造签名。

        Args:
            source_df: source pool DataFrame。
            feature_cols: 用于构造签名的特征列。
            group_cols: source 序列分组键。

        Returns:
            source_keys: 每个 source 序列的键。
            source_signatures: shape=(num_sources, signature_dim) 的签名矩阵。
        """
        logger = _get_logger()
        cols = self._validate_feature_columns(source_df, feature_cols)
        for g in group_cols:
            if g not in source_df.columns:
                raise ValueError(f"Missing group column: {g}")

        logger.info(
            "[build_source_signatures] Start. rows=%d group_cols=%s features=%s",
            len(source_df),
            group_cols,
            cols,
        )

        source_keys: List[Tuple] = []
        signatures: List[np.ndarray] = []

        grouped = source_df.groupby(list(group_cols), sort=False)
        for key, group in grouped:
            source_keys.append(tuple(key) if isinstance(key, tuple) else (key,))
            signatures.append(self._signature_from_df(group, cols))

        if signatures:
            source_signatures = np.vstack(signatures).astype(np.float64)
        else:
            source_signatures = np.empty((0, len(cols) * 5), dtype=np.float64)

        logger.info(
            "[build_source_signatures] Finished. num_sources=%d signature_dim=%d",
            len(source_keys),
            source_signatures.shape[1] if source_signatures.ndim == 2 else 0,
        )
        return source_keys, source_signatures

    def compute_euclidean_distances(
        self,
        target_signature: np.ndarray,
        source_signatures: np.ndarray,
    ) -> np.ndarray:
        """
        计算 target 与所有 source 的欧氏距离。

        Args:
            target_signature: shape=(signature_dim,) 的 target 签名。
            source_signatures: shape=(num_sources, signature_dim) 的 source 签名矩阵。

        Returns:
            shape=(num_sources,) 的距离数组。
        """
        logger = _get_logger()

        tgt = np.asarray(target_signature, dtype=np.float64).reshape(-1)
        src = np.asarray(source_signatures, dtype=np.float64)

        if src.ndim != 2:
            raise ValueError("source_signatures must be a 2D array")
        if src.shape[0] == 0:
            return np.empty((0,), dtype=np.float64)
        if src.shape[1] != tgt.shape[0]:
            raise ValueError(
                "Signature dimension mismatch: "
                f"target_dim={tgt.shape[0]} source_dim={src.shape[1]}"
            )

        logger.info("[compute_euclidean_distances] Start. num_sources=%d", src.shape[0])
        distances = np.linalg.norm(src - tgt, axis=1)
        logger.info("[compute_euclidean_distances] Finished.")
        return distances

    def compute_source_weights(
        self,
        distances: np.ndarray,
        mode: str = "inverse_distance",
        eps: float = 1e-8,
    ) -> np.ndarray:
        """
        根据距离计算权重。

        支持模式：
        - inverse_distance:
          w_i = (1 / (d_i + eps)) / sum_j (1 / (d_j + eps))
        - raw_distance:
          w_i = d_i / sum_j d_j

        注意：raw_distance 模式中，距离越大权重越大，这通常与
        “越相似权重越大”的直觉相反，仅用于对照实验或兼容论文特定设定。

        Args:
            distances: 一维距离数组。
            mode: 权重模式。
            eps: 数值稳定项。

        Returns:
            一维权重数组。
        """
        logger = _get_logger()
        d = np.asarray(distances, dtype=np.float64).reshape(-1)

        if d.size == 0:
            return np.empty((0,), dtype=np.float64)
        if np.any(d < 0):
            raise ValueError("Distances must be non-negative")

        logger.info("[compute_source_weights] Start. mode=%s num_sources=%d", mode, d.size)

        if mode == "inverse_distance":
            scores = 1.0 / (d + eps)
            denom = float(np.sum(scores))
            if denom <= 0:
                weights = np.full_like(d, fill_value=1.0 / d.size)
            else:
                weights = scores / denom
        elif mode == "raw_distance":
            denom = float(np.sum(d))
            if denom <= 0:
                weights = np.full_like(d, fill_value=1.0 / d.size)
            else:
                weights = d / denom
        else:
            raise ValueError("Unsupported mode. Use 'inverse_distance' or 'raw_distance'.")

        logger.info("[compute_source_weights] Finished. weight_sum=%.8f", float(np.sum(weights)))
        return weights

    def select_top_k_sources(
        self,
        target_df: pd.DataFrame,
        source_df: pd.DataFrame,
        feature_cols: Sequence[str],
        k: int = 3,
        group_cols: Tuple[str, str] = ("entity_id", "item_id"),
        weight_mode: str = "inverse_distance",
    ) -> Dict[str, object]:
        """
        选择 top-k 相似 source，并返回距离与权重。

        Args:
            target_df: target 序列 DataFrame。
            source_df: source pool DataFrame。
            feature_cols: 签名特征列。
            k: 选择的 source 数量。
            group_cols: source 分组键。
            weight_mode: 权重模式，见 compute_source_weights。

        Returns:
                        结构化结果（sources 按距离升序）：
                        {
                            "meta": {
                                "weight_mode": str,
                                "target_signature_dim": int,
                                "feature_cols": list[str]
                            },
                            "sources": [
                                {
                                    "source_key": (...),
                                    "distance": float,
                                    "weight": float
                                },
                                ...
                            ]
                        }

                        新增返回字段用于后续多源迁移模块的调试和追踪：
                        - meta.weight_mode
                        - meta.target_signature_dim
                        - meta.feature_cols
        """
        logger = _get_logger()
        logger.info("[select_top_k_sources] Start. k=%d weight_mode=%s", k, weight_mode)

        if k <= 0:
            raise ValueError("k must be positive")

        target_signature = self.build_target_signature(target_df, feature_cols)
        source_keys, source_signatures = self.build_source_signatures(
            source_df=source_df,
            feature_cols=feature_cols,
            group_cols=group_cols,
        )

        result_payload: Dict[str, object] = {
            "meta": {
                "weight_mode": weight_mode,
                "target_signature_dim": int(target_signature.shape[0]),
                "feature_cols": list(feature_cols),
            },
            "sources": [],
        }

        if len(source_keys) == 0:
            logger.info("[select_top_k_sources] No source sequences found. Return empty result.")
            return result_payload

        distances = self.compute_euclidean_distances(target_signature, source_signatures)

        top_k = min(k, len(source_keys))
        sorted_indices = np.argsort(distances)
        selected_indices = sorted_indices[:top_k]

        selected_distances = distances[selected_indices]
        selected_weights = self.compute_source_weights(selected_distances, mode=weight_mode)

        results: List[Dict[str, object]] = []
        for idx, w in zip(selected_indices, selected_weights):
            results.append(
                {
                    "source_key": source_keys[int(idx)],
                    "distance": float(distances[int(idx)]),
                    "weight": float(w),
                }
            )

        # 按距离从小到大排序，确保输出稳定。
        results = sorted(results, key=lambda x: x["distance"])

        logger.info(
            "[select_top_k_sources] Finished. selected=%d weight_sum=%.8f",
            len(results),
            float(sum(float(r["weight"]) for r in results)),
        )
        result_payload["sources"] = results
        return result_payload
