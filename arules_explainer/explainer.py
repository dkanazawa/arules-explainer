"""
explainer.py

機械学習モデルの重要特徴量を R arules で関連ルール分析し、
モデルの予測根拠を解釈する ArulesExplainer クラス。
"""

from __future__ import annotations

from typing import Union

import numpy as np
import pandas as pd
import polars as pl

from .docker_bridge import DEFAULT_IMAGE, run_apriori


# ==========================================
# ヘルパー関数
# ==========================================

def _binning_for_rules(df_rules_pd_input: pd.DataFrame) -> pd.DataFrame:
    """
    R の関連ルール分析用にデータを前処理する (Null 安全版)

    - Target: category (factor)
    - 0/1/Null のみの列: bool/None (logical with NA)
    - それ以外: category (factor)
    """
    df = df_rules_pd_input.copy()

    # 1. 数値変数のビン化 (Target 以外)
    for col in df.select_dtypes(include=["number"]).columns:
        if col == "Target":
            continue
        if df[col].nunique() <= 5:
            continue

        is_na = df[col].isna()

        try:
            df[col] = pd.qcut(df[col], q=3, duplicates="drop").astype(object).astype(str)
        except ValueError:
            df[col] = df[col].astype(str)

        if is_na.any():
            df.loc[is_na, col] = pd.NA

    # 2. Target のラベル化
    df["Target"] = df["Target"].apply(lambda x: "1" if x == 1 else "0")
    df["Target"] = df["Target"].astype("category")

    # 3. 型の最終調整
    valid_bools = {0, 1, 0.0, 1.0, False, True, "0", "1", "0.0", "1.0"}
    bool_map = {
        0: False, 0.0: False, "0": False, "0.0": False, False: False,
        1: True,  1.0: True,  "1": True,  "1.0": True,  True: True,
    }

    for col in df.columns:
        if col == "Target":
            continue

        unique_vals = set(df[col].dropna().unique())
        is_na = df[col].isna()

        if len(unique_vals) == 0 or unique_vals.issubset(valid_bools):
            df[col] = df[col].map(bool_map)
            df[col] = df[col].astype(object)
        else:
            df[col] = df[col].astype(str).astype("category")

        if is_na.any():
            df.loc[is_na, col] = None

    return df


def _parse_r_rules(rule_str: str) -> frozenset:
    """
    R arules の出力形式（"{item1,item2} => {Target=1}"）から
    antecedents を frozenset として抽出する。
    """
    rule_str = str(rule_str).strip()

    if "=>" not in rule_str:
        print(f"  WARNING: No '=>' found in rule: {repr(rule_str)}")
        return frozenset()

    lhs_str = rule_str.split("=>")[0].strip()
    lhs_str = lhs_str.replace("{", "").replace("}", "").strip()

    if not lhs_str:
        print(f"  WARNING: Empty LHS for rule: {repr(rule_str)}")
        return frozenset()

    items = []
    current_item: list[str] = []
    paren_depth = 0

    for char in lhs_str:
        if char == "(":
            paren_depth += 1
            current_item.append(char)
        elif char == ")":
            paren_depth -= 1
            current_item.append(char)
        elif char == "," and paren_depth == 0:
            item = "".join(current_item).strip()
            if item:
                items.append(item)
            current_item = []
        else:
            current_item.append(char)

    if current_item:
        item = "".join(current_item).strip()
        if item:
            items.append(item)

    return frozenset(items)


def _correct_metrics_for_original_distribution(
    rules_df: pd.DataFrame,
    weight_info: dict,
) -> pd.DataFrame:
    """
    リバランス後のメトリクスをオリジナルのN数分布に補正する。
    """
    rules_corrected = rules_df.copy()

    pos_sampling_rate = weight_info["pos_sampling_rate"]
    neg_sampling_rate = weight_info["neg_sampling_rate"]
    sampling_rate = weight_info["sampling_rate"]

    print(f"\n--- Correcting Metrics for Original Distribution ---")
    print(f"Rebalanced: {weight_info['rebalanced_pos_count']} pos / {weight_info['rebalanced_neg_count']} neg")
    print(f"Original:   {weight_info['original_pos_count']} pos / {weight_info['original_neg_count']} neg")

    rules_corrected["support_corrected"] = rules_df["support"] * sampling_rate
    rules_corrected["confidence_corrected"] = rules_df["confidence"] / (
        rules_df["confidence"] / pos_sampling_rate
        + (1 - rules_df["confidence"]) / neg_sampling_rate
    )
    rules_corrected["lift_corrected"] = (
        rules_df["lift"] / sampling_rate * pos_sampling_rate
        / (
            rules_df["confidence"] / pos_sampling_rate
            + (1 - rules_df["confidence"]) / neg_sampling_rate
        )
    )

    rules_corrected["support_corrected"] = rules_corrected["support_corrected"].clip(0, 1)
    rules_corrected["confidence_corrected"] = rules_corrected["confidence_corrected"].clip(0, 1)

    print(
        f"補正前 - support range: [{rules_corrected['support'].min():.6f}, {rules_corrected['support'].max():.6f}]"
    )
    print(
        f"補正後 - support range: [{rules_corrected['support_corrected'].min():.6f}, {rules_corrected['support_corrected'].max():.6f}]"
    )

    return rules_corrected


# ==========================================
# メインクラス
# ==========================================

class ArulesExplainer:
    """
    機械学習モデルの重要特徴量を R arules で関連ルール分析し、解釈するクラス。

    LightGBM など任意のモデルから得た重要特徴量リスト（top_features）を受け取り、
    それらを含む関連ルールのみを抽出することで、モデルの予測根拠を説明する。

    Parameters
    ----------
    df : pl.DataFrame or pd.DataFrame
        分析対象のデータフレーム。`target_col` 列を含むこと。
    target_col : str
        目的変数の列名。
    target_value : scalar
        陽性クラスの値（例: 1, "Yes", "疾患あり"）。
    top_features : list[str]
        重要特徴量の名前リスト（モデルの feature importance 上位 N 件など）。
        None の場合は全特徴量を対象とする。
    drop_cols : list[str], optional
        モデル構築に使用しないカラム（IDなど）。
    docker_image : str
        使用する Docker イメージ名。
    """

    def __init__(
        self,
        df: Union[pl.DataFrame, pd.DataFrame],
        target_col: str,
        target_value,
        top_features: list[str] | None = None,
        drop_cols: list[str] | None = None,
        docker_image: str = DEFAULT_IMAGE,
    ) -> None:
        # Polars → Pandas に統一
        if isinstance(df, pl.DataFrame):
            self._df_pl = df
            self._df_pd = df.to_pandas()
        else:
            self._df_pl = pl.from_pandas(df)
            self._df_pd = df.copy()

        self.target_col = target_col
        self.target_value = target_value
        self.top_features = set(top_features) if top_features is not None else None
        self.drop_cols = drop_cols or []
        self.docker_image = docker_image

        # 結果格納
        self.common_rules: pd.DataFrame | None = None
        self.common_rules_unfiltered: pd.DataFrame | None = None
        self.rules_importance: pd.DataFrame | None = None

        # 内部用（バイナリ Target を持つ Polars DataFrame）
        self._df_base: pl.DataFrame | None = None
        self._df_rules_base: pl.DataFrame | None = None
        self._rebalance_for_rules = None

    # ------------------------------------------------------------------
    # 内部メソッド
    # ------------------------------------------------------------------

    def _prepare_data(self) -> None:
        """Target をバイナリ化し、drop_cols を除去したデータを準備する"""
        df = self._df_pl.with_columns(
            pl.col(self.target_col).eq(self.target_value).cast(pl.Int8)
            .fill_null(0).alias("Target")
        ).drop(self.target_col)

        if self.drop_cols:
            df = df.drop([c for c in self.drop_cols if c in df.columns])

        self._df_base = df

    def _prepare_rules_data(self, variance_threshold: float, sample_n: int) -> None:
        """低分散カラムを除去し、リバランス関数を生成する"""
        print(f"\n--- Preparing Association Rules Data ---")

        df = self._df_base
        n_rows = df.height
        cols_to_drop = []

        for col in df.columns:
            if col == "Target":
                continue
            try:
                top_count = df.select(
                    pl.col(col).value_counts(sort=True).struct.field("count").first()
                ).item()
                if top_count / n_rows > variance_threshold:
                    cols_to_drop.append(col)
            except Exception:
                continue

        self._df_rules_base = df.drop(cols_to_drop)
        print(f"Dropped {len(cols_to_drop)} low variance columns")
        print(f"Rules analysis data shape: {self._df_rules_base.shape}")

        actual_sample_n = min(sample_n, self._df_rules_base.height)
        if actual_sample_n < sample_n:
            print(
                f"データ数 ({self._df_rules_base.height}) が sample_n ({sample_n}) より少ないため、"
                f"sample_n={actual_sample_n} として処理します"
            )
        self._rebalance_for_rules = self._make_rebalance_for_rules(actual_sample_n)

    def _make_rebalance_for_rules(self, sample_n: int):
        """リバランス関数のクロージャを作成する"""
        df_rules_base = self._df_rules_base
        _original_pos_count = int((self._df_base["Target"] == 1).sum())
        _original_neg_count = int((self._df_base["Target"] == 0).sum())
        total = self._df_base["Target"].shape[0]
        _original_pos_rate = _original_pos_count / total
        _original_neg_rate = _original_neg_count / total

        def rebalance_func(y_series: pd.Series, seed: int):
            print(f"\n--- Data Rebalancing (seed={seed}) ---")

            if y_series.mean() >= 0.2 and y_series.mean() <= 0.8:
                df_rules_pd = df_rules_base.to_pandas().sample(n=sample_n, random_state=seed)
            elif y_series.mean() < 0.2:
                if y_series.sum() < 0.2 * sample_n:
                    pos_df = df_rules_base.filter(pl.col("Target") == 1).to_pandas()
                    neg_df = df_rules_base.filter(pl.col("Target") == 0).to_pandas().sample(
                        n=sample_n - len(pos_df), random_state=seed
                    )
                    df_rules_pd = pd.concat([pos_df, neg_df])
                else:
                    pos_df = df_rules_base.filter(pl.col("Target") == 1).to_pandas().sample(
                        n=min(sample_n // 2, y_series.sum()), random_state=seed
                    )
                    neg_df = df_rules_base.filter(pl.col("Target") == 0).to_pandas().sample(
                        n=sample_n - len(pos_df), random_state=seed
                    )
                    df_rules_pd = pd.concat([pos_df, neg_df])
            else:
                df_rules_pd = df_rules_base.to_pandas().sample(n=sample_n, random_state=seed)

            df_rules_pd = df_rules_pd.reset_index(drop=True)

            rebalanced_pos_count = int((df_rules_pd["Target"] == 1).sum())
            rebalanced_neg_count = int((df_rules_pd["Target"] == 0).sum())

            pos_weight = (
                _original_pos_rate / (rebalanced_pos_count / len(df_rules_pd))
                if rebalanced_pos_count > 0 else 1.0
            )
            neg_weight = (
                _original_neg_rate / (rebalanced_neg_count / len(df_rules_pd))
                if rebalanced_neg_count > 0 else 1.0
            )

            weight_info = {
                "rebalanced_pos_count": rebalanced_pos_count,
                "rebalanced_neg_count": rebalanced_neg_count,
                "original_pos_count": _original_pos_count,
                "original_neg_count": _original_neg_count,
                "pos_weight": pos_weight,
                "neg_weight": neg_weight,
                "pos_sampling_rate": (
                    rebalanced_pos_count / _original_pos_count if _original_pos_count > 0 else 1.0
                ),
                "neg_sampling_rate": (
                    rebalanced_neg_count / _original_neg_count if _original_neg_count > 0 else 1.0
                ),
                "sampling_rate": len(df_rules_pd) / (_original_pos_count + _original_neg_count),
            }

            return df_rules_pd, weight_info

        return rebalance_func

    def _run_rules_analysis(
        self,
        seed_numbers: list[int],
        min_positive_support_rate: float,
        min_lift: float,
        lift_multiplier_threshold: float,
    ) -> None:
        """Docker 経由で R arules を実行し、共通ルールを抽出する"""
        print("\n--- Association Rule Mining with R (arules via Docker) ---")

        target_set_py = frozenset({"Target_1"})
        target_rhs = "Target=1"

        y = self._df_base["Target"].to_pandas()

        all_rule_sets = []
        all_rules_list = []
        all_rules_unfiltered = []

        for seed in seed_numbers:
            print(f"\n{'='*50}")
            print(f"Running with seed={seed}")
            print(f"{'='*50}")

            df_rules_pd, weight_info = self._rebalance_for_rules(y, seed)
            df_r_input = _binning_for_rules(df_rules_pd)
            print(f"Data for R shape: {df_r_input.shape}")

            positive_count = df_r_input["Target"].value_counts().get("1", 0)
            positive_rate = df_r_input["Target"].value_counts(normalize=True).get("1", 0)

            adjusted_rate = min_positive_support_rate
            min_support_count = positive_count * adjusted_rate
            if min_support_count < 5 and positive_count > 0:
                adjusted_rate = 5 / positive_count
                print(
                    f"  正例サポート率を調整: {min_positive_support_rate:.4f} → {adjusted_rate:.4f} "
                    f"(正例件数: {positive_count}, 最小サポート件数: 5件以上を確保)"
                )

            supp = float(positive_rate * adjusted_rate)

            try:
                rules_df_py = run_apriori(
                    df=df_r_input,
                    target_rhs=target_rhs,
                    supp=supp,
                    conf=0.01,
                    maxlen=3,
                    minlen=2,
                    docker_image=self.docker_image,
                )
            except Exception as e:
                print(f"R execution failed: {e}")
                continue

            # min_lift フィルタ
            rules_df_py = rules_df_py[rules_df_py["lift"] >= min_lift].copy()

            if len(rules_df_py) == 0:
                print("No rules found.")
                all_rule_sets.append(set())
                continue

            rules_df_py["antecedents"] = rules_df_py["rules"].apply(_parse_r_rules)
            rules_df_py["consequents"] = [target_set_py] * len(rules_df_py)

            # フィルタリング前のルールを保持（重要度計算用）
            target_rules_unfiltered = rules_df_py[
                ["antecedents", "consequents", "support", "confidence", "lift"]
            ].copy()
            target_rules_unfiltered = target_rules_unfiltered.sort_values("lift", ascending=False)
            target_rules_unfiltered = _correct_metrics_for_original_distribution(
                target_rules_unfiltered, weight_info
            )

            # top_features フィルタ
            if self.top_features is not None:
                top_features = self.top_features
                print(f"\nFiltering rules to top features: {sorted(top_features)}")
                before_count = len(rules_df_py)
                rules_df_py = rules_df_py[
                    rules_df_py["antecedents"].apply(
                        lambda ant: any(feat in top_features for feat in ant)
                    )
                ].copy()
                after_count = len(rules_df_py)
                print(
                    f"Rules after feature filtering: {before_count} → {after_count} "
                    f"({100 * after_count / max(before_count, 1):.1f}%)"
                )

            target_rules = rules_df_py[
                ["antecedents", "consequents", "support", "confidence", "lift"]
            ].copy()
            target_rules = target_rules.sort_values("lift", ascending=False)
            target_rules = _correct_metrics_for_original_distribution(target_rules, weight_info)

            # lift multiplier threshold フィルタ
            if lift_multiplier_threshold is not None and lift_multiplier_threshold > 1.0:
                rules_dict_before_filter = {
                    row["antecedents"]: row["lift_corrected"]
                    for _, row in target_rules.iterrows()
                }

                def check_lift_increase(row):
                    antecedents = row["antecedents"]
                    lift = row["lift_corrected"]
                    if len(antecedents) == 1:
                        return True
                    for item in antecedents:
                        subset = antecedents - {item}
                        if subset in rules_dict_before_filter:
                            subset_lift = rules_dict_before_filter[subset]
                            if lift >= subset_lift * lift_multiplier_threshold:
                                return True
                    return False

                before_count = len(target_rules)
                target_rules = target_rules[
                    target_rules.apply(check_lift_increase, axis=1)
                ].copy()
                after_count = len(target_rules)
                print(
                    f"Rules after lift multiplier threshold ({lift_multiplier_threshold}x): "
                    f"{before_count} → {after_count} "
                    f"({100 * after_count / max(before_count, 1):.1f}%)"
                )

            print(f"Found {len(target_rules)} rules")
            all_rules_list.append(target_rules)
            all_rules_unfiltered.append(target_rules_unfiltered)

            rule_antecedents = set(str(ant) for ant in target_rules["antecedents"].values)
            all_rule_sets.append(rule_antecedents)

        # 共通ルールの抽出（全 seed で一致するもの）
        if all_rule_sets:
            common_antecedents = all_rule_sets[0]
            for rule_set in all_rule_sets[1:]:
                common_antecedents = common_antecedents.intersection(rule_set)

            if all_rules_list:
                final_rules = all_rules_list[-1]
                self.common_rules = final_rules[
                    final_rules["antecedents"].astype(str).isin(common_antecedents)
                ].copy()
                self.common_rules = self.common_rules.sort_values("lift_corrected", ascending=False)
                print(f"\nCommon antecedents: {len(common_antecedents)}")

        # フィルタリング前の共通ルール（重要度計算用）
        if all_rules_unfiltered:
            common_antecedents_unfiltered = set(
                str(ant) for ant in all_rules_unfiltered[-1]["antecedents"].values
            )
            for rules_df in all_rules_unfiltered[:-1]:
                antecedents_set = set(str(ant) for ant in rules_df["antecedents"].values)
                common_antecedents_unfiltered = common_antecedents_unfiltered.intersection(
                    antecedents_set
                )

            final_rules_unfiltered = all_rules_unfiltered[-1]
            self.common_rules_unfiltered = final_rules_unfiltered[
                final_rules_unfiltered["antecedents"].astype(str).isin(common_antecedents_unfiltered)
            ].copy()
            self.common_rules_unfiltered = self.common_rules_unfiltered.sort_values(
                "lift_corrected", ascending=False
            )

    def _compute_rules_importance(self) -> None:
        """関連ルール特徴量重要度を計算する（フィルタ前のルールを使用）"""
        rules_to_use = (
            self.common_rules_unfiltered
            if self.common_rules_unfiltered is not None
            else self.common_rules
        )

        if rules_to_use is None or len(rules_to_use) == 0:
            print("No common rules found")
            return

        print("\n--- Feature Importance from Association Rules ---")

        rules_dict = {row["antecedents"]: row["lift_corrected"] for _, row in rules_to_use.iterrows()}
        item_importance: dict[str, float] = {}

        for _, row in rules_to_use.iterrows():
            antecedents = row["antecedents"]
            support = row["support_corrected"]
            lift = row["lift_corrected"]

            if len(antecedents) == 1:
                score = support * max(lift - 1, 0)
                for item in antecedents:
                    item_importance[item] = item_importance.get(item, 0) + score
            else:
                for item in antecedents:
                    subset = antecedents - {item}
                    if subset in rules_dict:
                        score = support * max(lift - rules_dict[subset], 0)
                    else:
                        score = support * max(lift - 1, 0)
                    item_importance[item] = item_importance.get(item, 0) + score

        self.rules_importance = pd.DataFrame(
            list(item_importance.items()), columns=["Item", "Importance"]
        ).sort_values("Importance", ascending=True)

    # ------------------------------------------------------------------
    # 公開メソッド
    # ------------------------------------------------------------------

    def explain(
        self,
        seed_numbers: list[int],
        variance_threshold: float = 0.95,
        sample_n: int = 10000,
        min_positive_support_rate: float = 0.005,
        min_lift: float = 1.2,
        lift_multiplier_threshold: float = 1.2,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """
        R arules による関連ルール分析を実行し、重要ルールと特徴量重要度を返す。

        Parameters
        ----------
        seed_numbers : list[int]
            乱数シードのリスト。複数 seed で安定したルールのみを採用する。
        variance_threshold : float
            この割合を超える最頻値を持つ低分散カラムを除外する閾値。
        sample_n : int
            各 seed での分析用サンプルサイズ。
        min_positive_support_rate : float
            正例のうち最低何割に該当するルールを採用するか。
        min_lift : float
            最小 lift 閾値。
        lift_multiplier_threshold : float
            複合ルールで要素追加によりliftがこの倍率以上増加していることを求める閾値。

        Returns
        -------
        common_rules : pd.DataFrame
            全 seed で共通して現れたルール（補正済みメトリクス付き）。
        rules_importance : pd.DataFrame
            ルールから算出した特徴量重要度スコア。
        """
        print("=" * 60)
        print("Starting ArulesExplainer.explain()")
        print("=" * 60)

        self._prepare_data()
        self._prepare_rules_data(variance_threshold=variance_threshold, sample_n=sample_n)

        if seed_numbers:
            self._run_rules_analysis(
                seed_numbers=seed_numbers,
                min_positive_support_rate=min_positive_support_rate,
                min_lift=min_lift,
                lift_multiplier_threshold=lift_multiplier_threshold,
            )
            self._compute_rules_importance()

        print("\n" + "=" * 60)
        print("Explain Complete")
        print("=" * 60)

        return self.common_rules, self.rules_importance

    def get_common_rules(self) -> pd.DataFrame | None:
        """共通ルールを返す"""
        return self.common_rules

    def get_rules_importance(self) -> pd.DataFrame | None:
        """関連ルール特徴量重要度を返す"""
        return self.rules_importance
