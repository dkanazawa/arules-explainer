# arules-explainer

機械学習モデルの重要特徴量を **R arules**（アソシエーション分析）で解釈するツール。
Docker 経由で R 実行環境を提供するため、**Python 側に rpy2 は不要**。

---

## セットアップ（初回のみ）

### 1. リポジトリをクローン

```bash
git clone https://github.com/your-org/arules-explainer.git
cd arules-explainer
```

### 2. Docker イメージをビルド

```bash
docker build -t arules-explainer .
```

R と arules パッケージのインストールが行われます（初回のみ、数分かかります）。

### 3. Python パッケージをインストール

```bash
pip install git+https://github.com/your-org/arules-explainer.git
```

---

## 使い方

```python
from arules_explainer import ArulesExplainer

# LightGBM などのモデルから重要特徴量リストを取得
# （例: lgbm_importance は Feature/Importance 列を持つ DataFrame）
top_features = lgbm_importance.tail(20)["Feature"].tolist()

explainer = ArulesExplainer(
    df=df,                          # 分析対象 DataFrame（Polars / Pandas）
    target_col="disease_flag",      # 目的変数の列名
    target_value=1,                 # 陽性クラスの値
    top_features=top_features,      # 重要特徴量リスト（None なら全特徴量を使用）
)

common_rules, rules_importance = explainer.explain(
    seed_numbers=[42, 43, 44, 45, 46],  # 複数 seed で安定ルールを抽出
    min_positive_support_rate=0.005,
    min_lift=1.2,
)

print(common_rules)
print(rules_importance)
```

### 引数一覧

#### `ArulesExplainer.__init__`

| 引数 | 型 | デフォルト | 説明 |
|---|---|---|---|
| `df` | `pl.DataFrame` \| `pd.DataFrame` | 必須 | 分析対象データ |
| `target_col` | `str` | 必須 | 目的変数の列名 |
| `target_value` | scalar | 必須 | 陽性クラスの値 |
| `top_features` | `list[str]` \| `None` | `None` | 重要特徴量リスト（`None` で全特徴量） |
| `drop_cols` | `list[str]` \| `None` | `None` | 除外するカラム（IDなど） |
| `docker_image` | `str` | `"arules-explainer:latest"` | Docker イメージ名 |

#### `ArulesExplainer.explain`

| 引数 | 型 | デフォルト | 説明 |
|---|---|---|---|
| `seed_numbers` | `list[int]` | 必須 | 乱数シードのリスト |
| `variance_threshold` | `float` | `0.95` | 低分散カラム除外の閾値 |
| `sample_n` | `int` | `10000` | 各 seed のサンプルサイズ |
| `min_positive_support_rate` | `float` | `0.005` | 正例サポート率の最小値 |
| `min_lift` | `float` | `1.2` | 最小 lift |
| `lift_multiplier_threshold` | `float` | `1.2` | 複合ルールの lift 増加倍率閾値 |

### 戻り値

| 値 | 型 | 説明 |
|---|---|---|
| `common_rules` | `pd.DataFrame` | 全 seed 共通ルール（補正済みメトリクス付き） |
| `rules_importance` | `pd.DataFrame` | ルールから算出した特徴量重要度スコア |

---

## アーキテクチャ

```
[Python]
  ┌──────────────────────────────────────┐
  │ ArulesExplainer.explain()            │
  │  1. Target バイナリ化                │
  │  2. 低分散カラム除去                 │
  │  3. seed 毎にリバランス              │
  │  4. 数値列をビニング（分位数）       │
  │  5. CSV を tempdir に書き出し        │
  └──────────────┬───────────────────────┘
                 │ docker run --rm -v /tmp/...:/data
  ┌──────────────▼───────────────────────┐
  │ Docker: run_arules.R                 │
  │  - CSV → transactions 変換           │
  │  - arules::apriori() 実行            │
  │  - rules CSV を書き出し              │
  └──────────────┬───────────────────────┘
                 │ rules CSV を読み込み
  ┌──────────────▼───────────────────────┐
  │ [Python]                             │
  │  6. ルールパース・フィルタ           │
  │  7. オリジナル分布へのメトリクス補正 │
  │  8. 共通ルール抽出（全 seed 交差）  │
  │  9. 特徴量重要度スコア算出          │
  └──────────────────────────────────────┘
```

---

## 動作要件

- Python 3.9+
- Docker（Docker Desktop または Docker Engine）
- Docker イメージ `arules-explainer:latest`（`docker build` で作成）
