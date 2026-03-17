"""
arules_explainer

機械学習モデルの重要特徴量を R arules で解釈するツール。
Docker 経由で R 環境に依存しない実行を実現する。
"""

from .explainer import ArulesExplainer

__all__ = ["ArulesExplainer"]
__version__ = "0.1.0"
