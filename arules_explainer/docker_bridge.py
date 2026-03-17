"""
docker_bridge.py

Docker コンテナ経由で R arules を実行するブリッジモジュール。
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Generator

import pandas as pd


# デフォルトの Docker イメージ名
DEFAULT_IMAGE = "arules-explainer:latest"

# run_arules.R のパス（パッケージ内）
_R_SCRIPT = Path(__file__).parent / "r_scripts" / "run_arules.R"


class DockerNotAvailableError(RuntimeError):
    """Docker が利用できない場合の例外"""
    pass


class DockerImageNotFoundError(RuntimeError):
    """Docker イメージが見つからない場合の例外"""
    pass


@contextmanager
def _tmpdir() -> Generator[Path, None, None]:
    """一時ディレクトリを作成し、終了後に削除するコンテキストマネージャ"""
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


def _check_docker(image: str) -> None:
    """Docker の起動状態とイメージの存在を確認する"""
    # Docker デーモンの起動確認
    try:
        result = subprocess.run(
            ["docker", "info"],
            capture_output=True, timeout=10
        )
        if result.returncode != 0:
            raise DockerNotAvailableError(
                "Docker デーモンが起動していません。\n"
                "Docker Desktop (Windows/Mac) または Docker Engine (Linux) を起動してください。"
            )
    except FileNotFoundError:
        raise DockerNotAvailableError(
            "docker コマンドが見つかりません。\n"
            "Docker をインストールしてください: https://docs.docker.com/get-docker/"
        )

    # イメージの存在確認
    result = subprocess.run(
        ["docker", "image", "inspect", image],
        capture_output=True, timeout=10
    )
    if result.returncode != 0:
        repo_root = Path(__file__).parent.parent
        raise DockerImageNotFoundError(
            f"Docker イメージ '{image}' が見つかりません。\n"
            f"以下のコマンドでビルドしてください:\n"
            f"  cd {repo_root}\n"
            f"  docker build -t {image} ."
        )


def run_apriori(
    df: pd.DataFrame,
    target_rhs: str,
    supp: float,
    conf: float = 0.01,
    maxlen: int = 3,
    minlen: int = 2,
    docker_image: str = DEFAULT_IMAGE,
) -> pd.DataFrame:
    """
    Docker コンテナ内で R arules::apriori を実行し、ルールを返す。

    Parameters
    ----------
    df : pd.DataFrame
        ビニング済み・型変換済みの DataFrame（`_binning_for_rules` 出力を想定）
    target_rhs : str
        RHS（結論部）のラベル。例: "Target=1"
    supp : float
        最小サポート
    conf : float
        最小信頼度
    maxlen : int
        ルールの最大アイテム数
    minlen : int
        ルールの最小アイテム数
    docker_image : str
        使用する Docker イメージ名

    Returns
    -------
    pd.DataFrame
        arules が出力したルール DataFrame（rules, support, confidence, coverage, lift, count）
    """
    _check_docker(docker_image)

    with _tmpdir() as tmpdir:
        input_csv = tmpdir / "input.csv"
        output_csv = tmpdir / "output.csv"

        # --- Python → CSV ---
        # bool 列は "True"/"False" 文字列として書き出す（R 側で logical に変換）
        df_out = df.copy()
        for col in df_out.columns:
            if df_out[col].dtype == object or str(df_out[col].dtype) == "category":
                pass
            elif df_out[col].dtype == bool:
                df_out[col] = df_out[col].map({True: "True", False: "False"})
        df_out.to_csv(input_csv, index=False)

        # --- Windows パスをコンテナ向けに変換（/host_mnt/c/... 形式）---
        host_dir = str(tmpdir).replace("\\", "/")
        # Docker Desktop on Windows では //c/... または /c/... が必要
        # subprocess で docker run に -v を渡す際の処理
        if os.name == "nt":
            # C:\Users\... → /c/Users/...
            drive = host_dir[0].lower()
            host_dir = "/" + drive + host_dir[2:]

        cmd = [
            "docker", "run", "--rm",
            "-v", f"{host_dir}:/data",
            docker_image,
            "--input",  "/data/input.csv",
            "--output", "/data/output.csv",
            "--target", target_rhs,
            "--supp",   str(supp),
            "--conf",   str(conf),
            "--maxlen", str(maxlen),
            "--minlen", str(minlen),
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)

        if result.returncode != 0:
            raise RuntimeError(
                f"R arules の実行に失敗しました (exit={result.returncode}):\n"
                f"STDOUT: {result.stdout}\n"
                f"STDERR: {result.stderr}"
            )

        if not output_csv.exists():
            raise RuntimeError("R スクリプトが出力ファイルを生成しませんでした。")

        rules_df = pd.read_csv(output_csv)
        return rules_df
