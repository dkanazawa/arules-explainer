#!/usr/bin/env Rscript
# run_arules.R
# R arules による apriori アルゴリズム実行スクリプト
# Docker コンテナ内で実行される

suppressPackageStartupMessages({
  library(arules)
  library(optparse)
})

option_list <- list(
  make_option("--input",   type = "character", help = "入力CSVファイルパス"),
  make_option("--output",  type = "character", help = "出力CSVファイルパス"),
  make_option("--target",  type = "character", default = "Target=1",
              help = "RHS（結論部）のラベル [default: Target=1]"),
  make_option("--supp",    type = "double",    default = 0.01,
              help = "最小サポート [default: 0.01]"),
  make_option("--conf",    type = "double",    default = 0.01,
              help = "最小信頼度 [default: 0.01]"),
  make_option("--maxlen",  type = "integer",   default = 3L,
              help = "ルールの最大アイテム数 [default: 3]"),
  make_option("--minlen",  type = "integer",   default = 2L,
              help = "ルールの最小アイテム数 [default: 2]")
)

opt <- parse_args(OptionParser(option_list = option_list))

if (is.null(opt$input) || is.null(opt$output)) {
  stop("--input と --output は必須です")
}

Sys.setenv(LANG = "en")
Sys.setlocale("LC_ALL", "C")

# --- データ読み込み ---
df <- read.csv(opt$input, stringsAsFactors = FALSE, na.strings = c("", "NA", "None", "nan"))

# --- 型変換: R の transactions 形式に合わせる ---
for (col in colnames(df)) {
  vals <- unique(na.omit(df[[col]]))
  # TRUE/FALSE のみからなる列 → logical
  if (all(vals %in% c("True", "False", "TRUE", "FALSE"))) {
    df[[col]] <- as.logical(df[[col]])
  } else {
    df[[col]] <- as.factor(df[[col]])
  }
}

# --- transactions 変換 ---
trans <- as(df, "transactions")

# --- apriori 実行 ---
params <- list(
  supp   = opt$supp,
  conf   = opt$conf,
  maxlen = opt$maxlen,
  minlen = opt$minlen
)
appear <- list(rhs = opt$target, default = "lhs")

rules <- apriori(
  trans,
  parameter  = params,
  appearance = appear,
  control    = list(verbose = FALSE)
)

if (length(rules) == 0) {
  # ルールなしの場合は空CSVを出力
  write.csv(
    data.frame(rules = character(0), support = numeric(0),
               confidence = numeric(0), coverage = numeric(0),
               lift = numeric(0), count = integer(0)),
    opt$output, row.names = FALSE
  )
  message("No rules found.")
  quit(status = 0)
}

# --- DataFrame に変換して出力 ---
rules_df <- as(rules, "data.frame")
write.csv(rules_df, opt$output, row.names = FALSE)
message(sprintf("Wrote %d rules to %s", nrow(rules_df), opt$output))
