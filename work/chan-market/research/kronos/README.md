# Kronos Research（独立预测/信号质量评估）

Kronos（shiyu-coder/Kronos，MIT）是 K 线基础模型。本目录把它作为**独立
研究模块**接入：只产出离线特征文件，不替换规则策略、不进交易执行链路、
不接实盘、不读密钥。TypeScript 主系统通过 JSONL 特征文件桥接，无需重构。

## 数据污染警告

Kronos 在 45+ 全球交易所历史上预训练，BTC/ETH/SOL 历史 K 线很可能在其
训练集内。历史滚动样本外结果**只能作参考**，不能当作真样本外证据。
干净证据只能来自前向日志：用 `--latest` 在每根 K 线收盘后记录一次特征
（只记录、不决策），积累训练截止之后的真前向样本，再与规则信号对照。

## 环境

```bash
git clone https://github.com/shiyu-coder/Kronos
export KRONOS_HOME=/path/to/Kronos
python3 -m venv ~/.cache/kronos-venv
~/.cache/kronos-venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu
~/.cache/kronos-venv/bin/pip install pandas einops huggingface_hub safetensors
```

权重从 Hugging Face 下载（NeoQuasar/Kronos-mini + Kronos-Tokenizer-2k，
或 Kronos-small + Kronos-Tokenizer-base）。

## 特征提取

输入为 OKX K 线 JSON 数组（`{time, open, high, low, close, volume}`，
time 为秒）。上游 predictor 内部对 `sample_count` 条路径取均值，本脚本
把每条 Monte Carlo 路径作为重复序列一次 `predict_batch` 请求，
保留路径分布，提取每 horizon（3/6/12 根）：预测收益率中位数/均值、
方向一致性、预测波动率、路径最大有利/不利波动中位数、收益分位数。

```bash
python research/kronos/kronos_features.py \
  --input candles-BTCUSDT-4H.json --output kronos-BTCUSDT-4H.jsonl \
  --symbol BTCUSDT --timeframe 4H --origins 60 --stride 18 \
  --paths 10 --context 128
```

CPU 推理约数秒/origin（mini、context 128、10 路径）；small 更慢。

## 前向日志（只记录不决策）

```bash
python research/kronos/kronos_features.py \
  --input latest-candles.json --output kronos-forward-log.jsonl \
  --symbol BTCUSDT --timeframe 4H --latest
```

建议与模拟盘同节奏（每 4 小时）运行，特征只落盘，不参与模拟盘决策；
积累数周后用评估脚本对照规则信号质量。不要把前向日志接到下单链路。

## 评估

```bash
node --experimental-strip-types scripts/kronos-eval.ts /tmp/kronos-BTCUSDT-4H.jsonl ...
```

四组对比：Kronos 单独、规则单独、规则+Kronos 共振过滤、
规则+Kronos 仓位调整；含随机游走/历史均值/ATR 波动基线。
结果与局限见 `docs/STRATEGY.md` Kronos 章节。
