#!/usr/bin/env python3
"""Kronos zero-shot feature extraction (research only).

Reads OKX candles as JSON (array of {time, open, high, low, close, volume}),
runs Kronos-mini/small Monte Carlo sampling and writes one JSONL record per
forecast origin with per-horizon distributional features. Individual sample
paths are preserved through feature extraction: the upstream predictor
averages `sample_count` paths internally, so each path is requested as a
duplicated series in one predict_batch call with sample_count=1.

This module is deliberately outside the TypeScript trading system: it only
produces an offline feature file. Nothing here places orders, reads
credentials, or feeds the paper-trading decision path. With --latest it
appends a single forward-log record (record-only) so genuinely
post-training-cutoff samples can accumulate.

Contamination warning: Kronos was pre-trained on history from 45+ global
exchanges. Historical rolling-origin results on BTC/ETH/SOL may overlap its
training data and are reference-only; only forward-log records created
after the fact are clean evidence.

Setup:
  git clone https://github.com/shiyu-coder/Kronos (MIT)
  export KRONOS_HOME=/path/to/Kronos
  pip install torch --index-url https://download.pytorch.org/whl/cpu
  pip install pandas einops huggingface_hub safetensors
Weights download from Hugging Face (NeoQuasar/Kronos-mini etc.).
"""

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone

MODELS = {
    "mini": ("NeoQuasar/Kronos-mini", "NeoQuasar/Kronos-Tokenizer-2k", 2048),
    "small": ("NeoQuasar/Kronos-small", "NeoQuasar/Kronos-Tokenizer-base", 512),
}
HORIZONS = (3, 6, 12)


def load_predictor(model_name: str, context: int):
    kronos_home = os.environ.get("KRONOS_HOME", "/tmp/Kronos")
    if not os.path.isdir(os.path.join(kronos_home, "model")):
        raise SystemExit(
            f"Kronos checkout not found at {kronos_home}; "
            "clone https://github.com/shiyu-coder/Kronos and set KRONOS_HOME")
    sys.path.insert(0, kronos_home)
    import torch
    from model import Kronos, KronosPredictor, KronosTokenizer

    model_id, tokenizer_id, max_context = MODELS[model_name]
    tokenizer = KronosTokenizer.from_pretrained(tokenizer_id)
    model = Kronos.from_pretrained(model_id)
    predictor = KronosPredictor(
        model, tokenizer, device="cpu", max_context=min(context, max_context))
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    return predictor


def path_features(paths, last_close: float) -> dict:
    """paths: list of DataFrames with open/high/low/close, pred_len rows."""
    features = {}
    for horizon in HORIZONS:
        if horizon > len(paths[0]):
            continue
        returns = [float(p["close"].iloc[horizon - 1]) / last_close - 1 for p in paths]
        mfe = [float(p["high"].iloc[:horizon].max()) / last_close - 1 for p in paths]
        mae = [float(p["low"].iloc[:horizon].min()) / last_close - 1 for p in paths]
        # Predicted volatility: dispersion of cumulative path returns,
        # scaled to a per-bar figure for comparability with ATR.
        vol = statistics.pstdev(returns) / (horizon ** 0.5) if len(returns) > 1 else 0.0
        ordered = sorted(returns)
        features[str(horizon)] = {
            "median_return": statistics.median(returns),
            "mean_return": statistics.fmean(returns),
            "direction_consistency": sum(1 for r in returns if r > 0) / len(returns),
            "predicted_vol_per_bar": vol,
            "median_mfe": statistics.median(mfe),
            "median_mae": statistics.median(mae),
            "return_q10": ordered[max(0, int(0.1 * len(ordered)) - 1)],
            "return_q90": ordered[min(len(ordered) - 1, int(0.9 * len(ordered)))],
        }
    return features


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="candles JSON file")
    parser.add_argument("--output", required=True, help="features JSONL file")
    parser.add_argument("--symbol", required=True)
    parser.add_argument("--timeframe", required=True, help="e.g. 4H or 5m")
    parser.add_argument("--model", choices=MODELS, default="mini")
    parser.add_argument("--context", type=int, default=256)
    parser.add_argument("--pred-len", type=int, default=12)
    parser.add_argument("--paths", type=int, default=20)
    parser.add_argument("--stride", type=int, default=12,
                        help="bars between forecast origins")
    parser.add_argument("--origins", type=int, default=100,
                        help="number of most-recent origins")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--latest", action="store_true",
                        help="single origin at the last closed bar, append mode")
    parser.add_argument("--batch-origins", type=int, default=5)
    args = parser.parse_args()

    import pandas as pd
    import torch

    torch.manual_seed(args.seed)
    with open(args.input) as handle:
        candles = json.load(handle)
    step = candles[1]["time"] - candles[0]["time"]
    last_origin = len(candles) - 1 - (0 if args.latest else args.pred_len)
    if args.latest:
        origins = [last_origin]
    else:
        origins = [last_origin - i * args.stride for i in range(args.origins)]
        origins = sorted(o for o in origins if o >= args.context)
    if not origins:
        raise SystemExit("no origins: not enough candles for context/pred_len")

    predictor = load_predictor(args.model, args.context)
    mode = "a" if args.latest else "w"
    written = 0
    with open(args.output, mode) as out:
        for start in range(0, len(origins), args.batch_origins):
            batch = origins[start:start + args.batch_origins]
            frames, x_stamps, y_stamps = [], [], []
            for origin in batch:
                window = candles[origin - args.context + 1:origin + 1]
                frame = pd.DataFrame([{
                    "open": c["open"], "high": c["high"], "low": c["low"],
                    "close": c["close"], "volume": c["volume"],
                } for c in window])
                x_stamp = pd.Series(pd.to_datetime(
                    [c["time"] for c in window], unit="s", utc=True).tz_localize(None))
                y_stamp = pd.Series(pd.to_datetime(
                    [candles[origin]["time"] + step * (i + 1)
                     for i in range(args.pred_len)],
                    unit="s", utc=True).tz_localize(None))
                # One duplicated series per Monte Carlo path.
                for _ in range(args.paths):
                    frames.append(frame)
                    x_stamps.append(x_stamp)
                    y_stamps.append(y_stamp)
            predictions = predictor.predict_batch(
                frames, x_stamps, y_stamps, pred_len=args.pred_len,
                T=args.temperature, top_p=args.top_p, sample_count=1,
                verbose=False)
            for index, origin in enumerate(batch):
                paths = predictions[index * args.paths:(index + 1) * args.paths]
                record = {
                    "symbol": args.symbol,
                    "timeframe": args.timeframe,
                    "model": f"Kronos-{args.model}",
                    "origin_index": origin,
                    "origin_time": candles[origin]["time"],
                    "last_close": candles[origin]["close"],
                    "context": args.context,
                    "paths": args.paths,
                    "recorded_at": datetime.now(timezone.utc).isoformat(),
                    "forward_log": bool(args.latest),
                    "horizons": path_features(paths, candles[origin]["close"]),
                }
                out.write(json.dumps(record) + "\n")
                written += 1
            print(f"{args.symbol} {args.timeframe}: {written}/{len(origins)} origins",
                  file=sys.stderr)
    print(f"wrote {written} records to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
