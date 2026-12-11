import type { Candle } from '../market-types.ts';
import type { BacktestTrade } from './backtest.ts';
import type { StrategySignal } from './types.ts';

/** Pure attribution helpers for failure analysis. Nothing here selects
 * parameters or changes strategy rules: it only decomposes trades and
 * signals that an existing configuration already produced.
 *
 * R convention: 1R is the initial risk distance |entry - signal stop|
 * (for the trend ensemble this averages to roughly 2 ATR). Excursions and
 * final PnL are expressed in R so symbols with different ATR% are
 * comparable, unlike raw percentage MFE. */

export interface DistributionSummary {
  count: number;
  mean: number;
  median: number;
  p10: number;
  p25: number;
  p75: number;
  p90: number;
}

export function quantile(sorted: readonly number[], q: number): number {
  if (sorted.length === 0) return Number.NaN;
  if (sorted.length === 1) return sorted[0];
  const pos = q * (sorted.length - 1);
  const lo = Math.floor(pos);
  const hi = Math.ceil(pos);
  if (lo === hi) return sorted[lo];
  return sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

export function summariseDistribution(values: readonly number[]): DistributionSummary {
  const sorted = [...values].filter(Number.isFinite).sort((a, b) => a - b);
  if (sorted.length === 0) {
    return { count: 0, mean: Number.NaN, median: Number.NaN, p10: Number.NaN, p25: Number.NaN, p75: Number.NaN, p90: Number.NaN };
  }
  return {
    count: sorted.length,
    mean: sorted.reduce((s, v) => s + v, 0) / sorted.length,
    median: quantile(sorted, 0.5),
    p10: quantile(sorted, 0.1),
    p25: quantile(sorted, 0.25),
    p75: quantile(sorted, 0.75),
    p90: quantile(sorted, 0.9),
  };
}

export interface TradeExcursion {
  symbol: string;
  direction: 'long' | 'short';
  signalIndex: number;
  entryTime: number;
  exitReason: string;
  /** Maximum favourable excursion during the holding period, in R (>= 0). */
  mfeR: number;
  /** Maximum adverse excursion during the holding period, in R (<= 0). */
  maeR: number;
  /** Net PnL (after fees/funding) divided by initial risk amount, in R. */
  finalR: number;
  /** MFE as a price percentage, kept only to show the old incomparable unit. */
  mfePct: number;
}

/** Excursions for closed trades. `indexOffset` maps trade indexes (which
 * may be window-relative) back into the full candle series, and
 * `signalByIndex` supplies the originating signal (full-series index) for
 * the stop distance. Trades whose signal or risk distance is missing are
 * skipped rather than silently approximated. */
export function tradeExcursions(
  symbol: string,
  candles: readonly Candle[],
  trades: readonly BacktestTrade[],
  signalByIndex: ReadonlyMap<number, StrategySignal>,
  indexOffset = 0,
): TradeExcursion[] {
  const out: TradeExcursion[] = [];
  for (const trade of trades) {
    const signal = signalByIndex.get(trade.signalIndex + indexOffset);
    if (!signal) continue;
    const riskDistance = Math.abs(trade.entryPrice - signal.stopLoss);
    if (!(riskDistance > 0) || !(trade.quantity > 0)) continue;
    const sign = trade.direction === 'long' ? 1 : -1;
    let best = 0;
    let worst = 0;
    const from = trade.entryIndex + indexOffset;
    const to = Math.min(trade.exitIndex + indexOffset, candles.length - 1);
    for (let i = from; i <= to; i++) {
      const favourable = sign * ((sign === 1 ? candles[i].high : candles[i].low) - trade.entryPrice);
      const adverse = sign * ((sign === 1 ? candles[i].low : candles[i].high) - trade.entryPrice);
      best = Math.max(best, favourable);
      worst = Math.min(worst, adverse);
    }
    out.push({
      symbol,
      direction: trade.direction,
      signalIndex: trade.signalIndex + indexOffset,
      entryTime: trade.entryTime,
      exitReason: trade.exitReason,
      mfeR: best / riskDistance,
      maeR: worst / riskDistance,
      finalR: trade.pnl / (trade.quantity * riskDistance),
      mfePct: (best / trade.entryPrice) * 100,
    });
  }
  return out;
}

export interface HorizonStat {
  horizon: number;
  count: number;
  meanPct: number;
  medianPct: number;
  meanR: number;
  medianR: number;
  hitRate: number;
  /** Unconditional baseline over the same segment: every eligible bar,
   * weighted to the signal direction mix. */
  baselineMeanPct: number;
  baselineHitRate: number;
  baselineCount: number;
}

interface ForwardSample { pct: number; r: number }

/** Directional forward returns after signals. Entry is the next bar's open
 * (the same fill convention as the backtest); horizon h reads the close of
 * bar signalIndex + h. Signals whose horizon crosses `segmentEnd` are
 * excluded so development and holdout never bleed into each other.
 * `riskDistanceOf` supplies the per-signal 1R distance in price units. */
export function horizonReturns(
  candles: readonly Candle[],
  signals: readonly StrategySignal[],
  horizons: readonly number[],
  segmentStart: number,
  segmentEnd: number,
  riskDistanceOf: (signal: StrategySignal, entryPrice: number) => number,
): HorizonStat[] {
  const inSegment = signals.filter(s => s.index >= segmentStart && s.index < segmentEnd);
  return horizons.map(horizon => {
    const samples: ForwardSample[] = [];
    let longSignals = 0;
    for (const signal of inSegment) {
      const entryIndex = signal.index + 1;
      const exitIndex = signal.index + horizon;
      if (exitIndex >= segmentEnd || exitIndex >= candles.length) continue;
      const entry = candles[entryIndex].open;
      const sign = signal.direction === 'long' ? 1 : -1;
      const move = sign * (candles[exitIndex].close - entry);
      const risk = riskDistanceOf(signal, entry);
      if (!(risk > 0)) continue;
      samples.push({ pct: (move / entry) * 100, r: move / risk });
      if (sign === 1) longSignals++;
    }
    // Unconditional baseline: forward return from every bar in the segment
    // (entry at next open), direction-weighted to match the signal mix.
    const longShare = samples.length ? longSignals / samples.length : 0.5;
    let baseSum = 0;
    let baseHits = 0;
    let baseCount = 0;
    for (let i = segmentStart; i + horizon < segmentEnd && i + horizon < candles.length; i++) {
      const entry = candles[i + 1].open;
      const raw = ((candles[i + horizon].close - entry) / entry) * 100;
      baseSum += longShare * raw + (1 - longShare) * -raw;
      baseHits += longShare * (raw > 0 ? 1 : 0) + (1 - longShare) * (raw < 0 ? 1 : 0);
      baseCount++;
    }
    const pctDist = summariseDistribution(samples.map(s => s.pct));
    const rDist = summariseDistribution(samples.map(s => s.r));
    return {
      horizon,
      count: samples.length,
      meanPct: pctDist.mean,
      medianPct: pctDist.median,
      meanR: rDist.mean,
      medianR: rDist.median,
      hitRate: samples.length ? samples.filter(s => s.pct > 0).length / samples.length : Number.NaN,
      baselineMeanPct: baseCount ? baseSum / baseCount : Number.NaN,
      baselineHitRate: baseCount ? baseHits / baseCount : Number.NaN,
      baselineCount: baseCount,
    };
  });
}

export interface MfeBucket {
  label: string;
  trades: number;
  winRate: number;
  meanFinalR: number;
  medianFinalR: number;
  meanMfeR: number;
}

const MFE_BUCKETS: { label: string; lo: number; hi: number }[] = [
  { label: 'MFE<0.5R', lo: 0, hi: 0.5 },
  { label: '0.5~1R', lo: 0.5, hi: 1 },
  { label: '1~2R', lo: 1, hi: 2 },
  { label: '2~4R', lo: 2, hi: 4 },
  { label: '>4R', lo: 4, hi: Infinity },
];

/** Joint distribution of MFE bucket vs final outcome. This is the table
 * that separates "no follow-through" (mass in the first bucket) from
 * "gave back open profit" (mass in 1~2R with negative final R). */
export function mfeJointDistribution(rows: readonly TradeExcursion[]): MfeBucket[] {
  return MFE_BUCKETS.map(bucket => {
    const inBucket = rows.filter(r => r.mfeR >= bucket.lo && r.mfeR < bucket.hi);
    const finals = summariseDistribution(inBucket.map(r => r.finalR));
    return {
      label: bucket.label,
      trades: inBucket.length,
      winRate: inBucket.length ? inBucket.filter(r => r.finalR > 0).length / inBucket.length : Number.NaN,
      meanFinalR: finals.mean,
      medianFinalR: finals.median,
      meanMfeR: inBucket.length
        ? inBucket.reduce((s, r) => s + r.mfeR, 0) / inBucket.length : Number.NaN,
    };
  });
}

/** Deterministic RNG so bootstrap intervals are reproducible. */
export function mulberry32(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface BootstrapResult {
  mean: number;
  standardError: number;
  ciLow: number;
  ciHigh: number;
  iterations: number;
}

/** Cluster (block) bootstrap of the mean: resample whole clusters with
 * replacement. Clustering trades by entry week keeps cross-symbol
 * co-movement and short-run autocorrelation inside the resampled units,
 * unlike an iid bootstrap over trades. */
export function clusterBootstrapMean(
  clusters: readonly (readonly number[])[],
  iterations = 4000,
  seed = 42,
): BootstrapResult {
  const usable = clusters.filter(c => c.length > 0);
  const flat = usable.flat();
  const mean = flat.length ? flat.reduce((s, v) => s + v, 0) / flat.length : Number.NaN;
  if (usable.length < 2) {
    return { mean, standardError: Number.NaN, ciLow: Number.NaN, ciHigh: Number.NaN, iterations };
  }
  const random = mulberry32(seed);
  const means: number[] = [];
  for (let iter = 0; iter < iterations; iter++) {
    let sum = 0;
    let count = 0;
    for (let k = 0; k < usable.length; k++) {
      const cluster = usable[Math.floor(random() * usable.length)];
      for (const value of cluster) { sum += value; count++; }
    }
    means.push(sum / count);
  }
  const sorted = [...means].sort((a, b) => a - b);
  const bootMean = means.reduce((s, v) => s + v, 0) / means.length;
  const variance = means.reduce((s, v) => s + (v - bootMean) ** 2, 0) / (means.length - 1);
  return {
    mean,
    standardError: Math.sqrt(variance),
    ciLow: quantile(sorted, 0.025),
    ciHigh: quantile(sorted, 0.975),
    iterations,
  };
}

/** Effective sample size implied by the variance inflation of the cluster
 * bootstrap over the iid bootstrap: ESS = n * Var_iid / Var_cluster. */
export function effectiveSampleSize(
  values: readonly number[],
  clusters: readonly (readonly number[])[],
  iterations = 4000,
  seed = 42,
): { nominal: number; effective: number; iid: BootstrapResult; cluster: BootstrapResult } {
  const iid = clusterBootstrapMean(values.map(v => [v]), iterations, seed);
  const cluster = clusterBootstrapMean(clusters, iterations, seed + 1);
  const ratio = cluster.standardError > 0
    ? (iid.standardError / cluster.standardError) ** 2 : Number.NaN;
  return {
    nominal: values.length,
    effective: Number.isFinite(ratio) ? values.length * Math.min(1, ratio) : Number.NaN,
    iid,
    cluster,
  };
}
