import type { Candle } from '../market-types.ts';
import { emaSeries } from './indicators.ts';
import type { StrategyDirection, StrategySignal } from './types.ts';

/** BTC trend direction at each timestamp: fast EMA vs slow EMA on BTC bars
 * closed at or before the timestamp. Returns a lookup function. */
export function btcDirectionLookup(
  btcCandles: readonly Candle[], fastPeriod = 20, slowPeriod = 50,
): (time: number) => StrategyDirection | 'neutral' {
  const closes = btcCandles.map(c => c.close);
  const fast = emaSeries(closes, fastPeriod);
  const slow = emaSeries(closes, slowPeriod);
  return (time: number) => {
    let lo = 0, hi = btcCandles.length - 1, index = -1;
    while (lo <= hi) {
      const mid = (lo + hi) >> 1;
      if (btcCandles[mid].time <= time) { index = mid; lo = mid + 1; }
      else hi = mid - 1;
    }
    if (index < 0) return 'neutral';
    const f = fast[index], s = slow[index];
    if (f == null || s == null || f === s) return 'neutral';
    return f > s ? 'long' : 'short';
  };
}

/** Keep altcoin signals only when BTC's trend agrees. BTC/ETH/SOL are
 * highly correlated; trading alts against BTC's trend mostly adds the same
 * bet with extra noise. BTC's own signals pass through unchanged. */
export function gateAltSignalsByBtc(
  symbol: string,
  signals: readonly StrategySignal[],
  btcDirection: (time: number) => StrategyDirection | 'neutral',
): StrategySignal[] {
  if (symbol.startsWith('BTC')) return [...signals];
  return signals.filter(signal => btcDirection(signal.time) === signal.direction);
}

export interface PortfolioRiskLimits {
  /** Total risk across all symbols if every stop is hit, fraction of equity. */
  maxTotalRiskFraction: number;
  /** Per-symbol risk cap, fraction of equity. */
  maxSymbolRiskFraction: number;
}

/** Scale per-symbol risk fractions so concurrent positions cannot exceed
 * the portfolio cap. With N highly correlated symbols each risking r, the
 * worst case is N*r — this returns the capped per-symbol risk to feed each
 * symbol's backtest/paper account (equal split of the total cap). */
export function cappedSymbolRisk(
  requestedRiskFraction: number,
  symbolCount: number,
  limits: PortfolioRiskLimits,
): number {
  if (!Number.isInteger(symbolCount) || symbolCount < 1) {
    throw new RangeError('symbolCount must be a positive integer');
  }
  for (const [name, value] of Object.entries(limits)) {
    if (!(value > 0 && value <= 1)) throw new RangeError(`${name} must be in (0, 1]`);
  }
  return Math.min(
    requestedRiskFraction,
    limits.maxSymbolRiskFraction,
    limits.maxTotalRiskFraction / symbolCount,
  );
}

/** Combine per-symbol equity curves (same timestamps) into one portfolio
 * curve with equal initial weights. Drawdown must be read from this
 * combined path — averaging single-symbol drawdowns understates risk when
 * symbols fall together. */
export function combineEquityCurves(
  curves: readonly (readonly { time: number; equity: number }[])[],
): { time: number; equity: number }[] {
  if (curves.length === 0) return [];
  const length = Math.min(...curves.map(c => c.length));
  const out: { time: number; equity: number }[] = [];
  for (let i = 0; i < length; i++) {
    const equity = curves.reduce((sum, curve) => {
      const initial = curve[0]?.equity || 1;
      return sum + curve[i].equity / initial / curves.length;
    }, 0);
    out.push({ time: curves[0][i].time, equity });
  }
  return out;
}

/** Pearson correlation of per-bar returns of two equity curves aligned by
 * timestamp. Returns null when fewer than 3 overlapping return points or
 * either series has zero variance. Used to judge whether a new strategy
 * actually diversifies the existing one or is the same bet in disguise. */
export function equityReturnCorrelation(
  a: readonly { time: number; equity: number }[],
  b: readonly { time: number; equity: number }[],
): number | null {
  const bByTime = new Map(b.map(point => [point.time, point.equity]));
  const pairs: [number, number][] = [];
  let previousA: number | null = null, previousB: number | null = null;
  for (const point of a) {
    const equityB = bByTime.get(point.time);
    if (equityB === undefined) continue;
    if (previousA !== null && previousB !== null && previousA > 0 && previousB > 0) {
      pairs.push([point.equity / previousA - 1, equityB / previousB - 1]);
    }
    previousA = point.equity; previousB = equityB;
  }
  if (pairs.length < 3) return null;
  const meanA = pairs.reduce((s, pair) => s + pair[0], 0) / pairs.length;
  const meanB = pairs.reduce((s, pair) => s + pair[1], 0) / pairs.length;
  let covariance = 0, varianceA = 0, varianceB = 0;
  for (const [ra, rb] of pairs) {
    covariance += (ra - meanA) * (rb - meanB);
    varianceA += (ra - meanA) ** 2;
    varianceB += (rb - meanB) ** 2;
  }
  if (varianceA <= 0 || varianceB <= 0) return null;
  return covariance / Math.sqrt(varianceA * varianceB);
}

/** Weighted blend of equity curves (weights need not sum to 1; they are
 * normalised). Curves are aligned on the first curve's timestamps present
 * in every curve. */
export function blendEquityCurves(
  curves: readonly (readonly { time: number; equity: number }[])[],
  weights: readonly number[],
): { time: number; equity: number }[] {
  if (curves.length === 0 || curves.length !== weights.length) {
    throw new RangeError('curves and weights must be non-empty and equal length');
  }
  const totalWeight = weights.reduce((s, w) => s + w, 0);
  if (!(totalWeight > 0)) throw new RangeError('weights must sum to > 0');
  const lookups = curves.map(curve => new Map(curve.map(p => [p.time, p.equity])));
  const initials = curves.map(curve => curve[0]?.equity || 1);
  const out: { time: number; equity: number }[] = [];
  for (const point of curves[0]) {
    let equity = 0, complete = true;
    for (let i = 0; i < curves.length; i++) {
      const value = lookups[i].get(point.time);
      if (value === undefined) { complete = false; break; }
      equity += (weights[i] / totalWeight) * (value / initials[i]);
    }
    if (complete) out.push({ time: point.time, equity });
  }
  return out;
}
