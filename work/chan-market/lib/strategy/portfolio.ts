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
