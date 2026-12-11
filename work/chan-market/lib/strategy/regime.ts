import type { Candle } from '../market-types.ts';
import type { BacktestTrade } from './backtest.ts';
import { adxSeries, atrSeries, emaSeries, rollingPercentileRank } from './indicators.ts';
import { assertPeriod } from './types.ts';

export type MarketRegimeLabel = 'bull' | 'bear' | 'range' | 'high-volatility' | 'unknown';

export interface RegimeOptions {
  trendEmaPeriod?: number;    // default 100
  adxPeriod?: number;         // default 14
  /** ADX below this = range-bound. Default 20. */
  rangeAdxThreshold?: number;
  /** ATR% percentile at/above this = high-volatility. Default 90. */
  highVolatilityPercentile?: number;
  volatilityWindow?: number;  // default 250
}

/** Causal market-regime label per bar, using only data up to that bar:
 * price vs long EMA for direction, ADX for trend strength, ATR% percentile
 * for volatility. Labels are known in real time — segmenting performance by
 * them does not leak future information, unlike labelling by future returns. */
export function classifyRegimes(
  candles: readonly Candle[], options: RegimeOptions = {},
): MarketRegimeLabel[] {
  const trendPeriod = options.trendEmaPeriod ?? 100;
  const adxPeriod = options.adxPeriod ?? 14;
  const rangeAdx = options.rangeAdxThreshold ?? 20;
  const highVolPct = options.highVolatilityPercentile ?? 90;
  const volWindow = options.volatilityWindow ?? 250;
  assertPeriod('trendEmaPeriod', trendPeriod);
  assertPeriod('adxPeriod', adxPeriod);
  assertPeriod('volatilityWindow', volWindow);
  const closes = candles.map(c => c.close);
  const trendEma = emaSeries(closes, trendPeriod);
  const adx = adxSeries(candles, adxPeriod);
  const atr = atrSeries(candles, 14);
  const atrPct = atr.map((a, i) => (a == null ? null : (a / candles[i].close) * 100));
  const volRank = rollingPercentileRank(atrPct, volWindow);
  return candles.map((candle, i) => {
    const ema = trendEma[i];
    if (ema == null || adx[i] == null) return 'unknown';
    if (volRank[i] != null && volRank[i]! >= highVolPct) return 'high-volatility';
    if (adx[i]! < rangeAdx) return 'range';
    return candle.close >= ema ? 'bull' : 'bear';
  });
}

export interface RegimePerformance {
  regime: MarketRegimeLabel;
  bars: number;
  trades: number;
  winRate: number;
  netPnl: number;
}

/** Attribute closed trades to the regime at their signal bar and count bars
 * per regime, so performance can be read per market phase. */
export function performanceByRegime(
  regimes: readonly MarketRegimeLabel[],
  trades: readonly BacktestTrade[],
): RegimePerformance[] {
  const labels: MarketRegimeLabel[] = ['bull', 'bear', 'range', 'high-volatility', 'unknown'];
  return labels.map(regime => {
    const inRegime = trades.filter(t => regimes[t.signalIndex] === regime);
    return {
      regime,
      bars: regimes.filter(r => r === regime).length,
      trades: inRegime.length,
      winRate: inRegime.length
        ? inRegime.filter(t => t.pnl > 0).length / inRegime.length : 0,
      netPnl: inRegime.reduce((sum, t) => sum + t.pnl, 0),
    };
  }).filter(row => row.bars > 0 || row.trades > 0);
}
