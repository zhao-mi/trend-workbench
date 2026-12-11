import type { Candle } from '../market-types.ts';
import {
  adxSeries, atrSeries, emaSeries, emaSlopeSeries, priorDonchian, rollingPercentileRank,
} from './indicators.ts';
import { assertFinitePositive, assertPeriod, closedCandles, type StrategySignal } from './types.ts';

export interface TrendStrategyParams {
  fastEmaPeriod?: number;   // default 20
  slowEmaPeriod?: number;   // default 50
  donchianPeriod?: number;  // default 20
  atrPeriod?: number;       // default 14
  /** Stop distance in ATRs. Default 2. */
  atrStopMultiple?: number;
  /** Take-profit distance as a multiple of the stop distance. Default 2. */
  targetRMultiple?: number;
  /** Skip signals when ATR/close*100 is outside [min, max]. Defaults 0 / Infinity. */
  minAtrPct?: number;
  maxAtrPct?: number;
  allowShort?: boolean;     // default true
  /** Skip signals when ADX is below this (range-bound chop). Default 0 = off.
   * Industry-common threshold is 20-25. */
  minAdx?: number;
  adxPeriod?: number;       // default 14
  /** Skip signals when ATR% percentile rank (trailing window) is above this,
   * i.e. volatility is historically extreme. Default 100 = off. */
  maxVolatilityPercentile?: number;
  volatilityWindow?: number; // default 250
  /** Require fast EMA slope to agree with direction and slow EMA slope to
   * not be flat/opposing. Default false (legacy behaviour). */
  requireEmaSlopeAlignment?: boolean;
  emaSlopeLookback?: number; // default 5 bars
  /** Minimum |fast EMA slope| in %/bar when alignment is required. Default 0. */
  minFastEmaSlopePct?: number;
  /** Slow EMA slope within ±this %/bar counts as flat and is rejected when
   * alignment is required. Default 0. */
  flatSlowEmaSlopePct?: number;
  /** Minimum breakout distance beyond the Donchian channel, in ATRs.
   * Filters marginal pokes through the channel. Default 0. */
  minBreakoutAtr?: number;
}

export const TREND_DEFAULTS = Object.freeze({
  fastEmaPeriod: 20, slowEmaPeriod: 50, donchianPeriod: 20, atrPeriod: 14,
  atrStopMultiple: 2, targetRMultiple: 2, minAtrPct: 0, maxAtrPct: Infinity,
  allowShort: true, minAdx: 0, adxPeriod: 14,
  maxVolatilityPercentile: 100, volatilityWindow: 250,
  requireEmaSlopeAlignment: false, emaSlopeLookback: 5,
  minFastEmaSlopePct: 0, flatSlowEmaSlopePct: 0, minBreakoutAtr: 0,
});

/** Direction of the higher timeframe at time `asOf`, using only higher bars
 * that start at or before `asOf`. Callers must pass completed higher bars;
 * a bar stamped at its open time is only known once it has closed, so in
 * live use the caller should lag the higher series accordingly. */
function higherDirection(
  higher: readonly Candle[], fastPeriod: number, slowPeriod: number, asOf: number,
): 'long' | 'short' | 'neutral' {
  const usable = higher.filter(c => c.closed !== false && c.time <= asOf);
  if (usable.length < slowPeriod) return 'neutral';
  const closes = usable.map(c => c.close);
  const fast = emaSeries(closes, fastPeriod).at(-1);
  const slow = emaSeries(closes, slowPeriod).at(-1);
  if (fast == null || slow == null || fast === slow) return 'neutral';
  return fast > slow ? 'long' : 'short';
}

/** Trend-following breakout signals, confirmed on bar close.
 *
 * Long: fast EMA above slow EMA, close breaks the prior Donchian high,
 * ATR% inside the configured band, and (when higher bars are supplied) the
 * higher timeframe EMA direction agrees. Short is the mirror image.
 * The signal at index i depends only on bars up to i — no future data. */
export function generateTrendSignals(
  candles: readonly Candle[],
  params: TrendStrategyParams = {},
  higherCandles?: readonly Candle[],
): StrategySignal[] {
  const p = { ...TREND_DEFAULTS, ...params };
  assertPeriod('fastEmaPeriod', p.fastEmaPeriod);
  assertPeriod('slowEmaPeriod', p.slowEmaPeriod);
  assertPeriod('donchianPeriod', p.donchianPeriod);
  assertPeriod('atrPeriod', p.atrPeriod);
  assertFinitePositive('atrStopMultiple', p.atrStopMultiple);
  assertFinitePositive('targetRMultiple', p.targetRMultiple);
  if (p.fastEmaPeriod >= p.slowEmaPeriod) throw new RangeError('fastEmaPeriod must be < slowEmaPeriod');
  if (!(p.minAtrPct >= 0) || !(p.maxAtrPct >= p.minAtrPct)) {
    throw new RangeError('ATR pct band must satisfy 0 <= minAtrPct <= maxAtrPct');
  }
  assertPeriod('adxPeriod', p.adxPeriod);
  assertPeriod('volatilityWindow', p.volatilityWindow);
  if (!(p.minAdx >= 0 && p.minAdx <= 100)) throw new RangeError('minAdx must be in [0, 100]');
  if (!(p.maxVolatilityPercentile > 0 && p.maxVolatilityPercentile <= 100)) {
    throw new RangeError('maxVolatilityPercentile must be in (0, 100]');
  }
  assertPeriod('emaSlopeLookback', p.emaSlopeLookback);
  if (!(p.minFastEmaSlopePct >= 0)) throw new RangeError('minFastEmaSlopePct must be >= 0');
  if (!(p.flatSlowEmaSlopePct >= 0)) throw new RangeError('flatSlowEmaSlopePct must be >= 0');
  if (!(p.minBreakoutAtr >= 0)) throw new RangeError('minBreakoutAtr must be >= 0');

  const { bars, indexes } = closedCandles(candles);
  const closes = bars.map(c => c.close);
  const fast = emaSeries(closes, p.fastEmaPeriod);
  const slow = emaSeries(closes, p.slowEmaPeriod);
  const atr = atrSeries(bars, p.atrPeriod);
  const channel = priorDonchian(bars, p.donchianPeriod);
  const adx = p.minAdx > 0 ? adxSeries(bars, p.adxPeriod) : null;
  const fastSlope = p.requireEmaSlopeAlignment
    ? emaSlopeSeries(closes, p.fastEmaPeriod, p.emaSlopeLookback) : null;
  const slowSlope = p.requireEmaSlopeAlignment
    ? emaSlopeSeries(closes, p.slowEmaPeriod, p.emaSlopeLookback) : null;
  const atrPctSeries = atr.map((a, i) => (a == null ? null : (a / bars[i].close) * 100));
  const volPercentile = p.maxVolatilityPercentile < 100
    ? rollingPercentileRank(atrPctSeries, p.volatilityWindow) : null;
  const signals: StrategySignal[] = [];

  for (let i = 0; i < bars.length; i++) {
    const f = fast[i], s = slow[i], a = atr[i];
    const upper = channel.high[i], lower = channel.low[i];
    if (f == null || s == null || a == null || a <= 0 || upper == null || lower == null) continue;
    const close = bars[i].close;
    const atrPct = (a / close) * 100;
    if (atrPct < p.minAtrPct || atrPct > p.maxAtrPct) continue;
    if (adx && (adx[i] == null || adx[i]! < p.minAdx)) continue;
    if (volPercentile && (volPercentile[i] == null || volPercentile[i]! > p.maxVolatilityPercentile)) continue;

    let direction: 'long' | 'short' | null = null;
    if (f > s && close > upper + p.minBreakoutAtr * a) direction = 'long';
    else if (p.allowShort && f < s && close < lower - p.minBreakoutAtr * a) direction = 'short';
    if (!direction) continue;
    if (fastSlope && slowSlope) {
      const fs = fastSlope[i], ss = slowSlope[i];
      if (fs == null || ss == null) continue;
      const sign = direction === 'long' ? 1 : -1;
      if (sign * fs < p.minFastEmaSlopePct || sign * fs <= 0) continue;
      if (sign * ss <= p.flatSlowEmaSlopePct) continue;
    }

    if (higherCandles && higherCandles.length > 0) {
      const higher = higherDirection(higherCandles, p.fastEmaPeriod, p.slowEmaPeriod, bars[i].time);
      if (higher !== direction) continue;
    }

    const sign = direction === 'long' ? 1 : -1;
    const stopDistance = a * p.atrStopMultiple;
    signals.push({
      index: indexes[i],
      time: bars[i].time,
      direction,
      entryReference: close,
      stopLoss: close - sign * stopDistance,
      takeProfit: close + sign * stopDistance * p.targetRMultiple,
      atr: a,
      reasons: [
        direction === 'long'
          ? `EMA${p.fastEmaPeriod} above EMA${p.slowEmaPeriod}`
          : `EMA${p.fastEmaPeriod} below EMA${p.slowEmaPeriod}`,
        direction === 'long'
          ? `close broke prior ${p.donchianPeriod}-bar high ${upper}`
          : `close broke prior ${p.donchianPeriod}-bar low ${lower}`,
        `ATR ${a.toFixed(4)} (${atrPct.toFixed(2)}% of price)`,
        ...(higherCandles?.length ? ['higher timeframe EMA direction agrees'] : []),
        ...(adx ? [`ADX ${adx[i]!.toFixed(1)} >= ${p.minAdx}`] : []),
        ...(volPercentile ? [`volatility percentile ${volPercentile[i]!.toFixed(0)} <= ${p.maxVolatilityPercentile}`] : []),
        ...(fastSlope ? [`EMA slope fast ${fastSlope[i]!.toFixed(3)}%/bar slow ${slowSlope![i]!.toFixed(3)}%/bar`] : []),
        ...(p.minBreakoutAtr > 0 ? [`breakout >= ${p.minBreakoutAtr} ATR beyond channel`] : []),
      ],
    });
  }
  return signals;
}
