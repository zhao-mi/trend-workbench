import type { Candle } from '../market-types.ts';
import { atrSeries, emaSeries, priorDonchian } from './indicators.ts';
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
}

export const TREND_DEFAULTS = Object.freeze({
  fastEmaPeriod: 20, slowEmaPeriod: 50, donchianPeriod: 20, atrPeriod: 14,
  atrStopMultiple: 2, targetRMultiple: 2, minAtrPct: 0, maxAtrPct: Infinity,
  allowShort: true,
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

  const { bars, indexes } = closedCandles(candles);
  const closes = bars.map(c => c.close);
  const fast = emaSeries(closes, p.fastEmaPeriod);
  const slow = emaSeries(closes, p.slowEmaPeriod);
  const atr = atrSeries(bars, p.atrPeriod);
  const channel = priorDonchian(bars, p.donchianPeriod);
  const signals: StrategySignal[] = [];

  for (let i = 0; i < bars.length; i++) {
    const f = fast[i], s = slow[i], a = atr[i];
    const upper = channel.high[i], lower = channel.low[i];
    if (f == null || s == null || a == null || a <= 0 || upper == null || lower == null) continue;
    const close = bars[i].close;
    const atrPct = (a / close) * 100;
    if (atrPct < p.minAtrPct || atrPct > p.maxAtrPct) continue;

    let direction: 'long' | 'short' | null = null;
    if (f > s && close > upper) direction = 'long';
    else if (p.allowShort && f < s && close < lower) direction = 'short';
    if (!direction) continue;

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
      ],
    });
  }
  return signals;
}
