import type { Candle } from '../market-types.ts';
import { assertPeriod } from './types.ts';

/** Causal EMA series. Entries before the seed window are null; the value at
 * index i only depends on closes up to and including i. */
export function emaSeries(values: readonly number[], period: number): (number | null)[] {
  assertPeriod('period', period);
  const out: (number | null)[] = new Array(values.length).fill(null);
  if (values.length < period) return out;
  let seed = 0;
  for (let i = 0; i < period; i++) seed += values[i];
  let ema = seed / period;
  out[period - 1] = ema;
  const k = 2 / (period + 1);
  for (let i = period; i < values.length; i++) {
    ema = values[i] * k + ema * (1 - k);
    out[i] = ema;
  }
  return out;
}

/** Wilder ATR series. First value at index `period` (needs period+1 bars). */
export function atrSeries(candles: readonly Candle[], period = 14): (number | null)[] {
  assertPeriod('period', period);
  const out: (number | null)[] = new Array(candles.length).fill(null);
  if (candles.length <= period) return out;
  let atr = 0;
  for (let i = 1; i <= period; i++) atr += trueRange(candles[i], candles[i - 1].close) / period;
  out[period] = atr;
  for (let i = period + 1; i < candles.length; i++) {
    atr = (atr * (period - 1) + trueRange(candles[i], candles[i - 1].close)) / period;
    out[i] = atr;
  }
  return out;
}

export function trueRange(candle: Candle, previousClose: number): number {
  return Math.max(
    candle.high - candle.low,
    Math.abs(candle.high - previousClose),
    Math.abs(candle.low - previousClose),
  );
}

/** Highest high / lowest low of the `period` bars strictly before index i.
 * Excluding bar i is what makes a close beyond the channel a breakout. */
export function priorDonchian(
  candles: readonly Candle[], period: number,
): { high: (number | null)[]; low: (number | null)[] } {
  assertPeriod('period', period);
  const high: (number | null)[] = new Array(candles.length).fill(null);
  const low: (number | null)[] = new Array(candles.length).fill(null);
  for (let i = period; i < candles.length; i++) {
    let h = -Infinity, l = Infinity;
    for (let j = i - period; j < i; j++) {
      if (candles[j].high > h) h = candles[j].high;
      if (candles[j].low < l) l = candles[j].low;
    }
    high[i] = h;
    low[i] = l;
  }
  return { high, low };
}

/** Rolling VWAP of typical price over the last `window` bars ending at i. */
export function vwapSeries(candles: readonly Candle[], window: number): (number | null)[] {
  assertPeriod('window', window);
  const out: (number | null)[] = new Array(candles.length).fill(null);
  let pv = 0, volume = 0;
  for (let i = 0; i < candles.length; i++) {
    const typical = (candles[i].high + candles[i].low + candles[i].close) / 3;
    pv += typical * candles[i].volume;
    volume += candles[i].volume;
    if (i >= window) {
      const old = candles[i - window];
      pv -= ((old.high + old.low + old.close) / 3) * old.volume;
      volume -= old.volume;
    }
    if (i >= window - 1 && volume > 0) out[i] = pv / volume;
  }
  return out;
}

/** Mean volume of the `period` bars strictly before index i. */
export function priorVolumeMean(candles: readonly Candle[], period: number): (number | null)[] {
  assertPeriod('period', period);
  const out: (number | null)[] = new Array(candles.length).fill(null);
  let sum = 0;
  for (let i = 0; i < candles.length; i++) {
    if (i >= period) out[i] = sum / period;
    sum += candles[i].volume;
    if (i >= period) sum -= candles[i - period].volume;
  }
  return out;
}

/** Wilder ADX series (trend strength, directionless). Causal: value at i
 * uses only bars up to i. First value needs roughly 2*period bars. */
export function adxSeries(candles: readonly Candle[], period = 14): (number | null)[] {
  assertPeriod('period', period);
  const out: (number | null)[] = new Array(candles.length).fill(null);
  if (candles.length <= period * 2) return out;
  let trSum = 0, plusDmSum = 0, minusDmSum = 0;
  const dx: (number | null)[] = new Array(candles.length).fill(null);
  for (let i = 1; i < candles.length; i++) {
    const up = candles[i].high - candles[i - 1].high;
    const down = candles[i - 1].low - candles[i].low;
    const plusDm = up > down && up > 0 ? up : 0;
    const minusDm = down > up && down > 0 ? down : 0;
    const tr = trueRange(candles[i], candles[i - 1].close);
    if (i <= period) {
      trSum += tr; plusDmSum += plusDm; minusDmSum += minusDm;
      if (i < period) continue;
    } else {
      trSum = trSum - trSum / period + tr;
      plusDmSum = plusDmSum - plusDmSum / period + plusDm;
      minusDmSum = minusDmSum - minusDmSum / period + minusDm;
    }
    if (trSum <= 0) continue;
    const plusDi = (plusDmSum / trSum) * 100;
    const minusDi = (minusDmSum / trSum) * 100;
    const denom = plusDi + minusDi;
    dx[i] = denom > 0 ? (Math.abs(plusDi - minusDi) / denom) * 100 : 0;
  }
  let adx: number | null = null;
  let seedSum = 0, seedCount = 0;
  for (let i = 0; i < candles.length; i++) {
    const value = dx[i];
    if (value == null) continue;
    if (adx === null) {
      seedSum += value; seedCount++;
      if (seedCount === period) { adx = seedSum / period; out[i] = adx; }
    } else {
      adx = (adx * (period - 1) + value) / period;
      out[i] = adx;
    }
  }
  return out;
}

/** Causal rolling percentile rank (0-100) of values[i] within the last
 * `window` non-null values ending at i. Null until `window` values exist,
 * so early bars never borrow a distribution from the future. */
export function rollingPercentileRank(
  values: readonly (number | null)[], window: number,
): (number | null)[] {
  assertPeriod('window', window);
  const out: (number | null)[] = new Array(values.length).fill(null);
  const history: number[] = [];
  for (let i = 0; i < values.length; i++) {
    const value = values[i];
    if (value == null || !Number.isFinite(value)) continue;
    history.push(value);
    if (history.length > window) history.shift();
    if (history.length === window) {
      const belowOrEqual = history.filter(v => v <= value).length;
      out[i] = (belowOrEqual / window) * 100;
    }
  }
  return out;
}

/** Normalised EMA slope: percent change of the EMA over `lookback` bars,
 * per bar. Positive = rising. Causal; null until EMA and lookback exist.
 * Near-zero slope = flat EMA (trend exhaustion / range). */
export function emaSlopeSeries(
  values: readonly number[], period: number, lookback = 5,
): (number | null)[] {
  assertPeriod('period', period);
  assertPeriod('lookback', lookback);
  const ema = emaSeries(values, period);
  return ema.map((value, i) => {
    const previous = i >= lookback ? ema[i - lookback] : null;
    if (value == null || previous == null || previous <= 0) return null;
    return ((value / previous - 1) * 100) / lookback;
  });
}

/** UTC session VWAP: cumulative typical-price VWAP resetting each UTC day.
 * Causal within the day; the first bar of a day is its own VWAP. */
export function sessionVwapSeries(candles: readonly Candle[]): (number | null)[] {
  const out: (number | null)[] = new Array(candles.length).fill(null);
  let day = -1, pv = 0, volume = 0;
  for (let i = 0; i < candles.length; i++) {
    const candleDay = Math.floor(candles[i].time / 86_400);
    if (candleDay !== day) { day = candleDay; pv = 0; volume = 0; }
    const typical = (candles[i].high + candles[i].low + candles[i].close) / 3;
    pv += typical * candles[i].volume;
    volume += candles[i].volume;
    if (volume > 0) out[i] = pv / volume;
  }
  return out;
}

/** Mean volume of the same UTC time-of-day slot over the previous `days`
 * occurrences (strictly before bar i). Crypto volume has a strong intraday
 * seasonal pattern; comparing 03:00 UTC volume with the trailing mean
 * mostly measures the clock, not participation. Null until at least
 * `minDays` prior occurrences exist. */
export function sameTimeVolumeMean(
  candles: readonly Candle[], days = 14, minDays = 5,
): (number | null)[] {
  assertPeriod('days', days);
  assertPeriod('minDays', minDays);
  const out: (number | null)[] = new Array(candles.length).fill(null);
  const bySlot = new Map<number, number[]>();
  for (let i = 0; i < candles.length; i++) {
    const slot = candles[i].time % 86_400;
    const history = bySlot.get(slot) ?? [];
    if (history.length >= minDays) {
      const window = history.slice(-days);
      out[i] = window.reduce((s, v) => s + v, 0) / window.length;
    }
    history.push(candles[i].volume);
    bySlot.set(slot, history);
  }
  return out;
}
