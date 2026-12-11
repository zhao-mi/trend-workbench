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
