import type { Candle } from '../market-types.ts';

export type StrategyDirection = 'long' | 'short';

/** A signal confirmed at the close of candles[index]. It must only be
 * executed on a later bar (the backtest engine uses the next bar's open). */
export interface StrategySignal {
  index: number;
  time: number;
  direction: StrategyDirection;
  /** Close of the confirming bar; a reference only, never a fill price. */
  entryReference: number;
  stopLoss: number;
  takeProfit: number;
  atr: number;
  /** Optional conviction weight in (0, 1]; ensemble signals use the vote
   * share so position risk scales with agreement. Default 1. */
  weight?: number;
  reasons: string[];
}

export function assertFinitePositive(name: string, value: number): void {
  if (!Number.isFinite(value) || value <= 0) throw new RangeError(`${name} must be a finite number > 0`);
}

export function assertFraction(name: string, value: number, allowZero = false): void {
  const ok = Number.isFinite(value) && value <= 1 && (allowZero ? value >= 0 : value > 0);
  if (!ok) throw new RangeError(`${name} must be a fraction in ${allowZero ? '[0, 1]' : '(0, 1]'}`);
}

export function assertPeriod(name: string, value: number): void {
  if (!Number.isInteger(value) || value < 1) throw new RangeError(`${name} must be a positive integer`);
}

/** Validate a candle series used for signals/backtests. Unclosed bars are
 * rejected by callers that need confirmed data; here we only check shape,
 * positivity and strictly increasing time so indexes stay unambiguous. */
export function assertCandles(candles: readonly Candle[]): void {
  let previousTime = 0;
  for (let i = 0; i < candles.length; i++) {
    const c = candles[i];
    if (!c || ![c.time, c.open, c.high, c.low, c.close, c.volume].every(Number.isFinite) ||
      c.time <= previousTime || c.volume < 0 ||
      Math.min(c.open, c.high, c.low, c.close) <= 0 ||
      c.high < Math.max(c.open, c.close) || c.low > Math.min(c.open, c.close)) {
      throw new RangeError(`invalid candle at index ${i}`);
    }
    previousTime = c.time;
  }
}

/** Closed candles only, preserving original indexes via the returned map. */
export function closedCandles(candles: readonly Candle[]): { bars: Candle[]; indexes: number[] } {
  assertCandles(candles);
  const bars: Candle[] = [];
  const indexes: number[] = [];
  candles.forEach((candle, index) => {
    if (candle.closed !== false) { bars.push(candle); indexes.push(index); }
  });
  return { bars, indexes };
}
