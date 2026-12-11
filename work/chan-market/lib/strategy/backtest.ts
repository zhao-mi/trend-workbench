import type { Candle } from '../market-types.ts';
import { maxDrawdown, positionSize } from './risk.ts';
import {
  assertCandles, assertFinitePositive, assertFraction,
  type StrategyDirection, type StrategySignal,
} from './types.ts';

export interface BacktestParams {
  initialEquity?: number;       // default 10000
  /** Per-side fee in basis points of notional. Default 5. */
  feeBps?: number;
  /** Per-side adverse slippage in basis points. Default 2. */
  slippageBps?: number;
  /** Fraction of equity risked per trade at the stop. Default 0.01. */
  riskFraction?: number;
  /** Notional cap as a fraction of equity. Default 1 (no leverage). */
  maxNotionalFraction?: number;
  /** Trailing stop distance in ATRs; null disables. Default null. */
  trailingStopAtrMultiple?: number | null;
  /** Force exit after this many bars in position; null disables. Default null. */
  maxHoldingBars?: number | null;
  /** Bars per year for Sharpe annualisation. Caller must match the timeframe. Default 365. */
  periodsPerYear?: number;
  /** Perpetual funding events (time in epoch seconds, rate as a fraction,
   * e.g. 0.0001 = 0.01%). Longs pay when rate > 0, shorts receive; the
   * sign flips for negative rates. Omit for spot backtests. */
  fundingRates?: readonly { time: number; rate: number }[];
  /** Ignore the signal take-profit (trailing-stop-only exit mode). */
  ignoreTakeProfit?: boolean;
  /** Fraction of the position closed at the take-profit; the remainder
   * runs with the trailing stop (requires trailingStopAtrMultiple).
   * 0 disables. Default 0. */
  partialTakeProfitFraction?: number;
}

export type ExitReason = 'stop' | 'take-profit' | 'trailing-stop' | 'time' | 'end-of-data';

export interface BacktestTrade {
  direction: StrategyDirection;
  signalIndex: number;
  entryIndex: number;
  entryTime: number;
  entryPrice: number;
  exitIndex: number;
  exitTime: number;
  exitPrice: number;
  quantity: number;
  fees: number;
  /** Net funding paid over the holding period (negative = received). */
  fundingCost: number;
  /** Net PnL after entry/exit fees and funding. */
  pnl: number;
  exitReason: ExitReason;
  /** PnL realised by a partial take-profit before final exit, if any. */
  partialPnl?: number;
}

export interface BacktestResult {
  trades: BacktestTrade[];
  /** Mark-to-market equity at each bar close (unrealised PnL, entry fee paid). */
  equityCurve: { time: number; equity: number }[];
  initialEquity: number;
  finalEquity: number;
  totalReturn: number;
  maxDrawdown: number;
  sharpe: number;
  winRate: number;
  /** Gross profit / gross loss; Infinity when there are profits and no losses. */
  profitFactor: number;
  /** Average winning trade / average losing trade magnitude. */
  payoffRatio: number;
  tradeCount: number;
  skippedSignals: number;
}

interface Position {
  direction: StrategyDirection;
  signalIndex: number;
  entryIndex: number;
  entryTime: number;
  entryPrice: number;
  quantity: number;
  stop: number;
  takeProfit: number;
  atr: number;
  entryFee: number;
  fundingCost: number;
  extreme: number;
  trailingActive: boolean;
  partialDone: boolean;
  partialPnl: number;
  partialFees: number;
}

/** Event-driven backtest with no lookahead:
 * - a signal confirmed at bar i fills at bar i+1's open (plus slippage);
 * - stops/targets are checked against each bar's range, stop first when a
 *   bar spans both (conservative), gaps fill at the worse open;
 * - the trailing stop only tightens using completed bars, so it can never
 *   use the current bar's extreme to exit inside the same bar;
 * - one position at a time; signals while in a position are skipped.
 * Funding is modelled when fundingRates are supplied; borrow, liquidation
 * and partial fills are not modelled. */
export function runBacktest(
  candles: readonly Candle[],
  signals: readonly StrategySignal[],
  params: BacktestParams = {},
): BacktestResult {
  const initialEquity = params.initialEquity ?? 10_000;
  const feeBps = params.feeBps ?? 5;
  const slippageBps = params.slippageBps ?? 2;
  const riskFraction = params.riskFraction ?? 0.01;
  const maxNotionalFraction = params.maxNotionalFraction ?? 1;
  const trailingMultiple = params.trailingStopAtrMultiple ?? null;
  const ignoreTakeProfit = params.ignoreTakeProfit ?? false;
  const partialFraction = params.partialTakeProfitFraction ?? 0;
  if (!(partialFraction >= 0 && partialFraction < 1)) {
    throw new RangeError('partialTakeProfitFraction must be in [0, 1)');
  }
  if (partialFraction > 0 && trailingMultiple === null) {
    throw new RangeError('partial take-profit requires trailingStopAtrMultiple for the remainder');
  }
  const maxHoldingBars = params.maxHoldingBars ?? null;
  const periodsPerYear = params.periodsPerYear ?? 365;
  assertFinitePositive('initialEquity', initialEquity);
  assertFinitePositive('maxNotionalFraction', maxNotionalFraction);
  assertFinitePositive('periodsPerYear', periodsPerYear);
  assertFraction('riskFraction', riskFraction);
  if (!(feeBps >= 0) || !Number.isFinite(feeBps)) throw new RangeError('feeBps must be >= 0');
  if (!(slippageBps >= 0) || !Number.isFinite(slippageBps)) throw new RangeError('slippageBps must be >= 0');
  if (trailingMultiple !== null) assertFinitePositive('trailingStopAtrMultiple', trailingMultiple);
  if (maxHoldingBars !== null && (!Number.isInteger(maxHoldingBars) || maxHoldingBars < 1)) {
    throw new RangeError('maxHoldingBars must be a positive integer or null');
  }
  assertCandles(candles);

  const fundingSchedule = [...(params.fundingRates ?? [])]
    .filter(f => Number.isFinite(f.time) && Number.isFinite(f.rate))
    .sort((a, b) => a.time - b.time);
  let fundingCursor = 0;
  const feeRate = feeBps / 10_000;
  const slippageRate = slippageBps / 10_000;
  const byIndex = new Map<number, StrategySignal>();
  for (const signal of signals) {
    if (!Number.isInteger(signal.index) || signal.index < 0 || signal.index >= candles.length) {
      throw new RangeError(`signal index ${signal.index} is outside the candle series`);
    }
    if (!byIndex.has(signal.index)) byIndex.set(signal.index, signal);
  }

  let cash = initialEquity;
  let position: Position | null = null;
  let pending: StrategySignal | null = null;
  let skippedSignals = 0;
  const trades: BacktestTrade[] = [];
  const equityCurve: { time: number; equity: number }[] = [];

  const closePosition = (bar: Candle, index: number, rawPrice: number, reason: ExitReason) => {
    const pos = position!;
    const sign = pos.direction === 'long' ? 1 : -1;
    const exitPrice = rawPrice * (1 - sign * slippageRate);
    const exitFee = Math.abs(pos.quantity * exitPrice) * feeRate;
    const pnl = sign * (exitPrice - pos.entryPrice) * pos.quantity - pos.entryFee - exitFee - pos.fundingCost + pos.partialPnl;
    cash += sign * (exitPrice - pos.entryPrice) * pos.quantity - exitFee;
    trades.push({
      direction: pos.direction, signalIndex: pos.signalIndex,
      entryIndex: pos.entryIndex, entryTime: pos.entryTime, entryPrice: pos.entryPrice,
      exitIndex: index, exitTime: bar.time, exitPrice,
      quantity: pos.quantity, fees: pos.entryFee + exitFee + pos.partialFees, fundingCost: pos.fundingCost, pnl, exitReason: reason,
      ...(pos.partialDone ? { partialPnl: pos.partialPnl } : {}),
    });
    position = null;
  };

  for (let i = 0; i < candles.length; i++) {
    const bar = candles[i];

    // Fill yesterday's confirmed signal at this bar's open.
    if (pending && !position) {
      const sign = pending.direction === 'long' ? 1 : -1;
      const entryPrice = bar.open * (1 + sign * slippageRate);
      const stopDistance = Math.abs(entryPrice - pending.stopLoss);
      if (stopDistance > 0 && (pending.direction === 'long'
        ? pending.stopLoss < entryPrice : pending.stopLoss > entryPrice)) {
        const weight = Math.min(1, Math.max(0, pending.weight ?? 1));
        const size = positionSize({
          equity: cash, riskFraction: riskFraction * (weight > 0 ? weight : 1),
          entryPrice, stopPrice: pending.stopLoss, maxNotionalFraction,
        });
        const entryFee = size.notional * feeRate;
        cash -= entryFee;
        position = {
          direction: pending.direction, signalIndex: pending.index,
          entryIndex: i, entryTime: bar.time, entryPrice,
          quantity: size.quantity, stop: pending.stopLoss,
          takeProfit: pending.takeProfit, atr: pending.atr,
          entryFee, fundingCost: 0, extreme: entryPrice, trailingActive: false,
          partialDone: false, partialPnl: 0, partialFees: 0,
        };
      } else {
        skippedSignals++;
      }
      pending = null;
    }

    // Funding settles at its timestamp against positions opened before it.
    while (fundingCursor < fundingSchedule.length && fundingSchedule[fundingCursor].time <= bar.time) {
      const event = fundingSchedule[fundingCursor++];
      if (position && position.entryTime < event.time) {
        const sign = position.direction === 'long' ? 1 : -1;
        const cost = sign * event.rate * position.quantity * bar.open;
        position.fundingCost += cost;
        cash -= cost;
      }
    }

    if (position) {
      const pos = position;
      const sign = pos.direction === 'long' ? 1 : -1;
      const stopHit = sign === 1 ? bar.low <= pos.stop : bar.high >= pos.stop;
      const targetHit = sign === 1 ? bar.high >= pos.takeProfit : bar.low <= pos.takeProfit;
      if (stopHit) {
        // Gap through the stop fills at the open, never at the stop price.
        const raw = sign === 1 ? Math.min(bar.open, pos.stop) : Math.max(bar.open, pos.stop);
        closePosition(bar, i, raw, pos.trailingActive ? 'trailing-stop' : 'stop');
      } else if (targetHit && !ignoreTakeProfit && partialFraction > 0 && !pos.partialDone) {
        const raw = sign === 1 ? Math.max(bar.open, pos.takeProfit) : Math.min(bar.open, pos.takeProfit);
        const exitPrice = raw * (1 - sign * slippageRate);
        const closedQty = pos.quantity * partialFraction;
        const partialFee = Math.abs(closedQty * exitPrice) * feeRate;
        const partialPnl = sign * (exitPrice - pos.entryPrice) * closedQty - partialFee;
        cash += sign * (exitPrice - pos.entryPrice) * closedQty - partialFee;
        pos.partialPnl += partialPnl;
        pos.partialFees += partialFee;
        pos.quantity -= closedQty;
        pos.partialDone = true;
        // Remainder runs on the trailing stop from the next bar; move the
        // fixed stop to entry so the runner cannot turn into a full loss.
        pos.stop = sign === 1 ? Math.max(pos.stop, pos.entryPrice) : Math.min(pos.stop, pos.entryPrice);
        pos.extreme = sign === 1 ? Math.max(pos.extreme, bar.high) : Math.min(pos.extreme, bar.low);
      } else if (targetHit && !ignoreTakeProfit && partialFraction === 0) {
        const raw = sign === 1 ? Math.max(bar.open, pos.takeProfit) : Math.min(bar.open, pos.takeProfit);
        closePosition(bar, i, raw, 'take-profit');
      } else if (maxHoldingBars !== null && i - pos.entryIndex + 1 >= maxHoldingBars) {
        closePosition(bar, i, bar.close, 'time');
      } else if (trailingMultiple !== null && pos.atr > 0) {
        // Tighten only after this bar completes; applies from the next bar.
        pos.extreme = sign === 1 ? Math.max(pos.extreme, bar.high) : Math.min(pos.extreme, bar.low);
        const trailed = pos.extreme - sign * trailingMultiple * pos.atr;
        if (sign === 1 ? trailed > pos.stop : trailed < pos.stop) {
          pos.stop = trailed;
          pos.trailingActive = true;
        }
      }
    }

    const signal = byIndex.get(i);
    if (signal) {
      if (position || pending || i === candles.length - 1) skippedSignals++;
      else pending = signal;
    }

    const unrealised = position
      ? (position.direction === 'long' ? 1 : -1) * (bar.close - position.entryPrice) * position.quantity
      : 0;
    equityCurve.push({ time: bar.time, equity: cash + unrealised });
  }

  if (position && candles.length > 0) {
    const last = candles[candles.length - 1];
    closePosition(last, candles.length - 1, last.close, 'end-of-data');
    equityCurve[equityCurve.length - 1] = { time: last.time, equity: cash };
  }

  const finalEquity = cash;
  const wins = trades.filter(t => t.pnl > 0);
  const losses = trades.filter(t => t.pnl < 0);
  const grossProfit = wins.reduce((sum, t) => sum + t.pnl, 0);
  const grossLoss = -losses.reduce((sum, t) => sum + t.pnl, 0);
  const returns: number[] = [];
  for (let i = 1; i < equityCurve.length; i++) {
    const previous = equityCurve[i - 1].equity;
    if (previous > 0) returns.push(equityCurve[i].equity / previous - 1);
  }
  let sharpe = 0;
  if (returns.length > 1) {
    const mean = returns.reduce((a, b) => a + b, 0) / returns.length;
    const variance = returns.reduce((a, b) => a + (b - mean) ** 2, 0) / (returns.length - 1);
    const std = Math.sqrt(variance);
    if (std > 0) sharpe = (mean / std) * Math.sqrt(periodsPerYear);
  }

  return {
    trades,
    equityCurve,
    initialEquity,
    finalEquity,
    totalReturn: finalEquity / initialEquity - 1,
    maxDrawdown: maxDrawdown(equityCurve.map(p => p.equity)).maxDrawdown,
    sharpe,
    winRate: trades.length ? wins.length / trades.length : 0,
    profitFactor: grossLoss > 0 ? grossProfit / grossLoss : grossProfit > 0 ? Infinity : 0,
    payoffRatio: wins.length && losses.length
      ? (grossProfit / wins.length) / (grossLoss / losses.length) : 0,
    tradeCount: trades.length,
    skippedSignals,
  };
}
