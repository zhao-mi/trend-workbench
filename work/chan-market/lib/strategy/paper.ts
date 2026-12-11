import type { Candle } from '../market-types.ts';
import { positionSize } from './risk.ts';
import {
  assertFinitePositive, assertFraction,
  type StrategyDirection, type StrategySignal,
} from './types.ts';

/** Paper-trading (simulated) account. Virtual funds only: this module has
 * no exchange client, no credentials and no real order placement. State is
 * a plain JSON-serialisable object so callers can persist and resume it. */

export interface PaperConfig {
  symbol: string;
  initialEquity: number;
  feeBps: number;
  slippageBps: number;
  riskFraction: number;
  maxNotionalFraction: number;
  maxHoldingBars: number | null;
}

export interface PaperPosition {
  direction: StrategyDirection;
  entryTime: number;
  entryPrice: number;
  quantity: number;
  stopLoss: number;
  takeProfit: number;
  entryFee: number;
  barsHeld: number;
  signalReasons: string[];
}

export interface PaperTrade {
  direction: StrategyDirection;
  entryTime: number;
  entryPrice: number;
  exitTime: number;
  exitPrice: number;
  quantity: number;
  fees: number;
  pnl: number;
  exitReason: 'stop' | 'take-profit' | 'time';
  signalReasons: string[];
}

export interface PaperState {
  version: 1;
  config: PaperConfig;
  cash: number;
  peakEquity: number;
  position: PaperPosition | null;
  pendingSignal: StrategySignal | null;
  trades: PaperTrade[];
  equityHistory: { time: number; equity: number; drawdown: number }[];
  lastBarTime: number;
  createdAt: number;
  updatedAt: number;
}

export const PAPER_DEFAULTS: PaperConfig = {
  symbol: 'BTCUSDT', initialEquity: 10_000, feeBps: 5, slippageBps: 2,
  riskFraction: 0.01, maxNotionalFraction: 1, maxHoldingBars: null,
};

export function createPaperAccount(config: Partial<PaperConfig> = {}, now = Date.now()): PaperState {
  const merged = { ...PAPER_DEFAULTS, ...config };
  assertFinitePositive('initialEquity', merged.initialEquity);
  assertFraction('riskFraction', merged.riskFraction);
  assertFinitePositive('maxNotionalFraction', merged.maxNotionalFraction);
  if (!(merged.feeBps >= 0) || !(merged.slippageBps >= 0)) throw new RangeError('feeBps/slippageBps must be >= 0');
  return {
    version: 1, config: merged, cash: merged.initialEquity,
    peakEquity: merged.initialEquity, position: null, pendingSignal: null,
    trades: [], equityHistory: [], lastBarTime: 0, createdAt: now, updatedAt: now,
  };
}

export function paperEquity(state: PaperState, markPrice?: number): number {
  if (!state.position || markPrice === undefined) return state.cash;
  const sign = state.position.direction === 'long' ? 1 : -1;
  return state.cash + sign * (markPrice - state.position.entryPrice) * state.position.quantity;
}

/** Advance the simulated account by one closed bar.
 * A signal passed with bar i was confirmed at bar i's close and fills at
 * bar i+1's open when that bar is processed — same convention as backtest.
 * Bars must arrive in strictly increasing time order; stale bars are ignored. */
export function processPaperBar(
  state: PaperState, bar: Candle, signal: StrategySignal | null = null,
): { state: PaperState; events: string[] } {
  const events: string[] = [];
  if (bar.closed === false || bar.time <= state.lastBarTime) return { state, events };
  const next: PaperState = {
    ...state,
    trades: [...state.trades],
    equityHistory: [...state.equityHistory],
    position: state.position ? { ...state.position } : null,
  };
  const feeRate = next.config.feeBps / 10_000;
  const slippageRate = next.config.slippageBps / 10_000;

  if (next.pendingSignal && !next.position) {
    const pending = next.pendingSignal;
    const sign = pending.direction === 'long' ? 1 : -1;
    const entryPrice = bar.open * (1 + sign * slippageRate);
    if (pending.direction === 'long' ? pending.stopLoss < entryPrice : pending.stopLoss > entryPrice) {
      const size = positionSize({
        equity: next.cash, riskFraction: next.config.riskFraction,
        entryPrice, stopPrice: pending.stopLoss,
        maxNotionalFraction: next.config.maxNotionalFraction,
      });
      const entryFee = size.notional * feeRate;
      next.cash -= entryFee;
      next.position = {
        direction: pending.direction, entryTime: bar.time, entryPrice,
        quantity: size.quantity, stopLoss: pending.stopLoss,
        takeProfit: pending.takeProfit, entryFee, barsHeld: 0,
        signalReasons: [...pending.reasons],
      };
      events.push(`模拟开仓 ${pending.direction} ${next.config.symbol} @ ${entryPrice.toFixed(2)} 数量 ${size.quantity.toFixed(6)} 理由: ${pending.reasons.join('; ')}`);
    } else {
      events.push('模拟信号跳过: 开盘价已越过止损位');
    }
    next.pendingSignal = null;
  }

  if (next.position) {
    const pos = next.position;
    const sign = pos.direction === 'long' ? 1 : -1;
    pos.barsHeld += 1;
    const stopHit = sign === 1 ? bar.low <= pos.stopLoss : bar.high >= pos.stopLoss;
    const targetHit = sign === 1 ? bar.high >= pos.takeProfit : bar.low <= pos.takeProfit;
    let rawExit: number | null = null;
    let reason: PaperTrade['exitReason'] | null = null;
    if (stopHit) {
      rawExit = sign === 1 ? Math.min(bar.open, pos.stopLoss) : Math.max(bar.open, pos.stopLoss);
      reason = 'stop';
    } else if (targetHit) {
      rawExit = sign === 1 ? Math.max(bar.open, pos.takeProfit) : Math.min(bar.open, pos.takeProfit);
      reason = 'take-profit';
    } else if (next.config.maxHoldingBars !== null && pos.barsHeld >= next.config.maxHoldingBars) {
      rawExit = bar.close;
      reason = 'time';
    }
    if (rawExit !== null && reason) {
      const exitPrice = rawExit * (1 - sign * slippageRate);
      const exitFee = Math.abs(pos.quantity * exitPrice) * feeRate;
      const pnl = sign * (exitPrice - pos.entryPrice) * pos.quantity - pos.entryFee - exitFee;
      next.cash += sign * (exitPrice - pos.entryPrice) * pos.quantity - exitFee;
      next.trades.push({
        direction: pos.direction, entryTime: pos.entryTime, entryPrice: pos.entryPrice,
        exitTime: bar.time, exitPrice, quantity: pos.quantity,
        fees: pos.entryFee + exitFee, pnl, exitReason: reason,
        signalReasons: pos.signalReasons,
      });
      events.push(`模拟平仓 ${pos.direction} ${next.config.symbol} @ ${exitPrice.toFixed(2)} 原因 ${reason} 盈亏 ${pnl.toFixed(2)}`);
      next.position = null;
    }
  }

  if (signal && !next.position && !next.pendingSignal) {
    next.pendingSignal = signal;
    events.push(`记录模拟信号 ${signal.direction}（下一根 K 线开盘成交）理由: ${signal.reasons.join('; ')}`);
  }

  const equity = paperEquity(next, bar.close);
  next.peakEquity = Math.max(next.peakEquity, equity);
  next.equityHistory.push({
    time: bar.time, equity,
    drawdown: next.peakEquity > 0 ? (next.peakEquity - equity) / next.peakEquity : 0,
  });
  next.lastBarTime = bar.time;
  next.updatedAt = Date.now();
  return { state: next, events };
}

export function serializePaperState(state: PaperState): string {
  return JSON.stringify(state, null, 2);
}

export function deserializePaperState(json: string): PaperState {
  const parsed = JSON.parse(json) as PaperState;
  if (!parsed || parsed.version !== 1 || !parsed.config ||
    !Number.isFinite(parsed.cash) || !Array.isArray(parsed.trades) ||
    !Array.isArray(parsed.equityHistory)) {
    throw new RangeError('invalid paper-trading state file');
  }
  // Re-validate config through the constructor rules.
  createPaperAccount(parsed.config);
  return parsed;
}
