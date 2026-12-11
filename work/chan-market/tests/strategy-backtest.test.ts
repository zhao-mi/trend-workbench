import test from 'node:test';
import assert from 'node:assert/strict';
import { runBacktest } from '../lib/strategy/backtest.ts';
import { drawdownCircuitBreaker, maxDrawdown, positionSize } from '../lib/strategy/risk.ts';
import type { Candle } from '../lib/market-types.ts';
import type { StrategySignal } from '../lib/strategy/types.ts';

const start = Date.UTC(2026, 0, 1) / 1000;
function bar(index: number, open: number, high: number, low: number, close: number): Candle {
  return { time: start + index * 3600, open, high, low, close, volume: 10, closed: true };
}
function signal(index: number, direction: 'long' | 'short', stopLoss: number, takeProfit: number): StrategySignal {
  return {
    index, time: start + index * 3600, direction, entryReference: 100,
    stopLoss, takeProfit, atr: 2, reasons: ['test'],
  };
}

test('backtest fills at the next bar open, never the signal bar (no lookahead)', () => {
  const candles = [
    bar(0, 100, 101, 99, 100),
    bar(1, 105, 106, 104, 105), // gap up: fill must be 105, not signal close 100
    bar(2, 105, 120, 104, 118),
  ];
  const result = runBacktest(candles, [signal(0, 'long', 95, 115)],
    { feeBps: 0, slippageBps: 0, riskFraction: 0.1 });
  assert.equal(result.tradeCount, 1);
  assert.equal(result.trades[0].entryIndex, 1);
  assert.equal(result.trades[0].entryPrice, 105);
  assert.equal(result.trades[0].exitReason, 'take-profit');
  assert.ok(result.trades[0].pnl > 0);
});

test('fees and slippage reduce PnL versus the frictionless run', () => {
  const candles = [bar(0, 100, 101, 99, 100), bar(1, 100, 101, 99, 100), bar(2, 110, 111, 109, 110)];
  const signals = [signal(0, 'long', 90, 200)];
  const free = runBacktest(candles, signals, { feeBps: 0, slippageBps: 0 });
  const costly = runBacktest(candles, signals, { feeBps: 10, slippageBps: 10 });
  assert.ok(costly.finalEquity < free.finalEquity);
  assert.ok(costly.trades[0].fees > 0);
  assert.ok(costly.trades[0].entryPrice > 100); // adverse slippage on entry
});

test('stop loss triggers intrabar and gaps fill at the worse open', () => {
  const candles = [bar(0, 100, 101, 99, 100), bar(1, 100, 101, 99, 100), bar(2, 80, 82, 78, 81)];
  const result = runBacktest(candles, [signal(0, 'long', 95, 130)],
    { feeBps: 0, slippageBps: 0, riskFraction: 0.1 });
  assert.equal(result.trades[0].exitReason, 'stop');
  assert.equal(result.trades[0].exitPrice, 80); // gapped through 95
  assert.ok(result.trades[0].pnl < 0);
  assert.equal(result.winRate, 0);
});

test('short positions profit when price falls to target', () => {
  const candles = [bar(0, 100, 101, 99, 100), bar(1, 100, 101, 99, 100), bar(2, 90, 91, 84, 86)];
  const result = runBacktest(candles, [signal(0, 'short', 105, 85)],
    { feeBps: 0, slippageBps: 0 });
  assert.equal(result.trades[0].exitReason, 'take-profit');
  assert.ok(result.trades[0].pnl > 0);
  assert.equal(result.profitFactor, Infinity);
});

test('empty data and invalid params are handled', () => {
  const empty = runBacktest([], []);
  assert.equal(empty.tradeCount, 0);
  assert.equal(empty.finalEquity, empty.initialEquity);
  assert.equal(empty.maxDrawdown, 0);
  assert.throws(() => runBacktest([], [], { riskFraction: 2 }), RangeError);
  assert.throws(() => runBacktest([bar(0, 100, 101, 99, 100)], [signal(5, 'long', 90, 110)]), RangeError);
});

test('position sizing respects risk, notional and volatility caps', () => {
  const byRisk = positionSize({ equity: 10_000, riskFraction: 0.01, entryPrice: 100, stopPrice: 95 });
  assert.equal(byRisk.quantity, 20);
  assert.equal(byRisk.riskAmount, 100);
  assert.equal(byRisk.cappedBy, 'risk');
  const byNotional = positionSize({
    equity: 10_000, riskFraction: 0.5, entryPrice: 100, stopPrice: 99, maxNotionalFraction: 1,
  });
  assert.equal(byNotional.notional, 10_000);
  assert.equal(byNotional.cappedBy, 'notional');
  const byVolatility = positionSize({
    equity: 10_000, riskFraction: 0.01, entryPrice: 100, stopPrice: 95,
    atrPct: 4, targetVolatilityPct: 2,
  });
  assert.equal(byVolatility.quantity, 10);
  assert.equal(byVolatility.cappedBy, 'volatility');
  assert.throws(() => positionSize({ equity: 100, riskFraction: 0.01, entryPrice: 100, stopPrice: 100 }), RangeError);
});

test('drawdown helpers measure peak-to-trough and trip the breaker', () => {
  const info = maxDrawdown([100, 120, 90, 110]);
  assert.equal(info.maxDrawdown, 0.25);
  assert.equal(info.peakIndex, 1);
  assert.equal(info.troughIndex, 2);
  assert.equal(drawdownCircuitBreaker({ peakEquity: 120, currentEquity: 90, maxDrawdownFraction: 0.2 }).tripped, true);
  assert.equal(drawdownCircuitBreaker({ peakEquity: 120, currentEquity: 110, maxDrawdownFraction: 0.2 }).tripped, false);
});
