import test from 'node:test';
import assert from 'node:assert/strict';
import {
  createPaperAccount, deserializePaperState, paperEquity,
  processPaperBar, serializePaperState,
} from '../lib/strategy/paper.ts';
import type { Candle } from '../lib/market-types.ts';
import type { StrategySignal } from '../lib/strategy/types.ts';

const start = Date.UTC(2026, 0, 1) / 1000;
function bar(index: number, open: number, high: number, low: number, close: number): Candle {
  return { time: start + index * 4 * 3600, open, high, low, close, volume: 10, closed: true };
}
const longSignal: StrategySignal = {
  index: 0, time: start, direction: 'long', entryReference: 100,
  stopLoss: 95, takeProfit: 115, atr: 2, reasons: ['breakout', 'volume'],
};

test('paper account fills pending signal at next bar open and logs reasons', () => {
  let state = createPaperAccount({ symbol: 'BTCUSDT', feeBps: 0, slippageBps: 0, riskFraction: 0.1 });
  let out = processPaperBar(state, bar(0, 100, 101, 99, 100), longSignal);
  state = out.state;
  assert.equal(state.position, null); // not filled on the signal bar
  out = processPaperBar(state, bar(1, 102, 103, 101, 102));
  state = out.state;
  assert.equal(state.position?.entryPrice, 102);
  assert.ok(out.events.some(e => e.includes('breakout')));
  out = processPaperBar(state, bar(2, 110, 116, 109, 115));
  state = out.state;
  assert.equal(state.position, null);
  assert.equal(state.trades.length, 1);
  assert.equal(state.trades[0].exitReason, 'take-profit');
  assert.ok(state.trades[0].pnl > 0);
  assert.deepEqual(state.trades[0].signalReasons, ['breakout', 'volume']);
  assert.ok(state.equityHistory.length === 3);
});

test('paper state persists to JSON and resumes; stale bars are ignored', () => {
  let state = createPaperAccount({ symbol: 'ETHUSDT' });
  state = processPaperBar(state, bar(0, 100, 101, 99, 100), longSignal).state;
  const restored = deserializePaperState(serializePaperState(state));
  assert.deepEqual(restored.pendingSignal, state.pendingSignal);
  const stale = processPaperBar(restored, bar(0, 100, 101, 99, 100));
  assert.equal(stale.events.length, 0);
  assert.equal(paperEquity(restored), restored.cash);
  assert.throws(() => deserializePaperState('{"version":2}'), RangeError);
});

test('paper stop loss charges fees and records drawdown', () => {
  let state = createPaperAccount({ symbol: 'SOLUSDT', feeBps: 10, slippageBps: 0, riskFraction: 0.1 });
  state = processPaperBar(state, bar(0, 100, 101, 99, 100), longSignal).state;
  state = processPaperBar(state, bar(1, 100, 101, 99, 100)).state;
  state = processPaperBar(state, bar(2, 96, 97, 94, 95)).state;
  assert.equal(state.trades[0].exitReason, 'stop');
  assert.ok(state.trades[0].fees > 0);
  assert.ok(state.trades[0].pnl < 0);
  assert.ok(state.equityHistory.at(-1)!.drawdown > 0);
});
