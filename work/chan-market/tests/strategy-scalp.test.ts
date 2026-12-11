import test from 'node:test';
import assert from 'node:assert/strict';
import { generateScalpSignals } from '../lib/strategy/scalp.ts';
import type { Candle } from '../lib/market-types.ts';

const start = Date.UTC(2026, 0, 1) / 1000;
function bar(index: number, close: number, volume = 10): Candle {
  return {
    time: start + index * 60, open: close, high: close + 1,
    low: close - 1, close, volume, closed: true,
  };
}
const base = (count: number) => Array.from({ length: count }, (_, i) => bar(i, 100));

test('scalp signal fires on breakout with volume expansion above VWAP', () => {
  const candles = [...base(40), bar(40, 105, 40)];
  const signals = generateScalpSignals(candles);
  assert.equal(signals.length, 1);
  assert.equal(signals[0].direction, 'long');
  assert.ok(signals[0].reasons.some(r => r.includes('volume')));
  assert.ok(signals[0].reasons.some(r => r.includes('VWAP')));
});

test('scalp signal requires volume expansion', () => {
  const candles = [...base(40), bar(40, 105, 10)];
  assert.equal(generateScalpSignals(candles).length, 0);
});

test('taker-buy share filter can veto a breakout', () => {
  const candles = [...base(40), bar(40, 105, 40)];
  const weakBuying = candles.map(() => 0.4);
  assert.equal(generateScalpSignals(candles, {}, weakBuying).length, 0);
  const strongBuying = candles.map(() => 0.7);
  const signals = generateScalpSignals(candles, {}, strongBuying);
  assert.equal(signals.length, 1);
  assert.ok(signals[0].reasons.some(r => r.includes('taker-buy')));
  assert.throws(() => generateScalpSignals(candles, {}, [0.5]), RangeError);
});

test('scalp short breakout mirrors the long logic', () => {
  const candles = [...base(40), bar(40, 95, 40)];
  const signals = generateScalpSignals(candles);
  assert.equal(signals.length, 1);
  assert.equal(signals[0].direction, 'short');
  assert.ok(signals[0].stopLoss > signals[0].entryReference);
  assert.equal(generateScalpSignals(candles, { allowShort: false }).length, 0);
});
