import test from 'node:test';
import assert from 'node:assert/strict';
import { emaSeries } from '../lib/strategy/indicators.ts';
import { generateTrendSignals } from '../lib/strategy/trend.ts';
import type { Candle } from '../lib/market-types.ts';

const start = Date.UTC(2026, 0, 1) / 1000;
function bar(index: number, close: number, volume = 10): Candle {
  return {
    time: start + index * 3600, open: close, high: close + 1,
    low: close - 1, close, volume, closed: true,
  };
}
const flat = (count: number, price = 100) => Array.from({ length: count }, (_, i) => bar(i, price));

test('EMA is causal: appending future bars never changes earlier values', () => {
  const values = Array.from({ length: 40 }, (_, i) => 100 + i);
  const before = emaSeries(values, 10);
  const after = emaSeries([...values, 500, 1], 10);
  assert.deepEqual(after.slice(0, values.length), before);
});

test('trend strategy fires long on Donchian breakout with EMA agreement', () => {
  const candles = [...flat(60), bar(60, 110)];
  const signals = generateTrendSignals(candles);
  assert.equal(signals.length, 1);
  assert.equal(signals[0].direction, 'long');
  assert.equal(signals[0].index, 60);
  assert.ok(signals[0].stopLoss < signals[0].entryReference);
  assert.ok(signals[0].takeProfit > signals[0].entryReference);
  assert.ok(signals[0].reasons.length >= 3);
});

test('trend strategy stays silent in a flat market and on unclosed bars', () => {
  assert.equal(generateTrendSignals(flat(80)).length, 0);
  const unclosed = [...flat(60), { ...bar(60, 110), closed: false }];
  assert.equal(generateTrendSignals(unclosed).length, 0);
  assert.equal(generateTrendSignals([]).length, 0);
});

test('higher timeframe filter blocks counter-trend breakouts', () => {
  const candles = [...flat(60), bar(60, 110)];
  const higherDown = Array.from({ length: 80 }, (_, i) => bar(i, 200 - i));
  assert.equal(generateTrendSignals(candles, {}, higherDown).length, 0);
  const higherUp = Array.from({ length: 80 }, (_, i) => bar(i, 50 + i));
  assert.equal(generateTrendSignals(candles, {}, higherUp).length, 1);
});

test('trend params are validated', () => {
  assert.throws(() => generateTrendSignals(flat(10), { fastEmaPeriod: 50, slowEmaPeriod: 20 }), RangeError);
  assert.throws(() => generateTrendSignals(flat(10), { atrStopMultiple: 0 }), RangeError);
});
