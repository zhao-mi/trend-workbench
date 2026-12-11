import test from 'node:test';
import assert from 'node:assert/strict';
import { parameterSensitivity, splitInOut, walkForwardTrend } from '../lib/strategy/validation.ts';
import type { Candle } from '../lib/market-types.ts';

const start = Date.UTC(2024, 0, 1) / 1000;
function series(count: number): Candle[] {
  const candles: Candle[] = [];
  let price = 100;
  for (let i = 0; i < count; i++) {
    const drift = Math.sin(i / 90) * 0.004 + 0.0006;
    const open = price;
    price = Math.max(5, price * (1 + drift + Math.sin(i / 7) * 0.003));
    candles.push({
      time: start + i * 4 * 3600, open,
      high: Math.max(open, price) * 1.004, low: Math.min(open, price) * 0.996,
      close: price, volume: 100 + (i % 13) * 10, closed: true,
    });
  }
  return candles;
}

test('splitInOut is chronological and validates the fraction', () => {
  const { inSample, outOfSample } = splitInOut([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.7);
  assert.deepEqual(inSample, [1, 2, 3, 4, 5, 6, 7]);
  assert.deepEqual(outOfSample, [8, 9, 10]);
  assert.throws(() => splitInOut([1], 1), RangeError);
});

test('walk-forward freezes train-chosen params and reports in/out separately', () => {
  const candles = series(1600);
  const grid = [
    { fastEmaPeriod: 10, slowEmaPeriod: 30, donchianPeriod: 15 },
    { fastEmaPeriod: 20, slowEmaPeriod: 50, donchianPeriod: 20 },
    { fastEmaPeriod: 30, slowEmaPeriod: 80, donchianPeriod: 30 },
  ];
  const report = walkForwardTrend(candles, grid, { trainBars: 600, testBars: 200 });
  assert.ok(report.folds.length >= 3);
  for (const fold of report.folds) {
    assert.equal(fold.testStart, fold.trainEnd);
    assert.ok(grid.some(g => JSON.stringify(g) === JSON.stringify(fold.chosenParams)));
    assert.ok(Number.isFinite(fold.inSample.totalReturn));
    assert.ok(Number.isFinite(fold.outOfSample.totalReturn));
  }
  assert.ok(Number.isFinite(report.outOfSampleReturn));
  assert.ok(Array.isArray(report.overfitWarnings));
});

test('walk-forward with insufficient data warns instead of fabricating results', () => {
  const report = walkForwardTrend(series(100), [{}], { trainBars: 600, testBars: 200 });
  assert.equal(report.folds.length, 0);
  assert.ok(report.overfitWarnings.length > 0);
  assert.throws(() => walkForwardTrend(series(100), [], { trainBars: 10, testBars: 10 }), RangeError);
});

test('parameter sensitivity perturbs core params and flags cliffs', () => {
  const rows = parameterSensitivity(series(1200), {});
  assert.equal(rows.length, 6);
  for (const row of rows) {
    assert.ok(row.lowValue < row.baseValue);
    assert.ok(row.highValue > row.baseValue);
    assert.equal(typeof row.cliff, 'boolean');
    assert.ok(Number.isFinite(row.low.totalReturn));
    assert.ok(Number.isFinite(row.high.totalReturn));
  }
});
