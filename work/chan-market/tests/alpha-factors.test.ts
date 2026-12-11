import assert from 'node:assert/strict';
import test from 'node:test';
import {
  benjaminiHochberg, blockBootstrap, pearson, spearman,
} from '../lib/alpha/stats.ts';
import { evaluateFactor, forwardReturns, type Hypothesis } from '../lib/alpha/evaluate.ts';
import {
  basisFactor, fundingExtremeFactor, leadLagFactor, orderflowFactor,
  volatilityStateFactor,
} from '../lib/alpha/factors.ts';
import type { Candle } from '../lib/market-types.ts';

function bars(closes: number[], start = 1_700_000_000, step = 4 * 3600): Candle[] {
  return closes.map((close, i) => ({
    time: start + i * step, open: close, high: close, low: close,
    close, volume: 1, closed: true,
  }));
}

test('spearman handles ties and monotone series', () => {
  assert.equal(spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1);
  assert.ok(Math.abs(spearman([1, 1, 2], [1, 2, 3]) - 0.866) < 0.01);
  assert.ok(pearson([1, 2, 3], [3, 2, 1]) === -1);
});

test('block bootstrap is deterministic and brackets the estimate', () => {
  const xs = Array.from({ length: 200 }, (_, i) => i % 17);
  const ys = xs.map((x, i) => x + (i % 5));
  const a = blockBootstrap(xs, ys, (p, q) => spearman(p, q));
  const b = blockBootstrap(xs, ys, (p, q) => spearman(p, q));
  assert.equal(a.ciLow, b.ciLow);
  assert.ok(a.ciLow <= a.estimate && a.estimate <= a.ciHigh);
  assert.ok(a.effectiveSampleSize <= 200);
});

test('benjamini-hochberg q-values are monotone in p', () => {
  const q = benjaminiHochberg([0.001, 0.02, 0.5]);
  assert.ok(q[0] <= q[1] && q[1] <= q[2]);
  assert.ok(q[2] <= 1);
});

test('forward returns never look past the series end', () => {
  const r = forwardReturns([100, 110, 121], 1);
  assert.ok(Math.abs((r[0] ?? 0) - Math.log(1.1)) < 1e-12);
  assert.equal(r[2], null);
});

const hypothesis: Hypothesis = {
  id: 'test', name: 'test', profitSource: 'x', counterparty: 'y',
  expectedDirection: 1, expectedHorizonsBars: [1], invalidation: 'z',
  dataSource: 'synthetic',
};

test('evaluateFactor finds a planted predictive factor', () => {
  const closes: number[] = [100];
  const values: (number | null)[] = [];
  let seed = 7;
  const rand = () => { seed = (seed * 16807) % 2147483647; return seed / 2147483647; };
  for (let i = 0; i < 600; i++) {
    const signal = rand() - 0.5;
    values.push(signal);
    closes.push(closes[i] * Math.exp(signal * 0.02 + (rand() - 0.5) * 0.002));
  }
  values.push(null);
  const ev = evaluateFactor(hypothesis, {
    factorId: 'test', symbol: 'BTCUSDT',
    times: closes.map((_, i) => i * 14400), values,
  }, closes, { horizonsBars: [1] });
  assert.ok(ev.horizons[0].rankIc > 0.5);
  assert.equal(ev.verdict, 'evidence');
});

test('evaluateFactor reports insufficient data honestly', () => {
  const closes = Array.from({ length: 50 }, (_, i) => 100 + i);
  const ev = evaluateFactor(hypothesis, {
    factorId: 'test', symbol: 'BTCUSDT',
    times: closes.map((_, i) => i * 14400),
    values: closes.map(() => 1),
  }, closes, { horizonsBars: [1] });
  assert.equal(ev.verdict, 'insufficient-data');
});

test('funding factor is causal around bar close', () => {
  const spot = bars(Array.from({ length: 60 }, () => 100));
  const funding = Array.from({ length: 120 }, (_, i) => ({
    time: spot[0].time + i * 8 * 3600, rate: i === 119 ? 0.01 : 0.0001,
  }));
  const factor = fundingExtremeFactor('BTCUSDT', spot, funding);
  // The extreme print is after the last bar close, so no value may spike.
  assert.ok(factor.values.every(v => v === null || Math.abs(v) < 3));
});

test('basis, orderflow, volatility and lead-lag factors align by time', () => {
  const spot = bars(Array.from({ length: 400 }, (_, i) => 100 + Math.sin(i / 9) * 3));
  const swap = spot.map(b => ({ ...b, close: b.close * 1.001 }));
  assert.ok(Math.abs((basisFactor('BTCUSDT', spot, swap).values[10] ?? 0) - 0.001) < 1e-9);

  const taker = spot.flatMap(b => [0, 1, 2, 3].map(h => ({
    time: b.time + h * 3600, sellVolume: 1, buyVolume: 3,
  })));
  assert.equal(orderflowFactor('BTCUSDT', spot, taker).values[5], 0.5);

  const vol = volatilityStateFactor('BTCUSDT', spot);
  assert.ok(vol.values.some(v => v !== null && v >= 0 && v <= 1));

  const leader = bars(spot.map(b => b.close * 2));
  const lag = leadLagFactor('ETHUSDT', spot, leader);
  assert.equal(lag.values[0], null);
  assert.ok(lag.values[10] !== null);
});
