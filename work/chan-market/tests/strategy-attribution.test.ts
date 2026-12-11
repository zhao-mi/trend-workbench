import test from 'node:test';
import assert from 'node:assert/strict';
import {
  clusterBootstrapMean, effectiveSampleSize, horizonReturns,
  mfeJointDistribution, summariseDistribution, tradeExcursions,
  type TradeExcursion,
} from '../lib/strategy/attribution.ts';
import type { BacktestTrade } from '../lib/strategy/backtest.ts';
import type { StrategySignal } from '../lib/strategy/types.ts';
import type { Candle } from '../lib/market-types.ts';

const start = Date.UTC(2026, 0, 1) / 1000;
function bar(index: number, open: number, high: number, low: number, close: number): Candle {
  return { time: start + index * 14_400, open, high, low, close, volume: 10, closed: true };
}

test('distribution summary reports quantiles in R units', () => {
  const summary = summariseDistribution([0, 1, 2, 3, 4]);
  assert.equal(summary.count, 5);
  assert.equal(summary.mean, 2);
  assert.equal(summary.median, 2);
  assert.ok(Math.abs(summary.p10 - 0.4) < 1e-9);
  assert.ok(Math.abs(summary.p90 - 3.6) < 1e-9);
  assert.equal(summariseDistribution([]).count, 0);
});

test('trade excursions express MFE/MAE/final in initial-risk R', () => {
  const candles = [
    bar(0, 100, 101, 99, 100),
    bar(1, 100, 106, 98, 104), // entry bar: +6 favourable, -2 adverse
    bar(2, 104, 105, 95, 96),  // exit bar
  ];
  const signal: StrategySignal = {
    index: 0, time: candles[0].time, direction: 'long',
    entryReference: 100, stopLoss: 96, takeProfit: 108, atr: 2, reasons: [],
  };
  const trade: BacktestTrade = {
    direction: 'long', signalIndex: 0, entryIndex: 1, entryTime: candles[1].time,
    entryPrice: 100, exitIndex: 2, exitTime: candles[2].time, exitPrice: 96,
    quantity: 2, fees: 0, fundingCost: 0, pnl: -8, exitReason: 'stop',
  };
  const rows = tradeExcursions('BTCUSDT', candles, [trade], new Map([[0, signal]]));
  assert.equal(rows.length, 1);
  // Risk distance = 4, so MFE 6/4 = 1.5R, MAE -5/4 = -1.25R, final -8/(2*4) = -1R.
  assert.equal(rows[0].mfeR, 1.5);
  assert.equal(rows[0].maeR, -1.25);
  assert.equal(rows[0].finalR, -1);
  assert.equal(rows[0].mfePct, 6);
});

test('horizon returns use next-open entry and exclude segment-crossing signals', () => {
  const candles = Array.from({ length: 12 }, (_, i) =>
    bar(i, 100 + i, 101 + i, 99 + i, 100 + i));
  const signal: StrategySignal = {
    index: 2, time: candles[2].time, direction: 'long',
    entryReference: 102, stopLoss: 98, takeProfit: 110, atr: 2, reasons: [],
  };
  const late: StrategySignal = { ...signal, index: 10, time: candles[10].time };
  const stats = horizonReturns(candles, [signal, late], [1, 4], 0, 12,
    (s, entry) => Math.abs(entry - s.stopLoss));
  // Horizon 1: entry open bar3 = 103, close bar3 = 103 -> 0.
  assert.equal(stats[0].count, 2);
  assert.equal(stats[0].meanPct, 0);
  // Horizon 4: late signal crosses the segment end and is excluded;
  // entry 103, close bar6 = 106 -> +3/103, R distance |103-98| = 5 -> 0.6R.
  assert.equal(stats[1].count, 1);
  assert.ok(Math.abs(stats[1].meanR - 0.6) < 1e-9);
  assert.equal(stats[1].hitRate, 1);
  assert.ok(stats[1].baselineCount > 0);
});

test('MFE joint distribution separates no-follow-through from give-back', () => {
  const row = (mfeR: number, finalR: number): TradeExcursion => ({
    symbol: 'BTCUSDT', direction: 'long', signalIndex: 0, entryTime: start,
    exitReason: 'stop', mfeR, maeR: -1, finalR, mfePct: mfeR,
  });
  const buckets = mfeJointDistribution([
    row(0.2, -1), row(0.4, -1), row(1.5, -0.8), row(3, 2), row(5, 2),
  ]);
  assert.equal(buckets[0].trades, 2);
  assert.equal(buckets[0].winRate, 0);
  assert.equal(buckets[2].trades, 1);
  assert.equal(buckets[2].meanFinalR, -0.8);
  assert.equal(buckets[4].trades, 1);
  assert.equal(buckets[4].winRate, 1);
});

test('cluster bootstrap is reproducible and wider than iid under co-movement', () => {
  // Four weeks, each week all three symbols move together.
  const clusters = [[1, 1, 1], [-1, -1, -1], [2, 2, 2], [-2, -2, -2]];
  const values = clusters.flat();
  const first = clusterBootstrapMean(clusters, 2000, 7);
  const second = clusterBootstrapMean(clusters, 2000, 7);
  assert.deepEqual(first, second);
  assert.equal(first.mean, 0);
  const ess = effectiveSampleSize(values, clusters, 2000, 7);
  assert.equal(ess.nominal, 12);
  assert.ok(ess.cluster.standardError > ess.iid.standardError);
  assert.ok(ess.effective < ess.nominal);
});
