import assert from 'node:assert/strict';
import test from 'node:test';
import type { Candle } from '../lib/market-types.ts';
import { runBacktest } from '../lib/strategy/backtest.ts';
import { generateEnsembleTrendSignals } from '../lib/strategy/ensemble.ts';
import { adxSeries, rollingPercentileRank } from '../lib/strategy/indicators.ts';
import {
  fetchFundingHistory, filterSignalsByPerpContext, lastAtOrBefore,
  parseFundingCsv, unzipFirstFile,
} from '../lib/strategy/perp.ts';
import {
  btcDirectionLookup, cappedSymbolRisk, combineEquityCurves, gateAltSignalsByBtc,
} from '../lib/strategy/portfolio.ts';
import { classifyRegimes, performanceByRegime } from '../lib/strategy/regime.ts';
import { generateTrendSignals } from '../lib/strategy/trend.ts';
import type { StrategySignal } from '../lib/strategy/types.ts';
import { nestedWalkForward, splitHoldout } from '../lib/strategy/validation.ts';

function candlesFromCloses(closes: number[], startTime = 1_700_000_000): Candle[] {
  return closes.map((close, i) => ({
    time: startTime + i * 14_400,
    open: i === 0 ? close : closes[i - 1],
    high: Math.max(close, i === 0 ? close : closes[i - 1]) * 1.002,
    low: Math.min(close, i === 0 ? close : closes[i - 1]) * 0.998,
    close,
    volume: 1000 + i,
    closed: true,
  }));
}

function trendingCandles(bars = 400): Candle[] {
  const closes: number[] = [];
  let price = 100;
  for (let i = 0; i < bars; i++) {
    price *= i < bars / 2 ? 1.004 : 0.996;
    closes.push(price);
  }
  return candlesFromCloses(closes);
}

function signal(index: number, direction: 'long' | 'short', time = 1_700_000_000 + index * 14_400): StrategySignal {
  return {
    index, time, direction, entryReference: 100,
    stopLoss: direction === 'long' ? 95 : 105,
    takeProfit: direction === 'long' ? 110 : 90,
    atr: 2, reasons: ['test'],
  };
}

test('ADX is causal and higher in a clean trend than in chop', () => {
  const trend = adxSeries(trendingCandles(300), 14);
  const chopCloses = Array.from({ length: 300 }, (_, i) => 100 + Math.sin(i / 3) * 0.5);
  const chop = adxSeries(candlesFromCloses(chopCloses), 14);
  const lastTrend = trend.filter(v => v != null).at(-1)!;
  const lastChop = chop.filter(v => v != null).at(-1)!;
  assert.ok(lastTrend > lastChop, `trend ADX ${lastTrend} should exceed chop ADX ${lastChop}`);
  assert.equal(trend[0], null);
});

test('rolling percentile rank needs a full causal window', () => {
  const ranks = rollingPercentileRank([1, 2, 3, 4, 100], 4);
  assert.deepEqual(ranks.slice(0, 3), [null, null, null]);
  assert.equal(ranks[3], 100);
  assert.equal(ranks[4], 100);
});

test('minAdx filter removes signals in weak-trend conditions', () => {
  const candles = trendingCandles(400);
  const unfiltered = generateTrendSignals(candles);
  const filtered = generateTrendSignals(candles, { minAdx: 60 });
  assert.ok(filtered.length <= unfiltered.length);
  assert.ok(generateTrendSignals(candles, { minAdx: 0 }).length === unfiltered.length);
});

test('ensemble votes across parameter sets and weights by agreement', () => {
  const candles = trendingCandles(500);
  const signals = generateEnsembleTrendSignals(candles);
  assert.ok(signals.length > 0);
  for (const s of signals) {
    assert.ok(s.weight !== undefined && s.weight > 0 && s.weight <= 1);
    assert.ok(s.reasons[0].includes('ensemble vote'));
  }
  const strict = generateEnsembleTrendSignals(candles, undefined, {}, { minVoteShare: 1 });
  assert.ok(strict.length <= signals.length);
});

test('backtest charges funding to longs and pays shorts when rate is positive', () => {
  const candles = candlesFromCloses(Array.from({ length: 30 }, () => 100));
  const funding = [{ time: candles[5].time, rate: 0.001 }];
  const longResult = runBacktest(candles, [signal(0, 'long')], {
    feeBps: 0, slippageBps: 0, fundingRates: funding, maxHoldingBars: 10,
  });
  assert.equal(longResult.tradeCount, 1);
  assert.ok(longResult.trades[0].fundingCost > 0);
  assert.ok(longResult.trades[0].pnl < 0);
  const shortResult = runBacktest(candles, [signal(0, 'short')], {
    feeBps: 0, slippageBps: 0, fundingRates: funding, maxHoldingBars: 10,
  });
  assert.ok(shortResult.trades[0].fundingCost < 0);
  assert.ok(shortResult.trades[0].pnl > 0);
});

test('signal weight scales risk taken', () => {
  const candles = candlesFromCloses(Array.from({ length: 30 }, (_, i) => 100 - i * 0.1));
  const full = runBacktest(candles, [signal(0, 'long')], { feeBps: 0, slippageBps: 0 });
  const half = runBacktest(candles, [{ ...signal(0, 'long'), weight: 0.5 }],
    { feeBps: 0, slippageBps: 0 });
  assert.ok(Math.abs(half.trades[0].quantity - full.trades[0].quantity / 2) < 1e-9);
});

test('perp filter drops crowded-funding signals and ignores missing data', () => {
  const signals = [signal(0, 'long'), signal(1, 'short')];
  const funding = [{ time: signals[0].time - 10, rate: 0.002 }];
  const kept = filterSignalsByPerpContext(signals, funding);
  assert.deepEqual(kept.map(s => s.direction), ['short']);
  assert.equal(filterSignalsByPerpContext(signals, []).length, 2);
  assert.equal(lastAtOrBefore(funding, signals[0].time - 20), null);
});

test('funding fetch falls back to OKX when Binance is unavailable', async () => {
  const fetchImpl = async (url: string) => {
    if (url.includes('binance')) return { ok: false, status: 451, json: async () => ({}) };
    return {
      ok: true, status: 200,
      json: async () => ({
        code: '0',
        data: [{ fundingTime: '1700000000000', fundingRate: '0.0001' }],
      }),
    };
  };
  const result = await fetchFundingHistory('BTCUSDT', 1_699_000_000, fetchImpl as never);
  assert.equal(result.source, 'okx-swap');
  assert.equal(result.points.length, 1);
  assert.ok(result.warnings.length > 0);
});

test('regime labels are causal and performance attributes by signal bar', () => {
  const candles = trendingCandles(600);
  const regimes = classifyRegimes(candles);
  assert.equal(regimes.length, candles.length);
  assert.ok(regimes.includes('bull'));
  const rows = performanceByRegime(regimes, []);
  assert.ok(rows.reduce((sum, r) => sum + r.bars, 0) === candles.length);
});

test('BTC gate keeps alt signals only when BTC trend agrees', () => {
  const btc = trendingCandles(400);
  const lookup = btcDirectionLookup(btc);
  const lateTime = btc.at(-1)!.time;
  const signals = [signal(0, 'long', lateTime), signal(1, 'short', lateTime)];
  const kept = gateAltSignalsByBtc('ETHUSDT', signals, lookup);
  assert.ok(kept.every(s => s.direction === lookup(lateTime)));
  assert.equal(gateAltSignalsByBtc('BTCUSDT', signals, lookup).length, 2);
});

test('portfolio risk cap splits total risk across correlated symbols', () => {
  const capped = cappedSymbolRisk(0.01, 3, {
    maxTotalRiskFraction: 0.015, maxSymbolRiskFraction: 0.01,
  });
  assert.ok(Math.abs(capped - 0.005) < 1e-12);
  const combined = combineEquityCurves([
    [{ time: 1, equity: 100 }, { time: 2, equity: 110 }],
    [{ time: 1, equity: 100 }, { time: 2, equity: 90 }],
  ]);
  assert.ok(Math.abs(combined[1].equity - 1) < 1e-12);
});

test('nested walk-forward chooses config on inner folds only', () => {
  const candles = trendingCandles(1200);
  const report = nestedWalkForward(candles, [
    { name: 'default', signals: generateTrendSignals(candles) },
    { name: 'ensemble', signals: generateEnsembleTrendSignals(candles) },
  ], {
    outerTrainBars: 600, outerTestBars: 200,
    innerTrainBars: 300, innerTestBars: 100,
    backtest: { feeBps: 5, slippageBps: 2, periodsPerYear: 365 * 6 },
  });
  assert.ok(report.folds.length >= 2);
  assert.equal(report.configOutOfSample.length, 2);
  for (const fold of report.folds) {
    assert.ok(['default', 'ensemble'].includes(fold.chosenConfig));
    assert.equal(fold.configResults.length, 2);
  }
});

test('holdout split reserves the final segment untouched', () => {
  const items = Array.from({ length: 100 }, (_, i) => i);
  const { development, holdout, holdoutStart } = splitHoldout(items, 0.15);
  assert.equal(holdoutStart, 85);
  assert.equal(development.length, 85);
  assert.deepEqual(holdout, items.slice(85));
});

test('funding archive CSV parses and stored zip extracts', async () => {
  const csv = 'calc_time,funding_interval_hours,last_funding_rate\n' +
    '1704067200000,8,0.00037409\n1704096000000,8,-0.0001\n';
  const points = parseFundingCsv(csv);
  assert.equal(points.length, 2);
  assert.equal(points[0].rate, 0.00037409);
  // Minimal stored-method zip with one file.
  const name = new TextEncoder().encode('a.csv');
  const data = new TextEncoder().encode(csv);
  const buffer = new ArrayBuffer(30 + name.length + data.length);
  const view = new DataView(buffer);
  view.setUint32(0, 0x04034b50, true);
  view.setUint16(8, 0, true);
  view.setUint32(18, data.length, true);
  view.setUint32(22, data.length, true);
  view.setUint16(26, name.length, true);
  new Uint8Array(buffer).set(name, 30);
  new Uint8Array(buffer).set(data, 30 + name.length);
  assert.equal(await unzipFirstFile(buffer), csv);
});

import {
  fetchOkxHistoryCandles, mergeFundingPoints, okxSpotInstId, okxSwapInstId, OKX_FEES,
} from '../lib/strategy/okx-data.ts';

test('OKX instrument ids and fee assumptions', () => {
  assert.equal(okxSpotInstId('BTCUSDT'), 'BTC-USDT');
  assert.equal(okxSwapInstId('SOLUSDT'), 'SOL-USDT-SWAP');
  assert.equal(OKX_FEES.swapTakerBps, 5);
  assert.equal(OKX_FEES.spotTakerBps, 10);
});

test('OKX history candles paginate backwards and keep closed bars only', async () => {
  const page = (start: number) => Array.from({ length: 100 }, (_, i) => {
    const ts = start - i * 14_400_000;
    return [String(ts), '100', '101', '99', '100.5', '10', '0', '0', '1'];
  });
  let calls = 0;
  const fetchImpl = async () => {
    calls++;
    const rows = calls === 1 ? page(1_700_000_000_000) : page(1_700_000_000_000 - 100 * 14_400_000);
    if (calls === 2) rows[0][8] = '0'; // unclosed bar must be dropped
    return { ok: true, status: 200, json: async () => ({ code: '0', data: rows }) };
  };
  const candles = await fetchOkxHistoryCandles('BTC-USDT', '4H', 150, fetchImpl as never);
  assert.equal(candles.length, 150);
  assert.ok(candles[0].time < candles.at(-1)!.time);
  assert.ok(candles.every(c => c.closed));
});

test('merged funding prefers OKX points on overlap', () => {
  const merged = mergeFundingPoints(
    [{ time: 100, rate: 0.001 }],
    [{ time: 100, rate: 0.002 }, { time: 50, rate: 0.003 }],
  );
  assert.deepEqual(merged, [
    { time: 50, rate: 0.003 },
    { time: 100, rate: 0.001 },
  ]);
});
