import assert from 'node:assert/strict';
import test from 'node:test';
import type { Candle } from '../lib/market-types.ts';
import { runBacktest } from '../lib/strategy/backtest.ts';
import {
  emaSlopeSeries, sameTimeVolumeMean, sessionVwapSeries,
} from '../lib/strategy/indicators.ts';
import { runPortfolioBacktest } from '../lib/strategy/portfolio-backtest.ts';
import {
  allocateRisk, effectiveRisk, riskScaleForState,
} from '../lib/strategy/portfolio-risk.ts';
import {
  blendEquityCurves, equityReturnCorrelation,
} from '../lib/strategy/portfolio.ts';
import { generateScalpSignals } from '../lib/strategy/scalp.ts';
import { generateTrendSignals } from '../lib/strategy/trend.ts';
import type { StrategySignal } from '../lib/strategy/types.ts';
import {
  probabilityOfBacktestOverfitting, probabilisticSharpeRatio, summarise,
} from '../lib/strategy/validation.ts';

const T0 = Date.UTC(2026, 0, 1) / 1000;
function candlesFromCloses(closes: number[], stepSeconds = 14_400): Candle[] {
  return closes.map((close, i) => ({
    time: T0 + i * stepSeconds,
    open: i === 0 ? close : closes[i - 1],
    high: Math.max(close, i === 0 ? close : closes[i - 1]) * 1.002,
    low: Math.min(close, i === 0 ? close : closes[i - 1]) * 0.998,
    close, volume: 1000, closed: true,
  }));
}
function trendingCandles(bars = 500): Candle[] {
  const closes: number[] = [];
  let price = 100;
  for (let i = 0; i < bars; i++) {
    price *= i < bars / 2 ? 1.004 : 0.996;
    closes.push(price);
  }
  return candlesFromCloses(closes);
}
function signal(index: number, direction: 'long' | 'short'): StrategySignal {
  return {
    index, time: T0 + index * 14_400, direction, entryReference: 100,
    stopLoss: direction === 'long' ? 95 : 105,
    takeProfit: direction === 'long' ? 110 : 90,
    atr: 2, reasons: ['test'],
  };
}

test('EMA slope sign follows trend and is near zero when flat', () => {
  const rising = emaSlopeSeries(Array.from({ length: 100 }, (_, i) => 100 + i), 20, 5);
  assert.ok(rising.at(-1)! > 0);
  const flat = emaSlopeSeries(Array.from({ length: 100 }, () => 100), 20, 5);
  assert.ok(Math.abs(flat.at(-1)!) < 1e-9);
  assert.equal(rising[10], null);
});

test('session VWAP resets each UTC day; same-time volume uses prior days only', () => {
  const bars: Candle[] = [];
  for (let day = 0; day < 8; day++) {
    for (let slot = 0; slot < 4; slot++) {
      bars.push({
        time: T0 + day * 86_400 + slot * 3600,
        open: 100 + day, high: 101 + day, low: 99 + day, close: 100 + day,
        volume: slot === 0 ? 5000 : 100, closed: true,
      });
    }
  }
  const vwap = sessionVwapSeries(bars);
  // First bar of day 2: VWAP equals that bar's typical price, not a blend.
  assert.ok(Math.abs(vwap[8]! - 102) < 1e-9);
  const baseline = sameTimeVolumeMean(bars, 14, 5);
  const day7Slot0 = baseline[7 * 4];
  assert.ok(day7Slot0 !== null && Math.abs(day7Slot0 - 5000) < 1e-9);
  assert.equal(baseline[0], null);
});

test('trend quality filters only remove signals', () => {
  const candles = trendingCandles();
  const base = generateTrendSignals(candles, { minAdx: 20, maxVolatilityPercentile: 90 });
  const slope = generateTrendSignals(candles, {
    minAdx: 20, maxVolatilityPercentile: 90, requireEmaSlopeAlignment: true,
  });
  assert.ok(slope.length <= base.length);
  const breakout = generateTrendSignals(candles, {
    minAdx: 20, maxVolatilityPercentile: 90, minBreakoutAtr: 0.5,
  });
  assert.ok(breakout.length <= base.length);
  assert.throws(
    () => generateTrendSignals(candles, { minBreakoutAtr: -1 }), RangeError);
});

test('scalp ablation toggles: breakout-only fires where full conditions do not', () => {
  const bars: Candle[] = Array.from({ length: 60 }, (_, i) => ({
    time: T0 + i * 300, open: 100, high: 100.5, low: 99.5, close: 100,
    volume: 100, closed: true,
  }));
  // Breakout bar with ordinary volume.
  bars.push({
    time: T0 + 60 * 300, open: 100, high: 102, low: 100, close: 101.5,
    volume: 100, closed: true,
  });
  const breakoutOnly = generateScalpSignals(bars, { requireVwap: false, requireVolume: false });
  assert.equal(breakoutOnly.length, 1);
  const withVolume = generateScalpSignals(bars, { requireVwap: false, requireVolume: true });
  assert.equal(withVolume.length, 0);
  const session = generateScalpSignals(bars, { vwapMode: 'session', requireVolume: false });
  assert.ok(session.length <= breakoutOnly.length);
});

test('partial take-profit closes half and lets the runner trail', () => {
  const closes = [100, 100, 104, 108, 112, 116, 120, 118, 114, 110, 106, 102];
  const candles = candlesFromCloses(closes);
  const result = runBacktest(candles, [signal(0, 'long')], {
    feeBps: 0, slippageBps: 0,
    partialTakeProfitFraction: 0.5, trailingStopAtrMultiple: 2,
  });
  assert.equal(result.tradeCount, 1);
  assert.ok(result.trades[0].partialPnl !== undefined && result.trades[0].partialPnl > 0);
  assert.throws(
    () => runBacktest(candles, [signal(0, 'long')], { partialTakeProfitFraction: 0.5 }),
    RangeError);
});

test('ignoreTakeProfit lets a trailing exit run past the fixed target', () => {
  const closes = [100, 100, 104, 108, 112, 120, 130, 128, 124, 118, 112];
  const candles = candlesFromCloses(closes);
  const fixed = runBacktest(candles, [signal(0, 'long')], { feeBps: 0, slippageBps: 0 });
  const trailing = runBacktest(candles, [signal(0, 'long')], {
    feeBps: 0, slippageBps: 0, ignoreTakeProfit: true, trailingStopAtrMultiple: 2,
  });
  assert.equal(fixed.trades[0].exitReason, 'take-profit');
  assert.ok(trailing.trades[0].exitPrice > fixed.trades[0].exitPrice);
});

test('risk budget caps bind in order and loss streak de-risks', () => {
  const open = [
    { symbol: 'BTCUSDT', direction: 'long' as const, riskFraction: 0.005 },
    { symbol: 'ETHUSDT', direction: 'long' as const, riskFraction: 0.005 },
  ];
  const state = { consecutiveLosses: 0, drawdown: 0 };
  // Direction cap 1.0% already consumed by two longs.
  const third = allocateRisk(
    { symbol: 'SOLUSDT', direction: 'long', requestedRiskFraction: 0.005 }, open, state);
  assert.equal(third.grantedRiskFraction, 0);
  assert.equal(third.boundBy, 'direction');
  // A short still fits portfolio (1.5%) and symbol caps.
  const short = allocateRisk(
    { symbol: 'SOLUSDT', direction: 'short', requestedRiskFraction: 0.005 }, open, state);
  assert.ok(short.grantedRiskFraction > 0 && short.grantedRiskFraction <= 0.005);
  // Loss streak halves the request.
  const streak = allocateRisk(
    { symbol: 'SOLUSDT', direction: 'short', requestedRiskFraction: 0.005 }, [],
    { consecutiveLosses: 3, drawdown: 0 });
  assert.ok(Math.abs(streak.grantedRiskFraction - 0.0025) < 1e-12);
  assert.equal(streak.boundBy, 'loss-streak');
  // Drawdown pause with hysteresis.
  assert.equal(riskScaleForState({ consecutiveLosses: 0, drawdown: 0.11 }).paused, true);
  assert.equal(riskScaleForState({ consecutiveLosses: 0, drawdown: 0.07 }, true).paused, true);
  assert.equal(riskScaleForState({ consecutiveLosses: 0, drawdown: 0.04 }, true).paused, false);
  // Correlation haircut shrinks the portfolio cap.
  const correlated = allocateRisk(
    { symbol: 'SOLUSDT', direction: 'short', requestedRiskFraction: 0.005 }, open,
    { consecutiveLosses: 0, drawdown: 0, averageCorrelation: 0.9 });
  assert.ok(correlated.grantedRiskFraction < short.grantedRiskFraction);
  assert.ok(effectiveRisk([0.01, 0.01], 1) > effectiveRisk([0.01, 0.01], 0));
});

test('portfolio backtest shares one budget across symbols', () => {
  const candles = trendingCandles(300);
  const series = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'].map(symbol => ({
    symbol, strategy: 'trend', candles,
    signals: generateTrendSignals(candles),
  }));
  const capped = runPortfolioBacktest(series, { riskFraction: 0.005 });
  const uncapped = runPortfolioBacktest(series, { riskFraction: 0.005, riskBudget: null });
  assert.ok(capped.maxConcurrentRisk <= 0.015 + 1e-9,
    `concurrent risk ${capped.maxConcurrentRisk}`);
  assert.ok(uncapped.maxConcurrentRisk >= capped.maxConcurrentRisk);
  assert.ok(capped.tradeCount > 0);
});

test('validation metrics: expectancy, sortino, calmar, PSR, PBO', () => {
  const candles = trendingCandles(400);
  const result = runBacktest(candles, generateTrendSignals(candles));
  const summary = summarise(result);
  assert.ok(Number.isFinite(summary.expectancy));
  assert.ok(Number.isFinite(summary.sortino));
  assert.ok(summary.psr >= 0 && summary.psr <= 1);
  const strong = probabilisticSharpeRatio(
    Array.from({ length: 200 }, (_, i) => 0.002 + Math.sin(i) * 0.001));
  assert.ok(strong > 0.9);
  // Config 0 always best in and out of sample: PBO should be 0.
  const dominant = Array.from({ length: 8 }, () => [0.05, 0.01, -0.02]);
  assert.equal(probabilityOfBacktestOverfitting(dominant).pbo, 0);
  // Winner alternates by fold parity: selection is noise, PBO high.
  const noise = Array.from({ length: 8 }, (_, fold) =>
    fold % 2 === 0 ? [0.05, -0.05] : [-0.05, 0.05]);
  assert.ok(probabilityOfBacktestOverfitting(noise).pbo >= 0.4);
});

test('equity correlation and blending behave', () => {
  const curve = (multiplier: number) => Array.from({ length: 50 }, (_, i) => ({
    time: T0 + i * 14_400,
    equity: 100 * (1 + multiplier * Math.sin(i / 3) * 0.01 + i * 0.0005),
  }));
  assert.ok(equityReturnCorrelation(curve(1), curve(1))! > 0.99);
  assert.ok(equityReturnCorrelation(curve(1), curve(-1))! < 0);
  assert.equal(blendEquityCurves([curve(1), curve(-1)], [1, 1]).length, 50);
});
