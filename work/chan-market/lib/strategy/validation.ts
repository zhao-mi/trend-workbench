import type { Candle } from '../market-types.ts';
import { runBacktest, type BacktestParams, type BacktestResult } from './backtest.ts';
import { generateTrendSignals, type TrendStrategyParams } from './trend.ts';
import { assertCandles, assertPeriod } from './types.ts';

export interface MetricsSummary {
  totalReturn: number;
  maxDrawdown: number;
  sharpe: number;
  winRate: number;
  profitFactor: number;
  tradeCount: number;
}

export function summarise(result: BacktestResult): MetricsSummary {
  return {
    totalReturn: result.totalReturn, maxDrawdown: result.maxDrawdown,
    sharpe: result.sharpe, winRate: result.winRate,
    profitFactor: result.profitFactor, tradeCount: result.tradeCount,
  };
}

/** Chronological in-sample / out-of-sample split. Never shuffle time series. */
export function splitInOut<T>(items: readonly T[], inSampleFraction = 0.7): { inSample: T[]; outOfSample: T[] } {
  if (!(inSampleFraction > 0 && inSampleFraction < 1)) {
    throw new RangeError('inSampleFraction must be in (0, 1)');
  }
  const cut = Math.floor(items.length * inSampleFraction);
  return { inSample: items.slice(0, cut), outOfSample: items.slice(cut) };
}

export interface WalkForwardOptions {
  trainBars: number;
  testBars: number;
  /** Advance per fold; defaults to testBars (non-overlapping tests). */
  stepBars?: number;
  /** Bars of history before each test window used only for indicator warmup. */
  warmupBars?: number;
  backtest?: BacktestParams;
  /** Folds whose best training run has fewer trades are flagged, not trusted. */
  minTrainTrades?: number;
}

export interface WalkForwardFold {
  fold: number;
  trainStart: number;
  trainEnd: number; // exclusive
  testStart: number;
  testEnd: number;  // exclusive
  chosenParams: TrendStrategyParams;
  inSample: MetricsSummary;
  outOfSample: MetricsSummary;
}

export interface WalkForwardReport {
  folds: WalkForwardFold[];
  /** Compounded out-of-sample return across folds. */
  outOfSampleReturn: number;
  outOfSampleTrades: number;
  outOfSampleWinRate: number;
  worstFoldDrawdown: number;
  meanInSampleReturn: number;
  meanOutOfSampleReturn: number;
  /** Human-readable overfitting risk signals; empty means none detected. */
  overfitWarnings: string[];
}

function evaluateWindow(
  candles: readonly Candle[], from: number, to: number,
  params: TrendStrategyParams, backtest: BacktestParams, warmupBars: number,
): BacktestResult {
  const warmupStart = Math.max(0, from - warmupBars);
  const context = candles.slice(warmupStart, to);
  const signals = generateTrendSignals(context, params)
    .filter(s => warmupStart + s.index >= from)
    .map(s => ({ ...s, index: warmupStart + s.index - from }));
  return runBacktest(candles.slice(from, to), signals, backtest);
}

/** Walk-forward validation: parameters are selected on each training window
 * only, frozen, then evaluated once on the following test window. Reporting
 * full-sample performance after full-sample tuning is explicitly not done. */
export function walkForwardTrend(
  candles: readonly Candle[],
  paramGrid: readonly TrendStrategyParams[],
  options: WalkForwardOptions,
): WalkForwardReport {
  assertCandles(candles);
  assertPeriod('trainBars', options.trainBars);
  assertPeriod('testBars', options.testBars);
  const stepBars = options.stepBars ?? options.testBars;
  assertPeriod('stepBars', stepBars);
  const warmupBars = options.warmupBars ?? 120;
  if (!Number.isInteger(warmupBars) || warmupBars < 0) throw new RangeError('warmupBars must be >= 0');
  if (paramGrid.length === 0) throw new RangeError('paramGrid must not be empty');
  const backtest = options.backtest ?? {};
  const minTrainTrades = options.minTrainTrades ?? 5;

  const folds: WalkForwardFold[] = [];
  for (let trainStart = 0, fold = 0;
    trainStart + options.trainBars + options.testBars <= candles.length;
    trainStart += stepBars, fold++) {
    const trainEnd = trainStart + options.trainBars;
    const testEnd = trainEnd + options.testBars;
    let best: { params: TrendStrategyParams; result: BacktestResult } | null = null;
    for (const params of paramGrid) {
      const result = evaluateWindow(candles, trainStart, trainEnd, params, backtest, warmupBars);
      // Prefer Sharpe among runs with enough trades; fall back to any run.
      const score = result.tradeCount >= minTrainTrades ? result.sharpe : result.sharpe - 100;
      const bestScore = best
        ? (best.result.tradeCount >= minTrainTrades ? best.result.sharpe : best.result.sharpe - 100)
        : -Infinity;
      if (!best || score > bestScore) best = { params, result };
    }
    const out = evaluateWindow(candles, trainEnd, testEnd, best!.params, backtest, warmupBars);
    folds.push({
      fold, trainStart, trainEnd, testStart: trainEnd, testEnd,
      chosenParams: best!.params,
      inSample: summarise(best!.result),
      outOfSample: summarise(out),
    });
  }

  const compounded = folds.reduce((acc, f) => acc * (1 + f.outOfSample.totalReturn), 1) - 1;
  const trades = folds.reduce((acc, f) => acc + f.outOfSample.tradeCount, 0);
  const wins = folds.reduce((acc, f) => acc + f.outOfSample.winRate * f.outOfSample.tradeCount, 0);
  const meanIn = folds.length ? folds.reduce((a, f) => a + f.inSample.totalReturn, 0) / folds.length : 0;
  const meanOut = folds.length ? folds.reduce((a, f) => a + f.outOfSample.totalReturn, 0) / folds.length : 0;

  const warnings: string[] = [];
  if (folds.length === 0) warnings.push('数据不足以构成任何 walk-forward 折，结果不可用');
  if (meanIn > 0 && meanOut < meanIn * 0.5) {
    warnings.push(`样本外平均收益（${(meanOut * 100).toFixed(2)}%）较样本内（${(meanIn * 100).toFixed(2)}%）衰减超过一半，疑似过拟合`);
  }
  if (folds.length > 0 && trades < 10) warnings.push(`样本外总交易次数仅 ${trades} 次，统计显著性不足`);
  if (folds.some(f => f.inSample.tradeCount < minTrainTrades)) {
    warnings.push('部分折的训练窗交易次数过少，参数选择不可靠');
  }
  const chosenKeys = new Set(folds.map(f => JSON.stringify(f.chosenParams)));
  if (folds.length >= 3 && chosenKeys.size === folds.length) {
    warnings.push('每折选出的参数都不同，参数稳定性差，可能存在参数孤岛');
  }

  return {
    folds,
    outOfSampleReturn: folds.length ? compounded : 0,
    outOfSampleTrades: trades,
    outOfSampleWinRate: trades ? wins / trades : 0,
    worstFoldDrawdown: folds.reduce((a, f) => Math.max(a, f.outOfSample.maxDrawdown), 0),
    meanInSampleReturn: meanIn,
    meanOutOfSampleReturn: meanOut,
    overfitWarnings: warnings,
  };
}

export interface SensitivityRow {
  parameter: string;
  baseValue: number;
  lowValue: number;
  highValue: number;
  base: MetricsSummary;
  low: MetricsSummary;
  high: MetricsSummary;
  /** True when a ±perturbation collapses return (sign flip or >50% decay). */
  cliff: boolean;
}

const SENSITIVITY_KEYS = [
  'fastEmaPeriod', 'slowEmaPeriod', 'donchianPeriod', 'atrPeriod',
  'atrStopMultiple', 'targetRMultiple',
] as const;

/** Perturb each core parameter ±`perturbation` (default 20%) around the base
 * and re-run the backtest on the same window. A healthy strategy degrades
 * gradually; a cliff suggests the base point is an overfit island. Note this
 * is an in-sample diagnostic — pair it with walk-forward results. */
export function parameterSensitivity(
  candles: readonly Candle[],
  baseParams: TrendStrategyParams,
  backtest: BacktestParams = {},
  perturbation = 0.2,
): SensitivityRow[] {
  assertCandles(candles);
  if (!(perturbation > 0 && perturbation < 1)) throw new RangeError('perturbation must be in (0, 1)');
  const defaults: Record<string, number> = {
    fastEmaPeriod: 20, slowEmaPeriod: 50, donchianPeriod: 20, atrPeriod: 14,
    atrStopMultiple: 2, targetRMultiple: 2,
  };
  const run = (params: TrendStrategyParams) =>
    summarise(runBacktest(candles, generateTrendSignals(candles, params), backtest));
  const base = run(baseParams);
  const rows: SensitivityRow[] = [];
  for (const key of SENSITIVITY_KEYS) {
    const baseValue = (baseParams[key] as number | undefined) ?? defaults[key];
    const isPeriod = key.endsWith('Period');
    const adjust = (factor: number) => {
      const raw = baseValue * factor;
      return isPeriod ? Math.max(2, Math.round(raw)) : raw;
    };
    const lowValue = adjust(1 - perturbation);
    const highValue = adjust(1 + perturbation);
    const low = run({ ...baseParams, [key]: lowValue });
    const high = run({ ...baseParams, [key]: highValue });
    const collapsed = (m: MetricsSummary) =>
      (base.totalReturn > 0 && (m.totalReturn <= 0 || m.totalReturn < base.totalReturn * 0.5)) ||
      (base.totalReturn <= 0 && m.totalReturn < base.totalReturn * 1.5 - 0.05);
    rows.push({
      parameter: key, baseValue, lowValue, highValue, base, low, high,
      cliff: collapsed(low) || collapsed(high),
    });
  }
  return rows;
}

import type { StrategySignal } from './types.ts';

/** A named, fixed strategy configuration with precomputed causal signals.
 * Signals must be generated from the full series (indicators are causal, so
 * a signal at bar i never uses bars after i); windows only slice them. */
export interface SignalConfig {
  name: string;
  signals: readonly StrategySignal[];
}

export interface NestedWalkForwardOptions {
  outerTrainBars: number;
  outerTestBars: number;
  innerTrainBars: number;
  innerTestBars: number;
  backtest?: BacktestParams;
}

export interface ConfigFoldResult {
  name: string;
  outOfSample: MetricsSummary;
}

export interface NestedFold {
  fold: number;
  trainStart: number;
  trainEnd: number;
  testStart: number;
  testEnd: number;
  /** Config chosen by inner walk-forward on the outer training window only. */
  chosenConfig: string;
  innerScores: { name: string; meanOutOfSampleReturn: number; trades: number }[];
  /** Every fixed config evaluated on the outer test window (ablation). */
  configResults: ConfigFoldResult[];
}

export interface NestedWalkForwardReport {
  folds: NestedFold[];
  /** Outer-test performance of the inner-chosen config per fold. */
  chosenOutOfSampleReturn: number;
  chosenTrades: number;
  /** Outer-test compounded return per fixed config (ablation comparison). */
  configOutOfSample: { name: string; compoundedReturn: number; trades: number; winRate: number; worstFoldDrawdown: number }[];
}

export function evaluateSignalWindow(
  candles: readonly Candle[],
  signals: readonly StrategySignal[],
  from: number,
  to: number,
  backtest: BacktestParams = {},
): BacktestResult {
  const windowSignals = signals
    .filter(s => s.index >= from && s.index < to)
    .map(s => ({ ...s, index: s.index - from }));
  return runBacktest(candles.slice(from, to), windowSignals, backtest);
}

/** Nested walk-forward: the inner loop selects among configurations using
 * only the outer training window; the outer test window is then evaluated
 * once with the frozen choice. Fixed-config outer results are also returned
 * for ablation, but selecting the final config from them is a research
 * decision that must still face the untouched holdout. */
export function nestedWalkForward(
  candles: readonly Candle[],
  configs: readonly SignalConfig[],
  options: NestedWalkForwardOptions,
): NestedWalkForwardReport {
  assertCandles(candles);
  if (configs.length === 0) throw new RangeError('configs must not be empty');
  for (const key of ['outerTrainBars', 'outerTestBars', 'innerTrainBars', 'innerTestBars'] as const) {
    assertPeriod(key, options[key]);
  }
  const backtest = options.backtest ?? {};
  const folds: NestedFold[] = [];
  for (let trainStart = 0, fold = 0;
    trainStart + options.outerTrainBars + options.outerTestBars <= candles.length;
    trainStart += options.outerTestBars, fold++) {
    const trainEnd = trainStart + options.outerTrainBars;
    const testEnd = trainEnd + options.outerTestBars;
    // Inner walk-forward inside [trainStart, trainEnd).
    const innerScores = configs.map(config => {
      const returns: number[] = [];
      let trades = 0;
      for (let innerStart = trainStart;
        innerStart + options.innerTrainBars + options.innerTestBars <= trainEnd;
        innerStart += options.innerTestBars) {
        const testFrom = innerStart + options.innerTrainBars;
        const result = evaluateSignalWindow(
          candles, config.signals, testFrom, testFrom + options.innerTestBars, backtest,
        );
        returns.push(result.totalReturn);
        trades += result.tradeCount;
      }
      return {
        name: config.name,
        meanOutOfSampleReturn: returns.length
          ? returns.reduce((a, b) => a + b, 0) / returns.length : -Infinity,
        trades,
      };
    });
    const chosen = [...innerScores].sort(
      (a, b) => b.meanOutOfSampleReturn - a.meanOutOfSampleReturn,
    )[0];
    const configResults = configs.map(config => ({
      name: config.name,
      outOfSample: summarise(evaluateSignalWindow(
        candles, config.signals, trainEnd, testEnd, backtest,
      )),
    }));
    folds.push({
      fold, trainStart, trainEnd, testStart: trainEnd, testEnd,
      chosenConfig: chosen.name, innerScores, configResults,
    });
  }
  const chosenResults = folds.map(f =>
    f.configResults.find(r => r.name === f.chosenConfig)!.outOfSample);
  return {
    folds,
    chosenOutOfSampleReturn: chosenResults.reduce(
      (acc, m) => acc * (1 + m.totalReturn), 1) - 1,
    chosenTrades: chosenResults.reduce((acc, m) => acc + m.tradeCount, 0),
    configOutOfSample: configs.map(config => {
      const rows = folds.map(f =>
        f.configResults.find(r => r.name === config.name)!.outOfSample);
      const trades = rows.reduce((acc, m) => acc + m.tradeCount, 0);
      const wins = rows.reduce((acc, m) => acc + m.winRate * m.tradeCount, 0);
      return {
        name: config.name,
        compoundedReturn: rows.reduce((acc, m) => acc * (1 + m.totalReturn), 1) - 1,
        trades,
        winRate: trades ? wins / trades : 0,
        worstFoldDrawdown: rows.reduce((acc, m) => Math.max(acc, m.maxDrawdown), 0),
      };
    }),
  };
}

/** Reserve the final `holdoutFraction` as a completely untouched holdout.
 * Development (including all ablation decisions) uses only `development`;
 * `holdoutStart` is evaluated exactly once at the end. */
export function splitHoldout<T>(items: readonly T[], holdoutFraction = 0.15): {
  development: T[]; holdout: T[]; holdoutStart: number;
} {
  if (!(holdoutFraction > 0 && holdoutFraction < 0.5)) {
    throw new RangeError('holdoutFraction must be in (0, 0.5)');
  }
  const holdoutStart = Math.floor(items.length * (1 - holdoutFraction));
  return {
    development: items.slice(0, holdoutStart),
    holdout: items.slice(holdoutStart),
    holdoutStart,
  };
}
