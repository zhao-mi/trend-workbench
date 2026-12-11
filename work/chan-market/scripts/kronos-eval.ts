import { readFileSync } from 'node:fs';
import type { Candle } from '../lib/market-types.ts';
import { runBacktest, type BacktestParams } from '../lib/strategy/backtest.ts';
import { generateEnsembleTrendSignals } from '../lib/strategy/ensemble.ts';
import {
  fetchOkxHistoryCandles, okxSpotInstId, OKX_FEES,
} from '../lib/strategy/okx-data.ts';
import {
  fetchFundingHistoryArchive, filterSignalsByPerpContext,
} from '../lib/strategy/perp.ts';
import { atrSeries } from '../lib/strategy/indicators.ts';
import { classifyRegimes } from '../lib/strategy/regime.ts';
import { generateScalpSignals } from '../lib/strategy/scalp.ts';
import type { StrategySignal } from '../lib/strategy/types.ts';
import { summarise } from '../lib/strategy/validation.ts';

/** Evaluate Kronos feature files (research/kronos/kronos_features.py)
 * against the rule strategies. Four arms: Kronos alone, rules alone,
 * rules + Kronos resonance filter, rules + Kronos position adjustment.
 * Forecast baselines: random walk, trailing mean return, ATR volatility.
 *
 * CONTAMINATION: Kronos pre-trained on 45+ exchanges' history; these
 * historical rolling origins may overlap its training data. Results are
 * reference-only. Clean evidence requires the forward log. */

interface HorizonFeatures {
  median_return: number;
  mean_return: number;
  direction_consistency: number;
  predicted_vol_per_bar: number;
  median_mfe: number;
  median_mae: number;
}
interface FeatureRecord {
  symbol: string;
  timeframe: string;
  model: string;
  origin_index: number;
  origin_time: number;
  last_close: number;
  horizons: Record<string, HorizonFeatures>;
}

const pct = (v: number) => `${(v * 100).toFixed(2)}%`;
const mean = (values: number[]) =>
  values.length ? values.reduce((s, v) => s + v, 0) / values.length : 0;
function correlation(a: number[], b: number[]): number {
  const meanA = mean(a), meanB = mean(b);
  let cov = 0, varA = 0, varB = 0;
  for (let i = 0; i < a.length; i++) {
    cov += (a[i] - meanA) * (b[i] - meanB);
    varA += (a[i] - meanA) ** 2;
    varB += (b[i] - meanB) ** 2;
  }
  return varA > 0 && varB > 0 ? cov / Math.sqrt(varA * varB) : 0;
}

async function evaluateFile(path: string): Promise<void> {
  const records: FeatureRecord[] = readFileSync(path, 'utf8')
    .trim().split('\n').filter(Boolean).map(line => JSON.parse(line));
  if (!records.length) return;
  const { symbol, timeframe, model } = records[0];
  const isTrend = timeframe === '4H';
  const candles: Candle[] = await fetchOkxHistoryCandles(
    okxSpotInstId(symbol), isTrend ? '4H' : '5m', isTrend ? 12_000 : 43_200);
  // Align feature origins to fetched candles by timestamp.
  const indexByTime = new Map(candles.map((c, i) => [c.time, i]));
  const aligned = records
    .map(record => ({ record, index: indexByTime.get(record.origin_time) }))
    .filter((item): item is { record: FeatureRecord; index: number } =>
      item.index !== undefined && item.index + 12 < candles.length);
  console.log(`\n## ${symbol} ${timeframe} ${model}：${aligned.length} 个 origin` +
    `（${new Date(aligned[0].record.origin_time * 1000).toISOString().slice(0, 10)}~` +
    `${new Date(aligned.at(-1)!.record.origin_time * 1000).toISOString().slice(0, 10)}）`);
  console.log('⚠️ 历史 origin 可能与 Kronos 预训练数据重叠，结果仅作参考。');

  const atr = atrSeries(candles, 14);
  const regimes = classifyRegimes(candles);
  for (const horizon of [3, 6, 12]) {
    const predicted: number[] = [], actual: number[] = [];
    const histMean: number[] = [], predVol: number[] = [];
    const realisedVol: number[] = [], atrVol: number[] = [];
    let hits = 0;
    for (const { record, index } of aligned) {
      const features = record.horizons[String(horizon)];
      if (!features) continue;
      const actualReturn = candles[index + horizon].close / candles[index].close - 1;
      predicted.push(features.median_return);
      actual.push(actualReturn);
      if (Math.sign(features.median_return) === Math.sign(actualReturn)) hits++;
      const trailing = candles.slice(index - 127, index + 1)
        .map((c, i, arr) => i === 0 ? 0 : c.close / arr[i - 1].close - 1).slice(1);
      histMean.push(mean(trailing) * horizon);
      predVol.push(features.predicted_vol_per_bar);
      realisedVol.push(Math.abs(actualReturn) / Math.sqrt(horizon));
      atrVol.push((atr[index] ?? 0) / candles[index].close);
    }
    const mae = (forecast: number[]) =>
      mean(forecast.map((value, i) => Math.abs(value - actual[i])));
    console.log(`- horizon ${horizon}：方向命中 ${pct(hits / predicted.length)}；` +
      `MAE Kronos ${pct(mae(predicted))} / 随机游走 ${pct(mae(actual.map(() => 0)))} / ` +
      `历史均值 ${pct(mae(histMean))}；预测-实际相关 ${correlation(predicted, actual).toFixed(3)}；` +
      `波动预测相关 Kronos ${correlation(predVol, realisedVol).toFixed(3)} / ` +
      `ATR ${correlation(atrVol, realisedVol).toFixed(3)}`);
  }

  // Trading arms. Costs: OKX swap taker + 2bps slippage per side.
  const costPerSide = (OKX_FEES.swapTakerBps + 2) / 10_000;
  const horizon = 6;
  const kronosTrades: number[] = [];
  for (const { record, index } of aligned) {
    const features = record.horizons[String(horizon)];
    if (!features || features.median_return === 0) continue;
    const direction = features.median_return > 0 ? 1 : -1;
    const entry = candles[index + 1].open;
    const exit = candles[index + horizon].close;
    kronosTrades.push(direction * (exit / entry - 1) - 2 * costPerSide);
  }
  const kronosEquity = kronosTrades.reduce((equity, r) => equity * (1 + r), 1) - 1;
  const kronosWins = kronosTrades.filter(r => r > 0);
  console.log(`- Kronos 单独（horizon6 方向持有，扣双边成本）：复合 ${pct(kronosEquity)}，` +
    `${kronosTrades.length} 笔，胜率 ${pct(kronosWins.length / kronosTrades.length)}，` +
    `期望/笔 ${pct(mean(kronosTrades))}`);

  const from = aligned[0].index;
  const to = aligned.at(-1)!.index + horizon;
  const ruleSignals: StrategySignal[] = isTrend
    ? filterSignalsByPerpContext(
      generateEnsembleTrendSignals(candles, undefined,
        { minAdx: 20, maxVolatilityPercentile: 90 }),
      [], [], { maxAbsFundingRate: 0.001 })
    : generateScalpSignals(candles, {});
  const windowSignals = ruleSignals.filter(s => s.index >= from && s.index < to);
  const funding = isTrend
    ? (await fetchFundingHistoryArchive(symbol, candles[from].time).catch(
      () => ({ points: [] }))).points
        .filter(point => point.time >= candles[from].time)
        .map(point => ({ ...point }))
    : [];
  const backtest: BacktestParams = {
    feeBps: OKX_FEES.swapTakerBps, slippageBps: 2,
    fundingRates: funding,
    riskFraction: isTrend ? 0.01 : 0.0025,
    periodsPerYear: isTrend ? 365 * 6 : 365 * 288,
    ...(isTrend ? {} : { maxHoldingBars: 6 }),
  };
  const windowCandles = candles.slice(from, to + 1);
  const shift = (signals: StrategySignal[]) =>
    signals.map(s => ({ ...s, index: s.index - from }));
  const nearestFeature = (signal: StrategySignal) => {
    let best: { record: FeatureRecord; index: number } | null = null;
    for (const item of aligned) {
      if (item.index <= signal.index &&
        (!best || item.index > best.index)) best = item;
    }
    return best;
  };
  const resonance = (signal: StrategySignal) => {
    const nearest = nearestFeature(signal);
    if (!nearest) return null;
    const features = nearest.record.horizons[String(horizon)];
    if (!features) return null;
    const kronosDirection = features.median_return > 0 ? 'long' : 'short';
    return {
      agrees: kronosDirection === signal.direction,
      consistency: signal.direction === 'long'
        ? features.direction_consistency
        : 1 - features.direction_consistency,
    };
  };
  const arms: { name: string; signals: StrategySignal[] }[] = [
    { name: '规则单独', signals: windowSignals },
    {
      name: '规则+Kronos共振过滤',
      signals: windowSignals.filter(s => resonance(s)?.agrees),
    },
    {
      name: '规则+Kronos仓位调整',
      signals: windowSignals.map(s => {
        const info = resonance(s);
        const weight = !info ? 1
          : info.agrees && info.consistency >= 0.65 ? 1
          : info.agrees ? 0.75 : 0.5;
        return { ...s, weight: (s.weight ?? 1) * weight };
      }),
    },
  ];
  for (const arm of arms) {
    const result = runBacktest(windowCandles, shift(arm.signals), backtest);
    const summary = summarise(result, backtest.periodsPerYear);
    console.log(`- ${arm.name}：${pct(summary.totalReturn)}（回撤${pct(summary.maxDrawdown)}/` +
      `${summary.tradeCount}笔/胜率${pct(summary.winRate)}/` +
      `PF${summary.profitFactor === Infinity ? '∞' : summary.profitFactor.toFixed(2)}/` +
      `期望${pct(summary.expectancy)}）`);
  }
  // Regime stability of Kronos direction hits (horizon 6).
  const byRegime = new Map<string, { hits: number; total: number }>();
  for (const { record, index } of aligned) {
    const features = record.horizons[String(horizon)];
    if (!features) continue;
    const actualReturn = candles[index + horizon].close / candles[index].close - 1;
    const row = byRegime.get(regimes[index]) ?? { hits: 0, total: 0 };
    row.total++;
    if (Math.sign(features.median_return) === Math.sign(actualReturn)) row.hits++;
    byRegime.set(regimes[index], row);
  }
  console.log('- 分市场环境方向命中：' + [...byRegime.entries()]
    .map(([regime, row]) => `${regime} ${pct(row.hits / row.total)}（${row.total}）`)
    .join('；'));
}

async function main(): Promise<void> {
  const files = process.argv.slice(2);
  if (!files.length) {
    console.error('usage: kronos-eval.ts <features.jsonl> [...]');
    process.exitCode = 1;
    return;
  }
  for (const file of files) await evaluateFile(file);
}

main().catch(error => {
  console.error(error instanceof Error ? error.message : error);
  process.exitCode = 1;
});
