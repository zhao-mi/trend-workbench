import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { Candle } from '../lib/market-types.ts';
import {
  effectiveSampleSize, horizonReturns, mfeJointDistribution,
  summariseDistribution, tradeExcursions, type TradeExcursion,
} from '../lib/strategy/attribution.ts';
import type { BacktestParams } from '../lib/strategy/backtest.ts';
import { generateEnsembleTrendSignals } from '../lib/strategy/ensemble.ts';
import { atrSeries, priorDonchian, rollingPercentileRank } from '../lib/strategy/indicators.ts';
import {
  fetchOkxFundingHistory, fetchOkxHistoryCandles, mergeFundingPoints,
  okxSpotInstId, OKX_FEES,
} from '../lib/strategy/okx-data.ts';
import { fetchFundingHistoryArchive, filterSignalsByPerpContext, type FundingRatePoint } from '../lib/strategy/perp.ts';
import { classifyRegimes } from '../lib/strategy/regime.ts';
import type { StrategySignal } from '../lib/strategy/types.ts';
import { evaluateSignalWindow } from '../lib/strategy/validation.ts';

/** Second-round pure attribution for the trend sleeve. No parameter is
 * selected and no rule is changed; the holdout segment is analysed only.
 * Question: does the Donchian breakout still carry measurable directional
 * predictive power on BTC/ETH/SOL 4H, or is the failure in the exit
 * structure (open profit given back before the fixed target)? */

const SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'] as const;
const HOLDOUT_BARS = 1800;
const HORIZONS = [1, 2, 3, 4, 8] as const;
const TREND_BACKTEST: BacktestParams = {
  feeBps: OKX_FEES.swapTakerBps, slippageBps: 2, riskFraction: 0.01,
  periodsPerYear: 365 * 6,
};
const CACHE_FILE = join(tmpdir(), 'strategy-research2-cache.json');
const num = (v: number, digits = 2) => Number.isFinite(v) ? v.toFixed(digits) : '—';
const pct = (v: number) => Number.isFinite(v) ? `${(v * 100).toFixed(1)}%` : '—';
const stamp = (time: number) => new Date(time * 1000).toISOString().replace('T', ' ').slice(0, 16) + ' UTC';

async function cached<T>(key: string, load: () => Promise<T>): Promise<T> {
  let cache: Record<string, unknown> = {};
  if (existsSync(CACHE_FILE) && !process.argv.includes('--no-cache')) {
    try { cache = JSON.parse(readFileSync(CACHE_FILE, 'utf8')); } catch { cache = {}; }
  }
  if (key in cache) return cache[key] as T;
  const value = await load();
  cache[key] = value;
  writeFileSync(CACHE_FILE, JSON.stringify(cache));
  return value;
}

/** Raw 20-bar Donchian breakout with no EMA/ADX/volatility filter, so the
 * breakout event itself can be judged separately from the filtered
 * ensemble signal. Stop distance 2 ATR defines 1R for horizon returns. */
function rawDonchianSignals(candles: readonly Candle[]): StrategySignal[] {
  const atr = atrSeries(candles, 14);
  const channel = priorDonchian(candles, 20);
  const out: StrategySignal[] = [];
  for (let i = 0; i < candles.length; i++) {
    const upper = channel.high[i];
    const lower = channel.low[i];
    const a = atr[i];
    if (upper == null || lower == null || a == null || candles[i].closed === false) continue;
    const close = candles[i].close;
    const direction = close > upper ? 'long'
      : close < lower ? 'short' : null;
    if (!direction) continue;
    const sign = direction === 'long' ? 1 : -1;
    out.push({
      index: i, time: candles[i].time, direction,
      entryReference: close,
      stopLoss: close - sign * 2 * a,
      takeProfit: close + sign * 4 * a,
      atr: a,
      reasons: ['raw Donchian20 breakout (attribution only)'],
    });
  }
  return out;
}

function distRow(label: string, values: readonly number[]): string {
  const d = summariseDistribution(values);
  return `| ${label} | ${d.count} | ${num(d.mean)} | ${num(d.median)} | ${num(d.p10)} | ${num(d.p25)} | ${num(d.p75)} | ${num(d.p90)} |`;
}

export async function runAttribution(totalBars = 12_000): Promise<void> {
  const raw = new Map<string, Candle[]>();
  for (const symbol of SYMBOLS) {
    raw.set(symbol, await cached(`spot-${symbol}-${totalBars}`,
      () => fetchOkxHistoryCandles(okxSpotInstId(symbol), '4H', totalBars)));
  }
  const commonTimes = new Set(raw.get(SYMBOLS[0])!.map(c => c.time));
  for (const symbol of SYMBOLS.slice(1)) {
    const times = new Set(raw.get(symbol)!.map(c => c.time));
    for (const time of commonTimes) if (!times.has(time)) commonTimes.delete(time);
  }
  const aligned = new Map(SYMBOLS.map(s => [s, raw.get(s)!.filter(c => commonTimes.has(c.time))]));
  const bars = aligned.get(SYMBOLS[0])!.length;
  const holdoutStart = bars - HOLDOUT_BARS;
  const reference = aligned.get(SYMBOLS[0])!;

  // ---- Data integrity / segment boundaries ----
  console.log('## 数据口径核对');
  for (const symbol of SYMBOLS) {
    const all = raw.get(symbol)!;
    const gaps = all.filter((c, i) => i > 0 && c.time - all[i - 1].time !== 14_400).length;
    console.log(`- ${symbol} 原始 ${all.length} 根 ${stamp(all[0].time)} ~ ${stamp(all.at(-1)!.time)}；` +
      `非4H间隔 ${gaps} 处；未收盘根 ${all.filter(c => c.closed === false).length}`);
  }
  const alignedGaps = reference.filter((c, i) => i > 0 && c.time - reference[i - 1].time !== 14_400);
  console.log(`- 共同窗口 ${bars} 根 ${stamp(reference[0].time)} ~ ${stamp(reference.at(-1)!.time)}；` +
    `共同窗口内间隔异常 ${alignedGaps.length} 处` +
    (alignedGaps.length ? `（${alignedGaps.slice(0, 5).map(c => stamp(c.time)).join('、')}）` : ''));
  console.log(`- 开发段 [0, ${holdoutStart}) 共 ${holdoutStart} 根，末根 ${stamp(reference[holdoutStart - 1].time)}`);
  console.log(`- holdout [${holdoutStart}, ${bars}) 共 ${HOLDOUT_BARS} 根，` +
    `${stamp(reference[holdoutStart].time)} ~ ${stamp(reference.at(-1)!.time)}` +
    `（北京时间 ${new Date((reference[holdoutStart].time + 8 * 3600) * 1000).toISOString().slice(0, 16).replace('T', ' ')} ~ ` +
    `${new Date((reference.at(-1)!.time + 8 * 3600) * 1000).toISOString().slice(0, 16).replace('T', ' ')}）`);

  interface SymbolData {
    symbol: string;
    candles: Candle[];
    signals: StrategySignal[];
    rawSignals: StrategySignal[];
    backtest: BacktestParams;
    regimes: string[];
  }
  const data: SymbolData[] = [];
  for (const symbol of SYMBOLS) {
    const candles = aligned.get(symbol)!;
    const okxFunding = await cached(`okx-funding-${symbol}`,
      () => fetchOkxFundingHistory(symbol).catch(() => ({
        points: [] as FundingRatePoint[], source: 'okx-swap', from: null, to: null,
        warnings: [] as string[],
      })));
    const archiveFunding = await cached(`archive-funding-${symbol}-${candles[0].time}`,
      () => fetchFundingHistoryArchive(symbol, candles[0].time));
    const funding = mergeFundingPoints(okxFunding.points, archiveFunding.points)
      .filter(point => point.time >= candles[0].time);
    const signals = filterSignalsByPerpContext(
      generateEnsembleTrendSignals(candles, undefined,
        { minAdx: 20, maxVolatilityPercentile: 90 }),
      funding, [], { maxAbsFundingRate: 0.001 });
    // Mutually exclusive causal state: high/low volatility by ATR% rank,
    // otherwise the regime label (bull/bear/range).
    const atr = atrSeries(candles, 14);
    const atrPct = atr.map((a, i) => (a == null ? null : (a / candles[i].close) * 100));
    const volRank = rollingPercentileRank(atrPct, 250);
    const baseRegimes = classifyRegimes(candles);
    const regimes = candles.map((_, i) => {
      if (volRank[i] != null && volRank[i]! >= 90) return 'high-volatility';
      if (volRank[i] != null && volRank[i]! <= 25) return 'low-volatility';
      return baseRegimes[i];
    });
    data.push({
      symbol, candles, signals,
      rawSignals: rawDonchianSignals(candles),
      backtest: { ...TREND_BACKTEST, fundingRates: funding },
      regimes,
    });
    console.log(`- ${symbol} E信号 开发段 ${signals.filter(s => s.index < holdoutStart).length} 个 / ` +
      `holdout ${signals.filter(s => s.index >= holdoutStart).length} 个；` +
      `原始Donchian突破 开发段 ${data.at(-1)!.rawSignals.filter(s => s.index < holdoutStart).length} 个 / ` +
      `holdout ${data.at(-1)!.rawSignals.filter(s => s.index >= holdoutStart).length} 个`);
  }

  // ---- Trades and excursions per segment ----
  const segments = [
    { name: '开发段', from: 0, to: holdoutStart },
    { name: 'holdout', from: holdoutStart, to: bars },
  ] as const;
  const excursions = new Map<string, TradeExcursion[]>();
  for (const segment of segments) {
    const pooled: TradeExcursion[] = [];
    for (const item of data) {
      const result = evaluateSignalWindow(
        item.candles, item.signals, segment.from, segment.to, item.backtest);
      const signalByIndex = new Map(item.signals.map(s => [s.index, s]));
      const rows = tradeExcursions(
        item.symbol, item.candles, result.trades, signalByIndex, segment.from);
      excursions.set(`${segment.name}:${item.symbol}`, rows);
      pooled.push(...rows);
      console.log(`- ${segment.name} ${item.symbol} 交易 ${result.tradeCount} 笔，` +
        `收益 ${pct(result.totalReturn)}，胜率 ${pct(result.winRate)}，归因行 ${rows.length}`);
    }
    excursions.set(`${segment.name}:组合`, pooled);
  }

  console.log('\n## 1. MFE/MAE 的 R 倍数分布（1R=入场到信号止损距离）');
  for (const segment of segments) {
    console.log(`\n### ${segment.name}`);
    console.log('| 标的/指标 | 笔数 | 均值 | 中位数 | p10 | p25 | p75 | p90 |');
    console.log('|---|---|---|---|---|---|---|---|');
    for (const symbol of [...SYMBOLS, '组合'] as const) {
      const rows = excursions.get(`${segment.name}:${symbol}`)!;
      console.log(distRow(`${symbol} MFE(R)`, rows.map(r => r.mfeR)));
      console.log(distRow(`${symbol} MAE(R)`, rows.map(r => r.maeR)));
      console.log(distRow(`${symbol} 最终(R)`, rows.map(r => r.finalR)));
    }
    const pooled = excursions.get(`${segment.name}:组合`)!;
    console.log(`- 组合 MFE 百分比口径（旧口径，仅对照）：均值 ${num(
      pooled.reduce((s, r) => s + r.mfePct, 0) / Math.max(1, pooled.length))}%；` +
      `MFE>=1R 占比 ${pct(pooled.filter(r => r.mfeR >= 1).length / Math.max(1, pooled.length))}，` +
      `MFE>=2R 占比 ${pct(pooled.filter(r => r.mfeR >= 2).length / Math.max(1, pooled.length))}，` +
      `触及止盈(约2R)出场占比 ${pct(pooled.filter(r => r.exitReason === 'take-profit').length / Math.max(1, pooled.length))}`);
  }

  console.log('\n## 2. 突破后 horizon 方向收益（次根开盘入场，close 计）');
  for (const kind of [
    { name: 'E 集成过滤信号', pick: (d: SymbolData) => d.signals },
    { name: '原始 Donchian20 突破（无过滤）', pick: (d: SymbolData) => d.rawSignals },
  ]) {
    console.log(`\n### ${kind.name}`);
    for (const segment of segments) {
      console.log(`\n#### ${segment.name}`);
      console.log('| 标的 | horizon | 信号数 | 均值% | 中位数% | 均值R | 中位数R | 命中率 | 基线均值% | 基线命中率 |');
      console.log('|---|---|---|---|---|---|---|---|---|---|');
      const pooledStats = HORIZONS.map(horizon => {
        let count = 0, sumPct = 0, sumR = 0, hits = 0, baseSum = 0, baseHits = 0, baseCount = 0;
        const pcts: number[] = [];
        const rs: number[] = [];
        for (const item of data) {
          const stats = horizonReturns(item.candles, kind.pick(item), [horizon],
            segment.from, segment.to,
            (signal, entry) => Math.abs(entry - signal.stopLoss))[0];
          console.log(`| ${item.symbol} | ${horizon} | ${stats.count} | ${num(stats.meanPct, 3)} | ` +
            `${num(stats.medianPct, 3)} | ${num(stats.meanR, 3)} | ${num(stats.medianR, 3)} | ` +
            `${pct(stats.hitRate)} | ${num(stats.baselineMeanPct, 3)} | ${pct(stats.baselineHitRate)} |`);
          count += stats.count;
          sumPct += stats.meanPct * stats.count;
          sumR += stats.meanR * stats.count;
          hits += stats.hitRate * stats.count;
          baseSum += stats.baselineMeanPct * stats.baselineCount;
          baseHits += stats.baselineHitRate * stats.baselineCount;
          baseCount += stats.baselineCount;
          pcts.push(stats.medianPct);
          rs.push(stats.medianR);
        }
        return { horizon, count, sumPct, sumR, hits, baseSum, baseHits, baseCount };
      });
      for (const pooled of pooledStats) {
        console.log(`| 组合(三标的合并) | ${pooled.horizon} | ${pooled.count} | ` +
          `${num(pooled.sumPct / Math.max(1, pooled.count), 3)} | — | ` +
          `${num(pooled.sumR / Math.max(1, pooled.count), 3)} | — | ` +
          `${pct(pooled.hits / Math.max(1, pooled.count))} | ` +
          `${num(pooled.baseSum / Math.max(1, pooled.baseCount), 3)} | ` +
          `${pct(pooled.baseHits / Math.max(1, pooled.baseCount))} |`);
      }
    }
  }

  console.log('\n## 3. MFE 到最终收益转化与联合分布（组合）');
  for (const segment of segments) {
    const rows = excursions.get(`${segment.name}:组合`)!;
    console.log(`\n### ${segment.name}（${rows.length} 笔）`);
    console.log('| MFE 分组 | 笔数 | 占比 | 最终胜率 | 平均最终R | 中位最终R | 平均MFE(R) |');
    console.log('|---|---|---|---|---|---|---|');
    for (const bucket of mfeJointDistribution(rows)) {
      console.log(`| ${bucket.label} | ${bucket.trades} | ${pct(bucket.trades / Math.max(1, rows.length))} | ` +
        `${pct(bucket.winRate)} | ${num(bucket.meanFinalR)} | ${num(bucket.medianFinalR)} | ${num(bucket.meanMfeR)} |`);
    }
    const withMfe = rows.filter(r => r.mfeR >= 0.5);
    const conversion = summariseDistribution(withMfe.map(r => r.finalR / r.mfeR));
    const giveBack = rows.filter(r => r.mfeR >= 1 && r.finalR < 0);
    const reached1 = rows.filter(r => r.mfeR >= 1);
    console.log(`- 转化率 最终R/MFE（MFE>=0.5R 的 ${withMfe.length} 笔）：均值 ${num(conversion.mean)}，` +
      `中位数 ${num(conversion.median)}，p25 ${num(conversion.p25)}，p75 ${num(conversion.p75)}`);
    console.log(`- 曾达 1R 浮盈却最终亏损：${giveBack.length}/${reached1.length} 笔` +
      `（${pct(reached1.length ? giveBack.length / reached1.length : Number.NaN)}）`);
  }

  console.log('\n## 4. 按市场状态分组（信号时因果状态，组合）');
  for (const segment of segments) {
    console.log(`\n### ${segment.name}`);
    console.log('| 状态 | 信号数 | 交易数 | 胜率 | 平均最终R | MFE中位数(R) |');
    console.log('|---|---|---|---|---|---|');
    const states = ['bull', 'bear', 'range', 'high-volatility', 'low-volatility', 'unknown'];
    for (const state of states) {
      let signalCount = 0;
      const rows: TradeExcursion[] = [];
      for (const item of data) {
        signalCount += item.signals.filter(s =>
          s.index >= segment.from && s.index < segment.to &&
          item.regimes[s.index] === state).length;
        rows.push(...excursions.get(`${segment.name}:${item.symbol}`)!
          .filter(r => item.regimes[r.signalIndex] === state));
      }
      if (signalCount === 0 && rows.length === 0) continue;
      const mfe = summariseDistribution(rows.map(r => r.mfeR));
      console.log(`| ${state} | ${signalCount} | ${rows.length} | ` +
        `${pct(rows.length ? rows.filter(r => r.finalR > 0).length / rows.length : Number.NaN)} | ` +
        `${num(rows.length ? rows.reduce((s, r) => s + r.finalR, 0) / rows.length : Number.NaN)} | ${num(mfe.median)} |`);
    }
  }

  console.log('\n## 5. 统计修正：相关性与有效样本量（组合最终R）');
  for (const segment of segments) {
    const rows = excursions.get(`${segment.name}:组合`)!;
    const byWeek = new Map<number, number[]>();
    for (const row of rows) {
      const week = Math.floor(row.entryTime / (7 * 86_400));
      byWeek.set(week, [...(byWeek.get(week) ?? []), row.finalR]);
    }
    const clusters = [...byWeek.values()];
    const ess = effectiveSampleSize(rows.map(r => r.finalR), clusters);
    const multiSymbolWeeks = clusters.filter(c => c.length > 1).length;
    console.log(`- ${segment.name}：${rows.length} 笔分布在 ${clusters.length} 个入场周簇` +
      `（多笔同周 ${multiSymbolWeeks} 簇）；平均最终R ${num(ess.cluster.mean, 3)}`);
    console.log(`  - iid 自助法 SE ${num(ess.iid.standardError, 3)}，95%CI [${num(ess.iid.ciLow, 3)}, ${num(ess.iid.ciHigh, 3)}]`);
    console.log(`  - 周簇自助法 SE ${num(ess.cluster.standardError, 3)}，95%CI [${num(ess.cluster.ciLow, 3)}, ${num(ess.cluster.ciHigh, 3)}]`);
    console.log(`  - 有效样本量约 ${num(ess.effective, 1)}（名义 ${ess.nominal}）`);
  }
  console.log('- PSR 说明：原 PSR 按独立同分布收益计算；跨标的相关与自相关使真实标准误更大，' +
    '修正后 PSR 只会更低，原 0.16 已是乐观读数。');
}

if (process.argv[1]?.endsWith('backtest-attribution.ts')) {
  const bars = Number(process.argv[2] ?? 12_000);
  runAttribution(Number.isFinite(bars) && bars > 0 ? bars : 12_000).catch(error => {
    console.error(error instanceof Error ? error.message : error);
    process.exitCode = 1;
  });
}
