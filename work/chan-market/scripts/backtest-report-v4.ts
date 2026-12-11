import { existsSync, readFileSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import type { Candle } from '../lib/market-types.ts';
import {
  runBacktest, type BacktestParams, type BacktestResult, type BacktestTrade,
} from '../lib/strategy/backtest.ts';
import { generateEnsembleTrendSignals } from '../lib/strategy/ensemble.ts';
import {
  fetchOkxFundingHistory, fetchOkxHistoryCandles, fetchOkxTakerBuyShare,
  mergeFundingPoints, okxSpotInstId, OKX_FEES,
} from '../lib/strategy/okx-data.ts';
import { fetchFundingHistoryArchive, filterSignalsByPerpContext, type FundingRatePoint } from '../lib/strategy/perp.ts';
import { runPortfolioBacktest } from '../lib/strategy/portfolio-backtest.ts';
import {
  blendEquityCurves, btcDirectionLookup, combineEquityCurves,
  equityReturnCorrelation, gateAltSignalsByBtc,
} from '../lib/strategy/portfolio.ts';
import { classifyRegimes } from '../lib/strategy/regime.ts';
import { maxDrawdown } from '../lib/strategy/risk.ts';
import { generateScalpSignals, type ScalpSignalParams } from '../lib/strategy/scalp.ts';
import type { StrategySignal } from '../lib/strategy/types.ts';
import {
  evaluateSignalWindow, nestedWalkForward, probabilityOfBacktestOverfitting,
  summarise, type MetricsSummary, type SignalConfig,
} from '../lib/strategy/validation.ts';

/** Optimisation round for the existing trend (4h) and scalp (5m) sleeves.
 * Protocol fixed before running:
 * - Trend: OKX spot 4H long history; development segment nested
 *   walk-forward ablation; final 1800 bars are the previously observed
 *   holdout — analysed for failure decomposition and evaluated once for
 *   new configs, never used to select parameters (evidence discounted).
 * - Scalp: OKX spot 5m history (length reported); chronological
 *   walk-forward folds; taker-buy-share ablation on the short rubik
 *   coverage window only, labelled small-sample.
 * - Risk budget and exit modes are fixed configs compared on the same
 *   folds/costs. Research only, no return promises. */

const SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'] as const;
const HOLDOUT_BARS = 1800;
const TREND_BACKTEST: BacktestParams = {
  feeBps: OKX_FEES.swapTakerBps, slippageBps: 2, riskFraction: 0.01,
  periodsPerYear: 365 * 6,
};
const SCALP_BACKTEST: BacktestParams = {
  feeBps: OKX_FEES.swapTakerBps, slippageBps: 2, riskFraction: 0.0025,
  periodsPerYear: 365 * 288, maxHoldingBars: 6,
};
const pct = (v: number) => `${(v * 100).toFixed(2)}%`;
const date = (time: number) => new Date(time * 1000).toISOString().slice(0, 10);
const CACHE_FILE = join(tmpdir(), 'strategy-research2-cache.json');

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

interface TrendData {
  symbol: string;
  candles: Candle[];
  funding: FundingRatePoint[];
  backtest: BacktestParams;
  configs: SignalConfig[];
  gatedE: StrategySignal[];
}

function metricsCell(m: MetricsSummary): string {
  return `${pct(m.totalReturn)}（回撤${pct(m.maxDrawdown)}/胜率${pct(m.winRate)}/${m.tradeCount}笔/` +
    `PF${m.profitFactor === Infinity ? '∞' : m.profitFactor.toFixed(2)}/` +
    `期望${pct(m.expectancy)}/Sortino${m.sortino.toFixed(2)}/Calmar${m.calmar.toFixed(2)}/PSR${m.psr.toFixed(2)}）`;
}

function stitch(folds: readonly (readonly { time: number; equity: number }[])[]) {
  const out: { time: number; equity: number }[] = [];
  let scale = 1;
  for (const curve of folds) {
    if (!curve.length) continue;
    for (const point of curve) {
      out.push({ time: point.time, equity: scale * point.equity / curve[0].equity });
    }
    scale *= curve.at(-1)!.equity / curve[0].equity;
  }
  return out;
}

function curveStats(curve: readonly { time: number; equity: number }[]) {
  return {
    totalReturn: curve.length ? curve.at(-1)!.equity / curve[0].equity - 1 : 0,
    maxDrawdown: maxDrawdown(curve.map(p => p.equity)).maxDrawdown,
  };
}

/** Failure decomposition of a trade list: regime/direction/exit-reason
 * attribution, cost share, loss streaks, excursion and follow-through. */
function decompose(
  label: string, candles: readonly Candle[], trades: readonly BacktestTrade[],
  regimes: readonly string[], indexOffset = 0,
): void {
  const net = trades.reduce((s, t) => s + t.pnl, 0);
  const fees = trades.reduce((s, t) => s + t.fees, 0);
  const funding = trades.reduce((s, t) => s + t.fundingCost, 0);
  const gross = trades.reduce((s, t) => s + Math.abs(t.pnl), 0);
  console.log(`\n### ${label}：${trades.length} 笔，净盈亏 ${net.toFixed(0)}，` +
    `手续费 ${fees.toFixed(0)}，资金费净成本 ${funding.toFixed(0)}，` +
    `成本占毛盈亏绝对值 ${gross ? pct((fees + Math.max(0, funding)) / gross) : '—'}`);
  const group = (name: string, key: (t: BacktestTrade) => string) => {
    const rows = new Map<string, { trades: number; pnl: number; wins: number }>();
    for (const trade of trades) {
      const row = rows.get(key(trade)) ?? { trades: 0, pnl: 0, wins: 0 };
      row.trades++; row.pnl += trade.pnl; row.wins += trade.pnl > 0 ? 1 : 0;
      rows.set(key(trade), row);
    }
    console.log(`- 按${name}：` + [...rows.entries()]
      .map(([k, r]) => `${k} ${r.trades}笔/净${r.pnl.toFixed(0)}/胜率${pct(r.wins / r.trades)}`)
      .join('；'));
  };
  group('方向', t => t.direction);
  group('出场原因', t => t.exitReason);
  group('市场阶段(信号时)', t => regimes[t.signalIndex] ?? 'unknown');
  let streak = 0, maxStreak = 0;
  for (const trade of trades) {
    streak = trade.pnl < 0 ? streak + 1 : 0;
    maxStreak = Math.max(maxStreak, streak);
  }
  const quickStops = trades.filter(t =>
    t.exitReason === 'stop' && t.exitIndex - t.entryIndex <= 3).length;
  let mfeR = 0, maeR = 0, excursionCount = 0;
  for (const trade of trades) {
    const sign = trade.direction === 'long' ? 1 : -1;
    let best = 0, worst = 0;
    for (let i = trade.entryIndex + indexOffset; i <= trade.exitIndex + indexOffset && i < candles.length; i++) {
      best = Math.max(best, sign * ((sign === 1 ? candles[i].high : candles[i].low) -
        trade.entryPrice) / trade.entryPrice);
      worst = Math.min(worst, sign * ((sign === 1 ? candles[i].low : candles[i].high) -
        trade.entryPrice) / trade.entryPrice);
    }
    mfeR += best; maeR += worst; excursionCount++;
  }
  console.log(`- 最长连亏 ${maxStreak} 笔；入场3根内止损 ${quickStops} 笔` +
    `（占止损出场 ${trades.filter(t => t.exitReason === 'stop').length} 笔）；` +
    `平均最大浮盈 ${excursionCount ? pct(mfeR / excursionCount) : '—'}，` +
    `平均最大浮亏 ${excursionCount ? pct(maeR / excursionCount) : '—'}；` +
    `平均持仓 ${trades.length
      ? (trades.reduce((s, t) => s + t.exitIndex - t.entryIndex + 1, 0) / trades.length).toFixed(1)
      : '—'} 根`);
}

export async function runBacktestReportV4(totalBars = 12_000): Promise<void> {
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
  console.log(`趋势：OKX 现货 4H 共同窗口 ${bars} 根 ${date(aligned.get(SYMBOLS[0])![0].time)}~` +
    `${date(aligned.get(SYMBOLS[0])!.at(-1)!.time)}；开发段 ${holdoutStart} 根；` +
    `末段 ${HOLDOUT_BARS} 根为已观察 holdout（只分析/评估，不调参，证据打折）。`);

  const btcDirection = btcDirectionLookup(aligned.get('BTCUSDT')!);
  const trendData: TrendData[] = [];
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
    const ensemble = (shared: Parameters<typeof generateEnsembleTrendSignals>[2]) =>
      filterSignalsByPerpContext(
        generateEnsembleTrendSignals(candles, undefined, shared),
        funding, [], { maxAbsFundingRate: 0.001 });
    const base = { minAdx: 20, maxVolatilityPercentile: 90 };
    const configs: SignalConfig[] = [
      { name: 'E 现行(集成+ADX20+波动+费率)', signals: ensemble(base) },
      { name: 'E+EMA斜率对齐', signals: ensemble({ ...base, requireEmaSlopeAlignment: true }) },
      { name: 'E+突破幅度≥0.25ATR', signals: ensemble({ ...base, minBreakoutAtr: 0.25 }) },
      { name: 'E+斜率+突破幅度', signals: ensemble({
        ...base, requireEmaSlopeAlignment: true, minBreakoutAtr: 0.25 }) },
      { name: 'ADX22', signals: ensemble({ ...base, minAdx: 22 }) },
      { name: 'ADX25', signals: ensemble({ ...base, minAdx: 25 }) },
    ];
    trendData.push({
      symbol, candles, funding,
      backtest: { ...TREND_BACKTEST, fundingRates: funding },
      configs,
      gatedE: gateAltSignalsByBtc(symbol, configs[0].signals, btcDirection),
    });
  }

  // ---- P0-1 holdout failure decomposition (analysis only) ----
  console.log('\n## P0 趋势 holdout 失败分解（只分析，不据此调参）');
  for (const data of trendData) {
    const regimes = classifyRegimes(data.candles);
    const devTrades = evaluateSignalWindow(
      data.candles, data.configs[0].signals, 0, holdoutStart, data.backtest).trades;
    const holdoutTrades = evaluateSignalWindow(
      data.candles, data.configs[0].signals, holdoutStart, bars, data.backtest).trades
      .map(t => ({ ...t, signalIndex: t.signalIndex + holdoutStart }));
    decompose(`${data.symbol} 开发段(对照)`, data.candles, devTrades, regimes);
    decompose(`${data.symbol} holdout`, data.candles, holdoutTrades, regimes, holdoutStart);
  }

  // ---- P1 trend quality ablation, development nested walk-forward ----
  console.log('\n## P1 趋势质量过滤消融（开发段嵌套 walk-forward）');
  const trendFoldReturns: number[][] = [];
  const trendOuterCurves: Record<string, { time: number; equity: number }[][]> = {};
  for (const data of trendData) {
    const report = nestedWalkForward(data.candles.slice(0, holdoutStart), data.configs, {
      outerTrainBars: 3600, outerTestBars: 900,
      innerTrainBars: 1800, innerTestBars: 450, backtest: data.backtest,
    });
    console.log(`\n### ${data.symbol}`);
    console.log('| 配置 | 样本外复合 | 交易 | 胜率 | 最差折回撤 |');
    console.log('|---|---|---|---|---|');
    for (const row of report.configOutOfSample) {
      console.log(`| ${row.name} | ${pct(row.compoundedReturn)} | ${row.trades} | ` +
        `${pct(row.winRate)} | ${pct(row.worstFoldDrawdown)} |`);
    }
    console.log(`内层选参样本外 ${pct(report.chosenOutOfSampleReturn)}；` +
      `各折选择 ${report.folds.map(f => f.chosenConfig).join(', ')}`);
    report.folds.forEach((fold, foldIndex) => {
      trendFoldReturns[foldIndex] = trendFoldReturns[foldIndex] ?? [];
      fold.configResults.forEach((result, configIndex) => {
        trendFoldReturns[foldIndex][configIndex] =
          (trendFoldReturns[foldIndex][configIndex] ?? 0) + result.outOfSample.totalReturn / SYMBOLS.length;
      });
    });
    for (const config of data.configs) {
      trendOuterCurves[config.name] = trendOuterCurves[config.name] ?? [];
      trendOuterCurves[config.name].push(stitch(report.folds.map(fold =>
        evaluateSignalWindow(data.candles, config.signals, fold.testStart,
          fold.testEnd, data.backtest).equityCurve)));
    }
  }
  const trendPbo = probabilityOfBacktestOverfitting(trendFoldReturns);
  console.log(`\n趋势配置选择 PBO（三标的平均折收益，${trendPbo.combinations} 种切分）：` +
    `${trendPbo.pbo.toFixed(2)}（0.5=选参如抛硬币）`);
  for (const [name, curves] of Object.entries(trendOuterCurves)) {
    const stats = curveStats(combineEquityCurves(curves));
    console.log(`组合 ${name} 开发段样本外 ${pct(stats.totalReturn)}，回撤 ${pct(stats.maxDrawdown)}`);
  }

  // ---- P1 exit modes on E signals, same outer folds ----
  console.log('\n## P1 出场模式对比（E 信号，开发段外层折 + holdout 评估）');
  const exitModes: { name: string; params: BacktestParams }[] = [
    { name: 'A 固定2ATR止损/4ATR止盈', params: {} },
    { name: 'B ATR移动止损无固定止盈', params: { ignoreTakeProfit: true, trailingStopAtrMultiple: 2 } },
    { name: 'C 分批止盈50%+剩余移动', params: { partialTakeProfitFraction: 0.5, trailingStopAtrMultiple: 2 } },
  ];
  for (const mode of exitModes) {
    const devCurves: { time: number; equity: number }[][] = [];
    const holdoutCurves: { time: number; equity: number }[][] = [];
    let devTrades = 0, holdoutTrades = 0;
    for (const data of trendData) {
      const folds: { time: number; equity: number }[][] = [];
      for (let start = 3600; start + 900 <= holdoutStart; start += 900) {
        const result = evaluateSignalWindow(data.candles, data.configs[0].signals,
          start, start + 900, { ...data.backtest, ...mode.params });
        folds.push(result.equityCurve);
        devTrades += result.tradeCount;
      }
      devCurves.push(stitch(folds));
      const holdout = evaluateSignalWindow(data.candles, data.configs[0].signals,
        holdoutStart, bars, { ...data.backtest, ...mode.params });
      holdoutCurves.push(holdout.equityCurve);
      holdoutTrades += holdout.tradeCount;
    }
    const dev = curveStats(combineEquityCurves(devCurves));
    const hold = curveStats(combineEquityCurves(holdoutCurves));
    console.log(`- ${mode.name}：开发段样本外 ${pct(dev.totalReturn)}（回撤${pct(dev.maxDrawdown)}/${devTrades}笔）；` +
      `holdout ${pct(hold.totalReturn)}（回撤${pct(hold.maxDrawdown)}/${holdoutTrades}笔）`);
  }

  // ---- P0 portfolio risk budget ----
  console.log('\n## P0 组合风险预算（趋势三标的共享账户）');
  const portfolioSeries = trendData.map(data => ({
    symbol: data.symbol, strategy: 'trend',
    candles: data.candles, signals: data.configs[0].signals,
    fundingRates: data.funding,
  }));
  const budgetArms: { name: string; params: Parameters<typeof runPortfolioBacktest>[1] }[] = [
    { name: '无共享预算(每笔0.5%)', params: { riskFraction: 0.005, riskBudget: null } },
    { name: '预算0.5/1.5/1.0/0.75', params: { riskFraction: 0.005, riskBudget: {} } },
    { name: '预算+BTC门控信号', params: { riskFraction: 0.005, riskBudget: {} } },
    { name: '预算+相关性折扣(ρ=0.85)', params: {
      riskFraction: 0.005, riskBudget: {}, averageCorrelation: 0.85 } },
  ];
  for (const arm of budgetArms) {
    const series = arm.name.includes('BTC门控')
      ? portfolioSeries.map((item, i) => ({ ...item, signals: trendData[i].gatedE }))
      : portfolioSeries;
    const dev = runPortfolioBacktest(
      series.map(item => ({ ...item, candles: item.candles.slice(0, holdoutStart) })),
      { feeBps: OKX_FEES.swapTakerBps, slippageBps: 2, ...arm.params });
    const hold = runPortfolioBacktest(
      series.map(item => ({
        ...item,
        candles: item.candles.slice(holdoutStart),
        signals: item.signals
          .filter(s => s.index >= holdoutStart)
          .map(s => ({ ...s, index: s.index - holdoutStart })),
      })),
      { feeBps: OKX_FEES.swapTakerBps, slippageBps: 2, ...arm.params });
    console.log(`- ${arm.name}：开发段 ${pct(dev.totalReturn)}（回撤${pct(dev.maxDrawdown)}/` +
      `${dev.tradeCount}笔/预算拒绝${dev.budgetRejectedSignals}/最大并发风险${pct(dev.maxConcurrentRisk)}/` +
      `暂停${dev.pauseBars}根）；holdout ${pct(hold.totalReturn)}（回撤${pct(hold.maxDrawdown)}/` +
      `${hold.tradeCount}笔/预算拒绝${hold.budgetRejectedSignals}）`);
  }
  // Rolling correlation of daily closes.
  const dailyReturns = (candles: readonly Candle[]) => {
    const byDay = new Map<number, number>();
    for (const candle of candles) byDay.set(Math.floor(candle.time / 86_400), candle.close);
    const closes = [...byDay.entries()].sort((a, b) => a[0] - b[0]).map(([, close]) => close);
    return closes.slice(1).map((close, i) => close / closes[i] - 1);
  };
  const corr = (a: number[], b: number[]) => {
    const n = Math.min(a.length, b.length);
    const meanA = a.slice(-n).reduce((s, v) => s + v, 0) / n;
    const meanB = b.slice(-n).reduce((s, v) => s + v, 0) / n;
    let cov = 0, varA = 0, varB = 0;
    for (let i = 0; i < n; i++) {
      cov += (a[a.length - n + i] - meanA) * (b[b.length - n + i] - meanB);
      varA += (a[a.length - n + i] - meanA) ** 2;
      varB += (b[b.length - n + i] - meanB) ** 2;
    }
    return varA > 0 && varB > 0 ? cov / Math.sqrt(varA * varB) : 0;
  };
  const daily = trendData.map(data => dailyReturns(data.candles));
  console.log(`日收益相关性（全样本）：BTC-ETH ${corr(daily[0], daily[1]).toFixed(2)}，` +
    `BTC-SOL ${corr(daily[0], daily[2]).toFixed(2)}，ETH-SOL ${corr(daily[1], daily[2]).toFixed(2)}`);

  // Holdout evaluation of quality-filter configs (once, discounted).
  console.log('\n## 趋势质量配置 holdout 评估（已观察区间，只评估不调参）');
  for (const configIndex of [0, 1, 2, 3, 4, 5]) {
    const curves = trendData.map(data => evaluateSignalWindow(
      data.candles, data.configs[configIndex].signals, holdoutStart, bars,
      data.backtest).equityCurve);
    const stats = curveStats(combineEquityCurves(curves));
    console.log(`- ${trendData[0].configs[configIndex].name}：组合 ${pct(stats.totalReturn)}，` +
      `回撤 ${pct(stats.maxDrawdown)}`);
  }

  // ---- P0/P1 scalp ablation ----
  console.log('\n## P0 短线消融 A-E（OKX 现货 5m）');
  const scalpBarsTarget = 43_200; // ~150 days
  interface ScalpData {
    symbol: string;
    candles: Candle[];
    configs: { name: string; signals: StrategySignal[]; backtest: BacktestParams }[];
  }
  const scalpData: ScalpData[] = [];
  for (const symbol of SYMBOLS) {
    const candles = await cached(`spot5m-${symbol}-${scalpBarsTarget}`,
      () => fetchOkxHistoryCandles(okxSpotInstId(symbol), '5m', scalpBarsTarget));
    const make = (name: string, params: ScalpSignalParams, backtest: BacktestParams = SCALP_BACKTEST) => ({
      name, signals: generateScalpSignals(candles, params), backtest,
    });
    scalpData.push({
      symbol, candles,
      configs: [
        make('A 仅突破', { requireVwap: false, requireVolume: false }),
        make('B 突破+VWAP', { requireVolume: false }),
        make('C 突破+成交量', { requireVwap: false }),
        make('D 三条件', {}),
        make('D+sessionVWAP', { vwapMode: 'session' }),
        make('D+同时段量能', { volumeBaseline: 'same-time' }),
        make('D 时间止损3根', {}, { ...SCALP_BACKTEST, maxHoldingBars: 3 }),
        make('D 时间止损9根', {}, { ...SCALP_BACKTEST, maxHoldingBars: 9 }),
      ],
    });
    console.log(`${symbol} 5m ${candles.length} 根 ${date(candles[0].time)}~${date(candles.at(-1)!.time)}`);
  }
  const scalpFolds = (data: ScalpData) => {
    const folds: { from: number; to: number }[] = [];
    for (let start = 12_960; start + 4320 <= data.candles.length; start += 4320) {
      folds.push({ from: start, to: start + 4320 });
    }
    return folds;
  };
  const pooled = new Map<string, {
    returns: number[]; trades: number; wins: number; pnl: number;
    fees: number; grossProfit: number; worstDd: number;
    curves: { time: number; equity: number }[][];
  }>();
  const scalpFoldReturns: number[][] = [];
  for (const data of scalpData) {
    console.log(`\n### ${data.symbol} 短线滚动样本外（折=15天）`);
    console.log('| 配置 | 样本外复合 | 交易/天 | 胜率 | PF | 期望/笔 | 手续费占毛利润 | 最差折回撤 |');
    console.log('|---|---|---|---|---|---|---|---|');
    data.configs.forEach((config, configIndex) => {
      const folds = scalpFolds(data);
      let compounded = 1, trades = 0, wins = 0, pnl = 0, fees = 0;
      let grossProfit = 0, worstDd = 0;
      const foldCurves: { time: number; equity: number }[][] = [];
      folds.forEach((fold, foldIndex) => {
        const result = evaluateSignalWindow(
          data.candles, config.signals, fold.from, fold.to, config.backtest);
        compounded *= 1 + result.totalReturn;
        trades += result.tradeCount;
        wins += result.trades.filter(t => t.pnl > 0).length;
        pnl += result.trades.reduce((s, t) => s + t.pnl, 0);
        fees += result.trades.reduce((s, t) => s + t.fees, 0);
        grossProfit += result.trades.filter(t => t.pnl > 0)
          .reduce((s, t) => s + t.pnl + t.fees, 0);
        worstDd = Math.max(worstDd, result.maxDrawdown);
        foldCurves.push(result.equityCurve);
        scalpFoldReturns[foldIndex] = scalpFoldReturns[foldIndex] ?? [];
        scalpFoldReturns[foldIndex][configIndex] =
          (scalpFoldReturns[foldIndex][configIndex] ?? 0) + result.totalReturn / SYMBOLS.length;
      });
      const days = folds.length * 15;
      console.log(`| ${config.name} | ${pct(compounded - 1)} | ${(trades / days).toFixed(2)} | ` +
        `${pct(trades ? wins / trades : 0)} | ${grossProfit > 0 && pnl < grossProfit
          ? (grossProfit / Math.max(1, grossProfit - pnl)).toFixed(2) : '—'} | ` +
        `${trades ? (pnl / trades).toFixed(2) : '—'} | ` +
        `${grossProfit > 0 ? pct(fees / grossProfit) : '—'} | ${pct(worstDd)} |`);
      const pool = pooled.get(config.name) ?? {
        returns: [], trades: 0, wins: 0, pnl: 0, fees: 0,
        grossProfit: 0, worstDd: 0, curves: [],
      };
      pool.returns.push(compounded - 1);
      pool.trades += trades; pool.wins += wins; pool.pnl += pnl;
      pool.fees += fees; pool.grossProfit += grossProfit;
      pool.worstDd = Math.max(pool.worstDd, worstDd);
      pool.curves.push(stitch(foldCurves));
      pooled.set(config.name, pool);
    });
  }
  const scalpPbo = probabilityOfBacktestOverfitting(scalpFoldReturns);
  console.log(`\n短线配置选择 PBO（${scalpPbo.combinations} 种切分）：${scalpPbo.pbo.toFixed(2)}`);
  for (const [name, pool] of pooled) {
    const stats = curveStats(combineEquityCurves(pool.curves));
    console.log(`短线组合 ${name}：样本外 ${pct(stats.totalReturn)}，回撤 ${pct(stats.maxDrawdown)}，` +
      `${pool.trades} 笔，手续费占毛利润 ${pool.grossProfit > 0 ? pct(pool.fees / pool.grossProfit) : '—'}`);
  }

  // E: taker-buy share on the short rubik coverage window only.
  console.log('\n### E 主动买入占比（OKX rubik 覆盖约2天，小样本，仅同窗对比）');
  for (const data of scalpData) {
    try {
      const taker = await fetchOkxTakerBuyShare(data.symbol, '5m');
      const shareByTime = new Map(taker.map(point => [point.time, point.buyShare]));
      const share = data.candles.map(candle => shareByTime.get(candle.time) ?? null);
      const covered = share.filter(value => value !== null).length;
      const from = data.candles.findIndex(candle => shareByTime.has(candle.time));
      const dSignals = data.configs[3].signals;
      const eSignals = generateScalpSignals(data.candles, {}, share);
      const dResult = evaluateSignalWindow(data.candles, dSignals, from, data.candles.length, SCALP_BACKTEST);
      const eResult = evaluateSignalWindow(data.candles, eSignals, from, data.candles.length, SCALP_BACKTEST);
      console.log(`- ${data.symbol}：覆盖 ${covered} 根；D ${pct(dResult.totalReturn)}/${dResult.tradeCount}笔；` +
        `E(+主动买入) ${pct(eResult.totalReturn)}/${eResult.tradeCount}笔（样本太小，不作结论）`);
    } catch (error) {
      console.log(`- ${data.symbol}：主动买卖量不可用（${error instanceof Error ? error.message : error}）`);
    }
  }

  // ---- P2 allocation: trend vs scalp on the overlapping recent window ----
  console.log('\n## P2 资金分配（趋势E vs 短线D，重叠时段描述性对比）');
  console.log('注：短线样本外时段与趋势 holdout 重叠且短线净期望为负，分配结论只作风险说明。');
  const scalpStartTime = scalpData[0].candles[12_960].time;
  const trendFrom = trendData[0].candles.findIndex(c => c.time >= scalpStartTime);
  const trendCurve = combineEquityCurves(trendData.map(data =>
    evaluateSignalWindow(data.candles, data.configs[0].signals,
      trendFrom, bars, data.backtest).equityCurve));
  const scalpCurve = combineEquityCurves(pooled.get('D 三条件')!.curves);
  const correlation = equityReturnCorrelation(trendCurve, scalpCurve);
  console.log(`趋势/短线收益相关性（4H 对齐点）：` +
    `${correlation === null ? '无法计算' : correlation.toFixed(3)}`);
  const trendStats = curveStats(trendCurve);
  const scalpStats = curveStats(scalpCurve);
  console.log(`同期趋势E ${pct(trendStats.totalReturn)}（回撤${pct(trendStats.maxDrawdown)}）；` +
    `短线D ${pct(scalpStats.totalReturn)}（回撤${pct(scalpStats.maxDrawdown)}）`);
  for (const trendWeight of [1, 0.7, 0.5, 0.3, 0]) {
    const blended = blendEquityCurves([trendCurve, scalpCurve], [trendWeight, 1 - trendWeight]);
    const stats = curveStats(blended);
    console.log(`- 趋势${Math.round(trendWeight * 100)}%/短线${Math.round((1 - trendWeight) * 100)}%：` +
      `${pct(stats.totalReturn)}，回撤 ${pct(stats.maxDrawdown)}（${blended.length} 个对齐点）`);
  }
  // Full metric set for the headline configs.
  const trendHoldout = evaluateSignalWindow(trendData[0].candles,
    trendData[0].configs[0].signals, holdoutStart, bars, trendData[0].backtest);
  console.log(`BTC 趋势E holdout 指标：${metricsCell(summarise(trendHoldout))}`);
  console.log('\n注：holdout 已被观察，任何据此做的参数选择都无效；改进是否保留只看开发段样本外与消融。');
}

if (process.argv[1]?.endsWith('backtest-report-v4.ts')) {
  const bars = Number(process.argv[2] ?? 12_000);
  runBacktestReportV4(Number.isFinite(bars) && bars > 0 ? bars : 12_000).catch(error => {
    console.error(error instanceof Error ? error.message : error);
    process.exitCode = 1;
  });
}
