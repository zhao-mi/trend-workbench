import type { Candle } from '../lib/market-types.ts';
import type { BacktestParams } from '../lib/strategy/backtest.ts';
import { generateEnsembleTrendSignals } from '../lib/strategy/ensemble.ts';
import {
  fetchFundingHistoryArchive, filterSignalsByPerpContext,
} from '../lib/strategy/perp.ts';
import {
  fetchOkxFundingHistory, fetchOkxHistoryCandles, fetchOkxOpenInterest,
  mergeFundingPoints, okxSpotInstId, OKX_FEES,
} from '../lib/strategy/okx-data.ts';
import {
  btcDirectionLookup, cappedSymbolRisk, combineEquityCurves, gateAltSignalsByBtc,
} from '../lib/strategy/portfolio.ts';
import { classifyRegimes, performanceByRegime } from '../lib/strategy/regime.ts';
import { generateTrendSignals } from '../lib/strategy/trend.ts';
import type { StrategySignal } from '../lib/strategy/types.ts';
import {
  evaluateSignalWindow, nestedWalkForward, parameterSensitivity, splitHoldout,
  summarise, type SignalConfig,
} from '../lib/strategy/validation.ts';

/** Second-iteration robustness report.
 * Protocol (fixed before looking at holdout):
 * - Long Binance spot 4h history (target 12000 bars/symbol), common window.
 * - Final 15% is an untouched holdout, evaluated exactly once at the end.
 * - Development segment: nested walk-forward ablation of fixed configs.
 * - Funding cost (OKX/Binance perp) is charged in every backtest.
 * Research only; past performance does not guarantee future results. */

const SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'] as const;
// OKX global Regular tier: swap taker 0.05% = 5bps (spot taker 0.10%).
// Trend long/short is a perpetual strategy, so the swap taker fee applies.
const BACKTEST: BacktestParams = {
  feeBps: OKX_FEES.swapTakerBps, slippageBps: 2, riskFraction: 0.01, periodsPerYear: 365 * 6,
};
const pct = (v: number) => `${(v * 100).toFixed(2)}%`;
const date = (time: number) => new Date(time * 1000).toISOString().slice(0, 10);

async function fetchHistory(symbol: string, totalBars: number): Promise<Candle[]> {
  return fetchOkxHistoryCandles(okxSpotInstId(symbol), '4H', totalBars);
}

interface SymbolData {
  symbol: string;
  candles: Candle[];
  configs: SignalConfig[];
  gatedSignals: StrategySignal[];
  fundingSource: string;
  fundingCoverage: string;
  oiSource: string;
  oiCoverage: string;
  backtest: BacktestParams;
}

export async function runBacktestReportV2(totalBars = 12_000): Promise<void> {
  const raw = new Map<string, Candle[]>();
  for (const symbol of SYMBOLS) raw.set(symbol, await fetchHistory(symbol, totalBars));
  // Common timestamp window so portfolio curves align bar-for-bar.
  const commonTimes = new Set(raw.get(SYMBOLS[0])!.map(c => c.time));
  for (const symbol of SYMBOLS.slice(1)) {
    const times = new Set(raw.get(symbol)!.map(c => c.time));
    for (const time of commonTimes) if (!times.has(time)) commonTimes.delete(time);
  }
  const aligned = new Map(SYMBOLS.map(symbol => [
    symbol,
    raw.get(symbol)!.filter(c => commonTimes.has(c.time)),
  ]));
  const bars = aligned.get(SYMBOLS[0])!.length;
  const { holdoutStart } = splitHoldout(aligned.get(SYMBOLS[0])!, 0.15);
  console.log(`数据源 OKX 现货 4H（手续费假设 OKX 永续 taker ${OKX_FEES.swapTakerBps}bps/边 + 滑点 2bps）；共同窗口 ${bars} 根 4h K 线，${date(aligned.get(SYMBOLS[0])![0].time)} ~ ` +
    `${date(aligned.get(SYMBOLS[0])!.at(-1)!.time)}；开发段 ${holdoutStart} 根，` +
    `holdout ${bars - holdoutStart} 根（${date(aligned.get(SYMBOLS[0])![holdoutStart].time)} 起，最后评估一次）`);

  const btcDirection = btcDirectionLookup(aligned.get('BTCUSDT')!);
  const symbolData: SymbolData[] = [];
  for (const symbol of SYMBOLS) {
    const candles = aligned.get(symbol)!;
    // OKX first; its funding history caps at ~3 months, so long-run cost
    // history merges OKX (primary, wins overlaps) over the Binance Vision
    // archive. Sources are labelled separately in the report.
    const okxFunding = await fetchOkxFundingHistory(symbol).catch(error => ({
      points: [], source: 'okx-swap', from: null, to: null,
      warnings: [`OKX 资金费率不可用（${error instanceof Error ? error.message : error}）`],
    }));
    const archiveFunding = await fetchFundingHistoryArchive(symbol, candles[0].time);
    const fundingPoints = mergeFundingPoints(okxFunding.points, archiveFunding.points)
      .filter(point => point.time >= candles[0].time);
    const funding = {
      points: fundingPoints,
      source: `okx-swap(近3月)+binance-vision-archive(长历史)`,
      from: fundingPoints.length ? fundingPoints[0].time : null,
      to: fundingPoints.length ? fundingPoints[fundingPoints.length - 1].time : null,
      warnings: [...okxFunding.warnings, ...archiveFunding.warnings],
    };
    const oi = await fetchOkxOpenInterest(symbol).catch(error => ({
      points: [], source: 'okx-rubik-1h', from: null, to: null,
      warnings: [`OKX 持仓量不可用（${error instanceof Error ? error.message : error}）`],
    }));
    for (const warning of [...funding.warnings, ...oi.warnings]) {
      console.log(`  [${symbol}] ${warning}`);
    }
    const ensemble = generateEnsembleTrendSignals(candles);
    const ensembleAdx = generateEnsembleTrendSignals(candles, undefined, { minAdx: 20 });
    const ensembleRegime = generateEnsembleTrendSignals(
      candles, undefined, { minAdx: 20, maxVolatilityPercentile: 90 },
    );
    const ensemblePerp = filterSignalsByPerpContext(
      ensembleRegime, funding.points, oi.points,
      { maxAbsFundingRate: 0.001, maxOiChangeFraction: 0.2 },
    );
    const configs: SignalConfig[] = [
      { name: 'A 基线单参数', signals: generateTrendSignals(candles) },
      { name: 'B 参数集成', signals: ensemble },
      { name: 'C 集成+ADX过滤', signals: ensembleAdx },
      { name: 'D 集成+ADX+波动分位', signals: ensembleRegime },
      { name: 'E D+资金费率/OI过滤', signals: ensemblePerp },
    ];
    symbolData.push({
      symbol, candles, configs,
      gatedSignals: gateAltSignalsByBtc(symbol, ensemblePerp, btcDirection),
      fundingSource: funding.source,
      fundingCoverage: funding.from
        ? `${date(funding.from)}~${date(funding.to!)}（${funding.points.length} 期）` : '无',
      oiSource: oi.source,
      oiCoverage: oi.from
        ? `${date(oi.from)}~${date(oi.to!)}（${oi.points.length} 点）` : '无',
      backtest: { ...BACKTEST, fundingRates: funding.points },
    });
    console.log(`${symbol}: 资金费率 ${funding.source} ${symbolData.at(-1)!.fundingCoverage}；` +
      `持仓量 ${oi.source} ${symbolData.at(-1)!.oiCoverage}`);
  }

  // ---- Development segment: nested walk-forward ablation ----
  const devEnd = holdoutStart;
  const portfolioFoldCurves: Record<string, { time: number; equity: number }[][]> = {
    E: [], F: [],
  };
  for (const data of symbolData) {
    const devCandles = data.candles.slice(0, devEnd);
    const report = nestedWalkForward(devCandles, data.configs, {
      outerTrainBars: 3600, outerTestBars: 900,
      innerTrainBars: 1800, innerTestBars: 450,
      backtest: data.backtest,
    });
    console.log(`\n## ${data.symbol} 开发段嵌套 walk-forward（${report.folds.length} 折外层）`);
    console.log('| 配置 | 样本外复合 | 交易 | 胜率 | 最差折回撤 |');
    console.log('|---|---|---|---|---|');
    for (const row of report.configOutOfSample) {
      console.log(`| ${row.name} | ${pct(row.compoundedReturn)} | ${row.trades} | ` +
        `${pct(row.winRate)} | ${pct(row.worstFoldDrawdown)} |`);
    }
    console.log(`内层选参的样本外复合 ${pct(report.chosenOutOfSampleReturn)}` +
      `（${report.chosenTrades} 笔）；各折选择: ${report.folds.map(f => f.chosenConfig).join(', ')}`);

    // Regime attribution from outer-fold trades of config E.
    const regimes = classifyRegimes(data.candles);
    const outerTrades = report.folds.flatMap(fold => {
      const result = evaluateSignalWindow(
        data.candles, data.configs[4].signals, fold.testStart, fold.testEnd, data.backtest,
      );
      return result.trades.map(t => ({ ...t, signalIndex: t.signalIndex + fold.testStart }));
    });
    console.log('市场阶段归因（配置 E，外层样本外交易；阶段标签为因果指标）：');
    for (const row of performanceByRegime(regimes.slice(0, devEnd), outerTrades)) {
      console.log(`- ${row.regime}: ${row.bars} 根，${row.trades} 笔，胜率 ${pct(row.winRate)}，` +
        `净盈亏 ${row.netPnl.toFixed(0)}（单标的账户口径）`);
    }

    // Portfolio fold curves for E vs F (BTC gate + capped risk).
    const cappedRisk = cappedSymbolRisk(0.01, SYMBOLS.length, {
      maxTotalRiskFraction: 0.015, maxSymbolRiskFraction: 0.01,
    });
    for (const fold of report.folds) {
      portfolioFoldCurves.E.push(evaluateSignalWindow(
        data.candles, data.configs[4].signals, fold.testStart, fold.testEnd, data.backtest,
      ).equityCurve);
      portfolioFoldCurves.F.push(evaluateSignalWindow(
        data.candles, data.gatedSignals, fold.testStart, fold.testEnd,
        { ...data.backtest, riskFraction: cappedRisk },
      ).equityCurve);
    }

    const sensitivity = parameterSensitivity(
      devCandles, { fastEmaPeriod: 20, slowEmaPeriod: 50, donchianPeriod: 20 }, data.backtest,
    );
    const cliffs = sensitivity.filter(r => r.cliff).map(r => r.parameter);
    console.log(`参数敏感性（开发段，±20%）：断崖参数 ${cliffs.length ? cliffs.join(', ') : '无'}`);
  }

  for (const [label, curves] of Object.entries(portfolioFoldCurves)) {
    // curves are symbol-major; regroup by fold and compound across folds.
    const foldCount = curves.length / SYMBOLS.length;
    let equity = 1, peak = 1, maxDd = 0;
    for (let fold = 0; fold < foldCount; fold++) {
      const foldCurves = SYMBOLS.map((_, s) => curves[s * foldCount + fold]);
      const combined = combineEquityCurves(foldCurves);
      const foldReturn = combined.at(-1)!.equity / combined[0].equity;
      equity *= foldReturn;
      for (const point of combined) {
        const scaled = (equity / foldReturn) * (point.equity / combined[0].equity);
        peak = Math.max(peak, scaled);
        maxDd = Math.max(maxDd, (peak - scaled) / peak);
      }
    }
    console.log(`\n组合 ${label === 'E' ? 'E 等权' : 'F E+BTC门控+组合风险上限'} ` +
      `开发段样本外复合 ${pct(equity - 1)}，组合最大回撤 ${pct(maxDd)}`);
  }

  // ---- Holdout: evaluated exactly once, no tuning afterwards ----
  console.log(`\n## Holdout（最后 ${bars - holdoutStart} 根，${date(aligned.get(SYMBOLS[0])![holdoutStart].time)} 起，只评估一次）`);
  console.log('| 标的 | A 基线收益 | A 回撤/胜率/交易 | E 改进版收益 | E 回撤/胜率/交易 |');
  console.log('|---|---|---|---|---|');
  const holdoutCurvesE: { time: number; equity: number }[][] = [];
  const holdoutCurvesF: { time: number; equity: number }[][] = [];
  const cappedRisk = cappedSymbolRisk(0.01, SYMBOLS.length, {
    maxTotalRiskFraction: 0.015, maxSymbolRiskFraction: 0.01,
  });
  for (const data of symbolData) {
    const baseline = evaluateSignalWindow(
      data.candles, data.configs[0].signals, holdoutStart, bars, data.backtest,
    );
    const improved = evaluateSignalWindow(
      data.candles, data.configs[4].signals, holdoutStart, bars, data.backtest,
    );
    const gated = evaluateSignalWindow(
      data.candles, data.gatedSignals, holdoutStart, bars,
      { ...data.backtest, riskFraction: cappedRisk },
    );
    holdoutCurvesE.push(improved.equityCurve);
    holdoutCurvesF.push(gated.equityCurve);
    const a = summarise(baseline), e = summarise(improved);
    console.log(`| ${data.symbol} | ${pct(a.totalReturn)} | ${pct(a.maxDrawdown)}/${pct(a.winRate)}/${a.tradeCount} ` +
      `| ${pct(e.totalReturn)} | ${pct(e.maxDrawdown)}/${pct(e.winRate)}/${e.tradeCount} |`);
  }
  for (const [label, curves] of [['E 等权', holdoutCurvesE], ['F BTC门控+风险上限', holdoutCurvesF]] as const) {
    const combined = combineEquityCurves(curves);
    let peak = -Infinity, maxDd = 0;
    for (const point of combined) {
      peak = Math.max(peak, point.equity);
      maxDd = Math.max(maxDd, (peak - point.equity) / peak);
    }
    console.log(`组合 ${label} holdout 收益 ${pct(combined.at(-1)!.equity / combined[0].equity - 1)}，` +
      `最大回撤 ${pct(maxDd)}`);
  }
  console.log('\n注：holdout 结果不得用于回头调参；如需再改策略，应等待新数据积累新的未触碰段。');
}

if (process.argv[1]?.endsWith('backtest-report-v2.ts')) {
  const bars = Number(process.argv[2] ?? 12_000);
  runBacktestReportV2(Number.isFinite(bars) && bars > 0 ? bars : 12_000).catch(error => {
    console.error(error instanceof Error ? error.message : error);
    process.exitCode = 1;
  });
}
