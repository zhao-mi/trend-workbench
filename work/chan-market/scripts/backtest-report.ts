import type { Candle } from '../lib/market-types.ts';
import { parameterSensitivity, walkForwardTrend } from '../lib/strategy/validation.ts';
import type { TrendStrategyParams } from '../lib/strategy/trend.ts';

/** Walk-forward backtest report on public Binance spot klines.
 * Usage: node --experimental-strip-types scripts/backtest-report.ts [bars]
 * Research only: past performance does not guarantee future results. */

const SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'] as const;
const API = 'https://data-api.binance.vision/api/v3/klines';
const GRID: TrendStrategyParams[] = [
  { fastEmaPeriod: 10, slowEmaPeriod: 30, donchianPeriod: 15 },
  { fastEmaPeriod: 20, slowEmaPeriod: 50, donchianPeriod: 20 },
  { fastEmaPeriod: 30, slowEmaPeriod: 80, donchianPeriod: 30 },
  { fastEmaPeriod: 20, slowEmaPeriod: 50, donchianPeriod: 20, atrStopMultiple: 3, targetRMultiple: 3 },
];

async function fetchHistory(symbol: string, interval: string, totalBars: number): Promise<Candle[]> {
  const bars: Candle[] = [];
  let endTime: number | undefined;
  while (bars.length < totalBars) {
    const limit = Math.min(1000, totalBars - bars.length);
    const url = `${API}?symbol=${symbol}&interval=${interval}&limit=${limit}` +
      (endTime ? `&endTime=${endTime}` : '');
    const response = await fetch(url);
    if (!response.ok) throw new Error(`Binance public klines ${symbol}: HTTP ${response.status}`);
    const rows = await response.json() as unknown[][];
    if (rows.length === 0) break;
    const batch = rows.map(row => ({
      time: Math.floor(Number(row[0]) / 1000),
      open: Number(row[1]), high: Number(row[2]), low: Number(row[3]),
      close: Number(row[4]), volume: Number(row[5]),
      closed: Number(row[6]) < Date.now(),
    })).filter(b => b.closed);
    bars.unshift(...batch);
    endTime = Number(rows[0][0]) - 1;
    if (rows.length < limit) break;
  }
  return bars.slice(-totalBars);
}

const pct = (v: number) => `${(v * 100).toFixed(2)}%`;

export async function runBacktestReport(totalBars = 3000): Promise<void> {
  const foldReturns: number[][] = [];
  for (const symbol of SYMBOLS) {
    const candles = await fetchHistory(symbol, '4h', totalBars);
    const from = new Date(candles[0].time * 1000).toISOString().slice(0, 10);
    const to = new Date(candles.at(-1)!.time * 1000).toISOString().slice(0, 10);
    const report = walkForwardTrend(candles, GRID, {
      trainBars: 900, testBars: 300, stepBars: 300,
      backtest: { feeBps: 5, slippageBps: 2, riskFraction: 0.01, periodsPerYear: 365 * 6 },
    });
    foldReturns.push(report.folds.map(f => f.outOfSample.totalReturn));
    console.log(`\n## ${symbol} 4h（${candles.length} 根，${from} ~ ${to}）`);
    console.log('| 折 | 样本内收益 | 样本外收益 | 样本外回撤 | 样本外夏普 | 样本外胜率 | 样本外交易 |');
    console.log('|---|---|---|---|---|---|---|');
    for (const fold of report.folds) {
      console.log(
        `| ${fold.fold} | ${pct(fold.inSample.totalReturn)} | ${pct(fold.outOfSample.totalReturn)} | ` +
        `${pct(fold.outOfSample.maxDrawdown)} | ${fold.outOfSample.sharpe.toFixed(2)} | ` +
        `${pct(fold.outOfSample.winRate)} | ${fold.outOfSample.tradeCount} |`,
      );
    }
    console.log(
      `汇总: 样本外复合收益 ${pct(report.outOfSampleReturn)}，交易 ${report.outOfSampleTrades} 次，` +
      `胜率 ${pct(report.outOfSampleWinRate)}，最差折回撤 ${pct(report.worstFoldDrawdown)}，` +
      `样本内平均 ${pct(report.meanInSampleReturn)} vs 样本外平均 ${pct(report.meanOutOfSampleReturn)}`,
    );
    for (const warning of report.overfitWarnings) console.log(`⚠️ 过拟合风险: ${warning}`);

    const sensitivity = parameterSensitivity(candles, GRID[1],
      { feeBps: 5, slippageBps: 2, riskFraction: 0.01, periodsPerYear: 365 * 6 });
    console.log('参数敏感性（全样本诊断，±20%）:');
    for (const row of sensitivity) {
      console.log(
        `- ${row.parameter}=${row.baseValue}: 基准 ${pct(row.base.totalReturn)}，` +
        `低 ${row.lowValue} → ${pct(row.low.totalReturn)}，高 ${row.highValue} → ${pct(row.high.totalReturn)}` +
        `${row.cliff ? ' ⚠️ 断崖' : ''}`,
      );
    }
  }

  // Equal-weight portfolio across symbols, rebalanced each fold. Symbols are
  // highly correlated, so portfolio drawdown is computed from the combined
  // equity path, never by averaging single-symbol drawdowns.
  const foldCount = Math.min(...foldReturns.map(r => r.length));
  let equity = 1, peak = 1, maxDd = 0;
  for (let fold = 0; fold < foldCount; fold++) {
    const mean = foldReturns.reduce((sum, r) => sum + r[fold], 0) / foldReturns.length;
    equity *= 1 + mean;
    peak = Math.max(peak, equity);
    maxDd = Math.max(maxDd, (peak - equity) / peak);
  }
  console.log(
    `\n## 组合（BTC/ETH/SOL 等权，每折再平衡）\n` +
    `样本外复合收益 ${pct(equity - 1)}，组合最大回撤（折粒度）${pct(maxDd)}。` +
    '三者相关性高，分散效果有限。',
  );
}

if (process.argv[1]?.endsWith('backtest-report.ts')) {
  const bars = Number(process.argv[2] ?? 3000);
  runBacktestReport(Number.isFinite(bars) && bars > 0 ? bars : 3000).catch(error => {
    console.error(error instanceof Error ? error.message : error);
    process.exitCode = 1;
  });
}
