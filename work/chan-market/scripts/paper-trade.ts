import { readFile, writeFile, mkdir } from 'node:fs/promises';
import { dirname, resolve } from 'node:path';
import type { Candle } from '../lib/market-types.ts';
import {
  createPaperAccount, deserializePaperState, paperEquity, processPaperBar,
  serializePaperState, type PaperState,
} from '../lib/strategy/paper.ts';
import { generateScalpSignals } from '../lib/strategy/scalp.ts';
import { generateTrendSignals } from '../lib/strategy/trend.ts';

/** Paper trading runner. Virtual funds only — public market data, no
 * exchange account, no API keys, no real orders.
 *
 * Usage:
 *   node --experimental-strip-types scripts/paper-trade.ts [--dry-run] [--state PATH]
 * Defaults: BTCUSDT/ETHUSDT/SOLUSDT, trend strategy on 4h bars places
 * simulated orders, scalp signals on 5m bars are only logged.
 * Run it periodically (e.g. hourly); it processes bars closed since the
 * last run and persists state to a local JSON file. */

const SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'] as const;
const API = 'https://data-api.binance.vision/api/v3/klines';

interface PortfolioFile {
  version: 1;
  accounts: Record<string, string>; // symbol -> serialised PaperState
  scalpSignalLog: { symbol: string; time: number; direction: string; reasons: string[] }[];
}

async function fetchKlines(symbol: string, interval: string, limit: number): Promise<Candle[]> {
  const url = `${API}?symbol=${symbol}&interval=${interval}&limit=${limit}`;
  const response = await fetch(url);
  if (!response.ok) throw new Error(`Binance public klines ${symbol} ${interval}: HTTP ${response.status}`);
  const rows = await response.json() as unknown[][];
  const now = Date.now();
  return rows.map(row => ({
    time: Math.floor(Number(row[0]) / 1000),
    open: Number(row[1]), high: Number(row[2]), low: Number(row[3]),
    close: Number(row[4]), volume: Number(row[5]),
    closed: Number(row[6]) < now,
  }));
}

async function loadPortfolio(path: string): Promise<PortfolioFile> {
  try {
    const parsed = JSON.parse(await readFile(path, 'utf8')) as PortfolioFile;
    if (parsed.version === 1 && parsed.accounts) return parsed;
  } catch { /* first run */ }
  return { version: 1, accounts: {}, scalpSignalLog: [] };
}

export async function runPaperTrade(args: string[]): Promise<void> {
  const dryRun = args.includes('--dry-run');
  const stateArg = args.find(a => a.startsWith('--state='))?.slice('--state='.length);
  const statePath = resolve(stateArg ?? 'paper-state.json');
  const portfolio = await loadPortfolio(statePath);
  let combinedEquity = 0;
  let combinedInitial = 0;

  for (const symbol of SYMBOLS) {
    let state: PaperState = portfolio.accounts[symbol]
      ? deserializePaperState(portfolio.accounts[symbol])
      : createPaperAccount({ symbol });
    const bars4h = await fetchKlines(symbol, '4h', 300);
    const closed = bars4h.filter(b => b.closed);
    const signals = generateTrendSignals(closed);
    const signalByIndex = new Map(signals.map(s => [s.index, s]));
    // First run starts from the latest closed bar; later runs catch up on
    // every bar closed since the previous run.
    const toProcess = state.lastBarTime === 0
      ? closed.slice(-1)
      : closed.filter(b => b.time > state.lastBarTime);
    for (const bar of toProcess) {
      const index = closed.indexOf(bar);
      const out = processPaperBar(state, bar, signalByIndex.get(index) ?? null);
      state = out.state;
      for (const event of out.events) console.log(`[${symbol}] ${event}`);
    }

    // 5m scalp signals are recorded for review, never traded by default.
    const bars5m = await fetchKlines(symbol, '5m', 200);
    const scalp = generateScalpSignals(bars5m.filter(b => b.closed));
    const latest = scalp.at(-1);
    if (latest && !portfolio.scalpSignalLog.some(e => e.symbol === symbol && e.time === latest.time)) {
      portfolio.scalpSignalLog.push({
        symbol, time: latest.time, direction: latest.direction, reasons: latest.reasons,
      });
      console.log(`[${symbol}] 短线信号(仅记录) ${latest.direction} ${new Date(latest.time * 1000).toISOString()} ${latest.reasons.join('; ')}`);
    }

    const mark = closed.at(-1)?.close;
    const equity = paperEquity(state, mark);
    combinedEquity += equity;
    combinedInitial += state.config.initialEquity;
    const drawdown = state.peakEquity > 0 ? (state.peakEquity - equity) / state.peakEquity : 0;
    console.log(
      `[${symbol}] 模拟权益 ${equity.toFixed(2)} 持仓 ${state.position ? state.position.direction : '无'} ` +
      `已平仓 ${state.trades.length} 笔 当前回撤 ${(drawdown * 100).toFixed(2)}%`,
    );
    portfolio.accounts[symbol] = serializePaperState(state);
  }

  console.log(
    `组合模拟权益 ${combinedEquity.toFixed(2)} / 初始 ${combinedInitial.toFixed(2)} ` +
    `(${(combinedEquity / combinedInitial * 100 - 100).toFixed(2)}%)。` +
    '注意 BTC/ETH/SOL 相关性高，组合回撤不能按单标的简单平均。',
  );
  if (dryRun) {
    console.log('dry-run: 未写入状态文件。');
    return;
  }
  await mkdir(dirname(statePath), { recursive: true });
  await writeFile(statePath, JSON.stringify(portfolio, null, 2));
  console.log(`状态已保存到 ${statePath}`);
}

if (process.argv[1]?.endsWith('paper-trade.ts')) {
  runPaperTrade(process.argv.slice(2)).catch(error => {
    console.error(error instanceof Error ? error.message : error);
    process.exitCode = 1;
  });
}
