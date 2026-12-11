import type { Candle } from '../market-types.ts';

/** OKX public market data (no account, no keys).
 * Instruments: spot BTC-USDT / ETH-USDT / SOL-USDT, swaps BTC-USDT-SWAP etc. */

/** OKX global Regular-tier fees, verified against OKX fee schedule
 * summaries on 2026-12-11. Regional schedules differ (EEA/US higher);
 * backtests state the assumption explicitly. */
export const OKX_FEES = Object.freeze({
  spotMakerBps: 8,    // 0.08%
  spotTakerBps: 10,   // 0.10%
  swapMakerBps: 2,    // 0.02%
  swapTakerBps: 5,    // 0.05%
});

export function okxSpotInstId(symbol: string): string {
  return `${symbol.replace(/USDT$/, '')}-USDT`;
}

export function okxSwapInstId(symbol: string): string {
  return `${okxSpotInstId(symbol)}-SWAP`;
}

type FetchLike = (url: string) => Promise<{
  ok: boolean; status: number; json: () => Promise<unknown>;
}>;

/** Paginate OKX history-candles backwards. OKX returns at most 100 bars
 * per request; `after` pages to older bars. Returns closed bars only,
 * ascending, deduped. Stops when the venue runs out of history, so the
 * actual length may be below `totalBars` — callers must report it. */
export async function fetchOkxHistoryCandles(
  instId: string,
  bar: string,
  totalBars: number,
  fetchImpl: FetchLike = fetch as FetchLike,
): Promise<Candle[]> {
  const bars: Candle[] = [];
  let after: number | undefined;
  while (bars.length < totalBars) {
    const url = 'https://www.okx.com/api/v5/market/history-candles' +
      `?instId=${instId}&bar=${bar}&limit=100` + (after ? `&after=${after}` : '');
    const response = await fetchImpl(url);
    if (!response.ok) throw new Error(`OKX history-candles ${instId}: HTTP ${response.status}`);
    const payload = await response.json() as { code: string; data?: string[][] };
    const rows = payload.data ?? [];
    if (payload.code !== '0' || rows.length === 0) break;
    for (const row of rows) {
      // [ts, open, high, low, close, volume, volCcy, volCcyQuote, confirm]
      bars.push({
        time: Math.floor(Number(row[0]) / 1000),
        open: Number(row[1]), high: Number(row[2]), low: Number(row[3]),
        close: Number(row[4]), volume: Number(row[5]),
        closed: row[8] === '1',
      });
    }
    const oldest = Math.min(...rows.map(r => Number(r[0])));
    if (after !== undefined && oldest >= after) break;
    after = oldest;
  }
  const deduped = [...new Map(
    bars.filter(b => b.closed && Number.isFinite(b.close)).map(b => [b.time, b]),
  ).values()].sort((a, b) => a.time - b.time);
  return deduped.slice(-totalBars);
}

/** Latest OKX candles (for paper trading). `bar` uses OKX notation: 4H, 5m. */
export async function fetchOkxCandles(
  instId: string,
  bar: string,
  limit: number,
  fetchImpl: FetchLike = fetch as FetchLike,
): Promise<Candle[]> {
  const url = `https://www.okx.com/api/v5/market/candles?instId=${instId}&bar=${bar}&limit=${limit}`;
  const response = await fetchImpl(url);
  if (!response.ok) throw new Error(`OKX candles ${instId}: HTTP ${response.status}`);
  const payload = await response.json() as { code: string; data?: string[][] };
  if (payload.code !== '0') throw new Error(`OKX candles ${instId}: code ${payload.code}`);
  return (payload.data ?? []).map(row => ({
    time: Math.floor(Number(row[0]) / 1000),
    open: Number(row[1]), high: Number(row[2]), low: Number(row[3]),
    close: Number(row[4]), volume: Number(row[5]),
    closed: row[8] === '1',
  })).sort((a, b) => a.time - b.time);
}

import type { FundingRatePoint, OpenInterestPoint, PerpDataResult } from './perp.ts';

function perpResult<T extends { time: number }>(
  points: T[], source: string, warnings: string[],
): PerpDataResult<T> {
  const byTime = new Map<number, T>();
  for (const point of points) byTime.set(point.time, point);
  const sorted = [...byTime.values()].sort((a, b) => a.time - b.time);
  return {
    points: sorted, source, warnings,
    from: sorted.length ? sorted[0].time : null,
    to: sorted.length ? sorted[sorted.length - 1].time : null,
  };
}

/** OKX swap funding-rate history. The public endpoint caps history at
 * roughly the last 3 months (~281 periods); callers needing longer cost
 * history merge this over an archive series and label both sources. */
export async function fetchOkxFundingHistory(
  symbol: string,
  fetchImpl: FetchLike = fetch as FetchLike,
): Promise<PerpDataResult<FundingRatePoint>> {
  const instId = okxSwapInstId(symbol);
  const points: FundingRatePoint[] = [];
  let after: number | undefined;
  for (let page = 0; page < 20; page++) {
    const url = `https://www.okx.com/api/v5/public/funding-rate-history?instId=${instId}&limit=100` +
      (after ? `&after=${after}` : '');
    const response = await fetchImpl(url);
    if (!response.ok) throw new Error(`OKX funding-rate-history ${instId}: HTTP ${response.status}`);
    const payload = await response.json() as {
      code: string; data?: { fundingTime: string; fundingRate: string }[];
    };
    const rows = payload.data ?? [];
    if (payload.code !== '0' || rows.length === 0) break;
    for (const row of rows) {
      points.push({
        time: Math.floor(Number(row.fundingTime) / 1000),
        rate: Number(row.fundingRate),
      });
    }
    const oldest = Math.min(...rows.map(r => Number(r.fundingTime)));
    if (after !== undefined && oldest >= after) break;
    after = oldest;
  }
  return perpResult(
    points.filter(p => Number.isFinite(p.rate)), 'okx-swap',
    ['OKX 资金费率公开历史上限约 3 个月'],
  );
}

/** OKX open-interest history (rubik, 1H, roughly the last month). */
export async function fetchOkxOpenInterest(
  symbol: string,
  fetchImpl: FetchLike = fetch as FetchLike,
): Promise<PerpDataResult<OpenInterestPoint>> {
  const base = symbol.replace(/USDT$/, '');
  const url = `https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume?ccy=${base}&period=1H`;
  const response = await fetchImpl(url);
  if (!response.ok) throw new Error(`OKX open-interest ${base}: HTTP ${response.status}`);
  const payload = await response.json() as { code: string; data?: string[][] };
  const rows = payload.data ?? [];
  if (payload.code !== '0' || rows.length === 0) {
    return perpResult([], 'okx-rubik-1h', ['OKX 持仓量无数据']);
  }
  return perpResult(rows.map(r => ({
    time: Math.floor(Number(r[0]) / 1000),
    openInterestUsd: Number(r[1]),
  })).filter(p => Number.isFinite(p.openInterestUsd)), 'okx-rubik-1h',
  ['OKX 持仓量公开历史约最近 1 个月']);
}

/** Merge funding series with primary (OKX) winning on overlapping times. */
export function mergeFundingPoints(
  primary: readonly FundingRatePoint[],
  fallback: readonly FundingRatePoint[],
): FundingRatePoint[] {
  const byTime = new Map<number, FundingRatePoint>();
  for (const point of fallback) byTime.set(point.time, point);
  for (const point of primary) byTime.set(point.time, point);
  return [...byTime.values()].sort((a, b) => a.time - b.time);
}

/** OKX rubik taker-volume history: aggressive buy share per bar.
 * Coverage is short (5m period returns roughly the last 2 days), so this
 * can only support a small-sample ablation, never a long backtest.
 * Rows are [ts, sellVol, buyVol] in base currency. */
export async function fetchOkxTakerBuyShare(
  symbol: string,
  period = '5m',
  fetchImpl: FetchLike = fetch as FetchLike,
): Promise<{ time: number; buyShare: number }[]> {
  const base = symbol.replace(/USDT$/, '');
  const url = `https://www.okx.com/api/v5/rubik/stat/taker-volume?ccy=${base}&instType=SPOT&period=${period}`;
  const response = await fetchImpl(url);
  if (!response.ok) throw new Error(`OKX taker-volume ${base}: HTTP ${response.status}`);
  const payload = await response.json() as { code: string; data?: string[][] };
  if (payload.code !== '0') throw new Error(`OKX taker-volume ${base}: code ${payload.code}`);
  return (payload.data ?? []).map(row => {
    const sell = Number(row[1]), buy = Number(row[2]);
    return {
      time: Math.floor(Number(row[0]) / 1000),
      buyShare: buy + sell > 0 ? buy / (buy + sell) : 0.5,
    };
  }).filter(point => Number.isFinite(point.buyShare))
    .sort((a, b) => a.time - b.time);
}
