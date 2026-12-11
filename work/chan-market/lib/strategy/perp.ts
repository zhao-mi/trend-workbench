import type { StrategySignal } from './types.ts';

/** Perpetual-market context: funding rates and open interest.
 * Times are epoch seconds. Rates are fractions (0.0001 = 0.01% per period). */
export interface FundingRatePoint { time: number; rate: number }
export interface OpenInterestPoint { time: number; openInterestUsd: number }

export interface PerpDataResult<T> {
  points: T[];
  source: string;
  /** Coverage window actually returned; empty when points is empty. */
  from: number | null;
  to: number | null;
  warnings: string[];
}

type FetchLike = (url: string) => Promise<{ ok: boolean; status: number; json: () => Promise<unknown> }>;

/** Last point at or before `time` (binary search), or null. Causal: a
 * signal at bar close may only use perp data stamped up to that close. */
export function lastAtOrBefore<T extends { time: number }>(
  points: readonly T[], time: number,
): T | null {
  let lo = 0, hi = points.length - 1, found: T | null = null;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (points[mid].time <= time) { found = points[mid]; lo = mid + 1; }
    else hi = mid - 1;
  }
  return found;
}

export interface PerpFilterOptions {
  /** Drop longs when funding exceeds this (crowded long pays to hold) and
   * shorts when funding is below the negative mirror. Default 0.001 (0.1%). */
  maxAbsFundingRate?: number;
  /** Drop signals when OI changed by more than this fraction over the
   * lookback (liquidation cascades / crowded unwinds). Default off. */
  maxOiChangeFraction?: number | null;
  oiLookbackSeconds?: number; // default 24h
}

/** Filter signals by extreme funding / OI jumps. Missing data never blocks
 * a signal (graceful degradation); coverage must be reported by callers. */
export function filterSignalsByPerpContext(
  signals: readonly StrategySignal[],
  funding: readonly FundingRatePoint[],
  openInterest: readonly OpenInterestPoint[] = [],
  options: PerpFilterOptions = {},
): StrategySignal[] {
  const maxAbsFunding = options.maxAbsFundingRate ?? 0.001;
  const maxOiChange = options.maxOiChangeFraction ?? null;
  const oiLookback = options.oiLookbackSeconds ?? 86_400;
  return signals.filter(signal => {
    const fundingPoint = lastAtOrBefore(funding, signal.time);
    if (fundingPoint) {
      if (signal.direction === 'long' && fundingPoint.rate > maxAbsFunding) return false;
      if (signal.direction === 'short' && fundingPoint.rate < -maxAbsFunding) return false;
    }
    if (maxOiChange !== null && openInterest.length > 0) {
      const now = lastAtOrBefore(openInterest, signal.time);
      const before = lastAtOrBefore(openInterest, signal.time - oiLookback);
      if (now && before && before.openInterestUsd > 0) {
        const change = Math.abs(now.openInterestUsd / before.openInterestUsd - 1);
        if (change > maxOiChange) return false;
      }
    }
    return true;
  });
}

function result<T extends { time: number }>(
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

/** Funding-rate history. Tries Binance futures public API first, falls back
 * to OKX swap history (Binance futures is geo-restricted in some regions).
 * Paginates backwards until `sinceSeconds` or the venue stops returning
 * older rows. Never throws on venue failure: returns what it has plus
 * warnings so reports can state coverage honestly. */
export async function fetchFundingHistory(
  symbol: string,
  sinceSeconds: number,
  fetchImpl: FetchLike = fetch as FetchLike,
): Promise<PerpDataResult<FundingRatePoint>> {
  const warnings: string[] = [];
  // Binance USD-M futures.
  try {
    const points: FundingRatePoint[] = [];
    let endTime = Date.now();
    for (let page = 0; page < 40; page++) {
      const url = `https://fapi.binance.com/fapi/v1/fundingRate?symbol=${symbol}` +
        `&limit=1000&startTime=${sinceSeconds * 1000}&endTime=${endTime}`;
      const response = await fetchImpl(url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const rows = await response.json() as { fundingTime: number; fundingRate: string }[];
      if (!Array.isArray(rows) || rows.length === 0) break;
      for (const row of rows) {
        points.push({ time: Math.floor(row.fundingTime / 1000), rate: Number(row.fundingRate) });
      }
      const oldest = Math.min(...rows.map(r => r.fundingTime));
      if (oldest <= sinceSeconds * 1000 || rows.length < 1000) break;
      endTime = oldest - 1;
    }
    const usable = points.filter(p => Number.isFinite(p.rate) && p.time >= sinceSeconds);
    if (usable.length > 0) return result(usable, 'binance-futures', warnings);
    warnings.push('Binance 期货资金费率无数据，尝试 Binance Vision 归档');
  } catch (error) {
    warnings.push(`Binance 期货资金费率不可用（${error instanceof Error ? error.message : error}），尝试 Binance Vision 归档`);
  }
  const archive = await fetchFundingHistoryArchive(symbol, sinceSeconds, fetchImpl as typeof fetch);
  if (archive.points.length > 0) {
    return { ...archive, warnings: [...warnings, ...archive.warnings] };
  }
  warnings.push('Binance Vision 归档无数据，尝试 OKX');
  // OKX swap fallback: instId BTC-USDT-SWAP, paginate with `after`.
  try {
    const base = symbol.replace(/USDT$/, '');
    const instId = `${base}-USDT-SWAP`;
    const points: FundingRatePoint[] = [];
    let after: number | undefined;
    for (let page = 0; page < 200; page++) {
      const url = `https://www.okx.com/api/v5/public/funding-rate-history?instId=${instId}&limit=100` +
        (after ? `&after=${after}` : '');
      const response = await fetchImpl(url);
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      const payload = await response.json() as {
        code: string;
        data?: { fundingTime: string; fundingRate: string }[];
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
      if (oldest <= sinceSeconds * 1000) break;
      if (after !== undefined && oldest >= after) break; // venue not advancing
      after = oldest;
    }
    const usable = points.filter(p => Number.isFinite(p.rate) && p.time >= sinceSeconds);
    return result(usable, 'okx-swap', warnings);
  } catch (error) {
    warnings.push(`OKX 资金费率不可用（${error instanceof Error ? error.message : error}）`);
    return result([], 'none', warnings);
  }
}

/** Open-interest history (USD). Binance futures hist is limited to ~30 days
 * and geo-restricted in some regions; OKX rubik 1H series is the fallback.
 * Coverage is typically far shorter than kline history — callers must
 * report it and treat missing OI as "filter inactive", not as zero. */
export async function fetchOpenInterestHistory(
  symbol: string,
  fetchImpl: FetchLike = fetch as FetchLike,
): Promise<PerpDataResult<OpenInterestPoint>> {
  const warnings: string[] = [];
  try {
    const url = 'https://fapi.binance.com/futures/data/openInterestHist' +
      `?symbol=${symbol}&period=4h&limit=500`;
    const response = await fetchImpl(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const rows = await response.json() as { timestamp: number; sumOpenInterestValue: string }[];
    if (Array.isArray(rows) && rows.length > 0) {
      return result(rows.map(r => ({
        time: Math.floor(r.timestamp / 1000),
        openInterestUsd: Number(r.sumOpenInterestValue),
      })).filter(p => Number.isFinite(p.openInterestUsd)), 'binance-futures', warnings);
    }
    warnings.push('Binance 持仓量无数据，尝试 OKX');
  } catch (error) {
    warnings.push(`Binance 持仓量不可用（${error instanceof Error ? error.message : error}），尝试 OKX`);
  }
  try {
    const base = symbol.replace(/USDT$/, '');
    const url = `https://www.okx.com/api/v5/rubik/stat/contracts/open-interest-volume?ccy=${base}&period=1H`;
    const response = await fetchImpl(url);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const payload = await response.json() as { code: string; data?: string[][] };
    const rows = payload.data ?? [];
    if (payload.code !== '0' || rows.length === 0) throw new Error('empty response');
    return result(rows.map(r => ({
      time: Math.floor(Number(r[0]) / 1000),
      openInterestUsd: Number(r[1]),
    })).filter(p => Number.isFinite(p.openInterestUsd)), 'okx-rubik-1h', warnings);
  } catch (error) {
    warnings.push(`OKX 持仓量不可用（${error instanceof Error ? error.message : error}）`);
    return result([], 'none', warnings);
  }
}

/** Parse Binance Vision monthly funding-rate CSV rows. */
export function parseFundingCsv(csv: string): FundingRatePoint[] {
  const points: FundingRatePoint[] = [];
  for (const line of csv.split('\n').slice(1)) {
    const [calcTime, , rate] = line.trim().split(',');
    const time = Math.floor(Number(calcTime) / 1000);
    const value = Number(rate);
    if (Number.isFinite(time) && Number.isFinite(value) && calcTime) {
      points.push({ time, rate: value });
    }
  }
  return points;
}

/** Extract the first file from a zip archive (stored or deflate) using the
 * platform DecompressionStream; no third-party dependency. */
export async function unzipFirstFile(buffer: ArrayBuffer): Promise<string> {
  const view = new DataView(buffer);
  if (view.getUint32(0, true) !== 0x04034b50) throw new Error('not a zip archive');
  const method = view.getUint16(8, true);
  const compressedSize = view.getUint32(18, true);
  const nameLength = view.getUint16(26, true);
  const extraLength = view.getUint16(28, true);
  const start = 30 + nameLength + extraLength;
  const compressed = buffer.slice(start, start + compressedSize);
  if (method === 0) return new TextDecoder().decode(compressed);
  if (method !== 8) throw new Error(`unsupported zip method ${method}`);
  const stream = new Blob([compressed]).stream()
    .pipeThrough(new DecompressionStream('deflate-raw'));
  return new Response(stream).text();
}

/** Long funding history from the Binance Vision public archive (monthly
 * zips). This reaches back years where the futures REST API is
 * geo-restricted and OKX history is capped at ~3 months. */
export async function fetchFundingHistoryArchive(
  symbol: string,
  sinceSeconds: number,
  fetchImpl: typeof fetch = fetch,
): Promise<PerpDataResult<FundingRatePoint>> {
  const warnings: string[] = [];
  const points: FundingRatePoint[] = [];
  const months: string[] = [];
  const cursor = new Date(sinceSeconds * 1000);
  cursor.setUTCDate(1);
  const now = new Date();
  while (cursor <= now) {
    months.push(`${cursor.getUTCFullYear()}-${String(cursor.getUTCMonth() + 1).padStart(2, '0')}`);
    cursor.setUTCMonth(cursor.getUTCMonth() + 1);
  }
  // Fetch months concurrently in small batches; order does not matter
  // because result() dedupes and sorts by time.
  for (let i = 0; i < months.length; i += 8) {
    await Promise.all(months.slice(i, i + 8).map(async month => {
      const url = 'https://data.binance.vision/data/futures/um/monthly/fundingRate/' +
        `${symbol}/${symbol}-fundingRate-${month}.zip`;
      try {
        const response = await fetchImpl(url);
        if (response.ok) {
          points.push(...parseFundingCsv(await unzipFirstFile(await response.arrayBuffer())));
        } else if (response.status !== 404) {
          warnings.push(`${month} 资金费率归档 HTTP ${response.status}`);
        }
      } catch (error) {
        warnings.push(`${month} 资金费率归档失败（${error instanceof Error ? error.message : error}）`);
      }
    }));
  }
  const usable = points.filter(p => p.time >= sinceSeconds);
  return result(usable, 'binance-vision-archive', warnings);
}
