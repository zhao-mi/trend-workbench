/** OKX public data beyond price: taker order flow and liquidations.
 * Coverage is short for both; callers must report it and treat missing
 * history as insufficient data, never as zero. */

export interface TakerVolumePoint { time: number; sellVolume: number; buyVolume: number }
export interface LiquidationPoint {
  time: number; side: string; posSide: string; size: number; price: number;
}

type FetchLike = (url: string) => Promise<{
  ok: boolean; status: number; json: () => Promise<unknown>;
}>;

/** OKX rubik taker volume. SPOT 1H reaches back ~30 days (720 points);
 * CONTRACTS 1H only ~3 days. Rows are [ts, sellVol, buyVol]. */
export async function fetchOkxTakerVolume(
  symbol: string,
  instType: 'SPOT' | 'CONTRACTS' = 'SPOT',
  fetchImpl: FetchLike = fetch as FetchLike,
): Promise<{ points: TakerVolumePoint[]; warnings: string[] }> {
  const base = symbol.replace(/USDT$/, '');
  const url = 'https://www.okx.com/api/v5/rubik/stat/taker-volume' +
    `?ccy=${base}&instType=${instType}&period=1H`;
  const response = await fetchImpl(url);
  if (!response.ok) throw new Error(`OKX taker-volume ${base}: HTTP ${response.status}`);
  const payload = await response.json() as { code: string; data?: string[][] };
  const rows = payload.data ?? [];
  if (payload.code !== '0') throw new Error(`OKX taker-volume ${base}: code ${payload.code}`);
  const points = rows.map(r => ({
    time: Math.floor(Number(r[0]) / 1000),
    sellVolume: Number(r[1]),
    buyVolume: Number(r[2]),
  })).filter(p => Number.isFinite(p.sellVolume) && Number.isFinite(p.buyVolume))
    .sort((a, b) => a.time - b.time);
  return {
    points,
    warnings: [`OKX taker-volume ${instType} 1H 历史约 ${points.length} 点，覆盖不足时只做前向积累`],
  };
}

/** Recent OKX liquidation orders (filled). Public endpoint returns only a
 * recent window, so this is a forward-accumulation source, not history. */
export async function fetchOkxLiquidations(
  symbol: string,
  fetchImpl: FetchLike = fetch as FetchLike,
): Promise<{ points: LiquidationPoint[]; warnings: string[] }> {
  const base = symbol.replace(/USDT$/, '');
  const url = 'https://www.okx.com/api/v5/public/liquidation-orders' +
    `?instType=SWAP&uly=${base}-USDT&state=filled&limit=100`;
  const response = await fetchImpl(url);
  if (!response.ok) throw new Error(`OKX liquidation-orders ${base}: HTTP ${response.status}`);
  const payload = await response.json() as {
    code: string;
    data?: { details?: { side: string; posSide: string; sz: string; bkPx: string; time: number }[] }[];
  };
  if (payload.code !== '0') throw new Error(`OKX liquidation-orders ${base}: code ${payload.code}`);
  const points: LiquidationPoint[] = [];
  for (const group of payload.data ?? []) {
    for (const d of group.details ?? []) {
      points.push({
        time: Math.floor(Number(d.time) / 1000),
        side: d.side, posSide: d.posSide,
        size: Number(d.sz), price: Number(d.bkPx),
      });
    }
  }
  points.sort((a, b) => a.time - b.time);
  return {
    points,
    warnings: ['OKX 清算公开接口只有近期窗口，无长历史，只做前向积累设计'],
  };
}
