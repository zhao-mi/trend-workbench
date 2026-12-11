/** Alpha factor evaluation report (phase 1).
 * Usage: node --experimental-strip-types scripts/alpha-report.ts [bars]
 * Fetches OKX spot/swap 4H history, funding (OKX + Binance Vision archive),
 * taker order flow and liquidations; evaluates each registered factor
 * independently and prints a markdown-ready summary as JSON. */
import {
  fetchOkxHistoryCandles, fetchOkxFundingHistory, mergeFundingPoints,
  okxSpotInstId, okxSwapInstId,
} from '../lib/strategy/okx-data.ts';
import { fetchFundingHistoryArchive } from '../lib/strategy/perp.ts';
import { fetchOkxLiquidations, fetchOkxTakerVolume } from '../lib/alpha/data.ts';
import {
  HYPOTHESES, basisFactor, fundingExtremeFactor, leadLagFactor,
  orderflowFactor, volatilityRegimeLabels, volatilityStateFactor,
} from '../lib/alpha/factors.ts';
import {
  evaluateFactor, fdrAcrossEvaluations, type FactorEvaluation,
} from '../lib/alpha/evaluate.ts';

const SYMBOLS = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT'];
const totalBars = Number(process.argv[2] ?? 6000);

function fmtTime(sec: number | null): string | null {
  return sec === null ? null : new Date(sec * 1000).toISOString();
}

async function main(): Promise<void> {
  const spot = new Map<string, Awaited<ReturnType<typeof fetchOkxHistoryCandles>>>();
  const coverage: Record<string, unknown> = {};
  for (const symbol of SYMBOLS) {
    const [spotBars, swapBars, okxFunding, taker, liquidations] = await Promise.all([
      fetchOkxHistoryCandles(okxSpotInstId(symbol), '4H', totalBars),
      fetchOkxHistoryCandles(okxSwapInstId(symbol), '4H', totalBars),
      fetchOkxFundingHistory(symbol),
      fetchOkxTakerVolume(symbol, 'SPOT').catch(e => ({
        points: [], warnings: [`taker-volume 失败: ${e instanceof Error ? e.message : e}`],
      })),
      fetchOkxLiquidations(symbol).catch(e => ({
        points: [], warnings: [`liquidations 失败: ${e instanceof Error ? e.message : e}`],
      })),
    ]);
    spot.set(symbol, spotBars);
    const since = spotBars.length ? spotBars[0].time : 0;
    const archive = await fetchFundingHistoryArchive(symbol, since);
    const funding = mergeFundingPoints(okxFunding.points, archive.points);
    coverage[symbol] = {
      spotBars: spotBars.length,
      spotFrom: fmtTime(spotBars[0]?.time ?? null),
      spotTo: fmtTime(spotBars[spotBars.length - 1]?.time ?? null),
      swapBars: swapBars.length,
      fundingOkxPoints: okxFunding.points.length,
      fundingArchivePoints: archive.points.length,
      fundingMergedPoints: funding.length,
      fundingFrom: fmtTime(funding[0]?.time ?? null),
      takerPoints: taker.points.length,
      takerFrom: fmtTime(taker.points[0]?.time ?? null),
      takerTo: fmtTime(taker.points[taker.points.length - 1]?.time ?? null),
      liquidationPoints: liquidations.points.length,
      liquidationFrom: fmtTime(liquidations.points[0]?.time ?? null),
      warnings: [...okxFunding.warnings, ...taker.warnings, ...liquidations.warnings],
    };
    // Stash per-symbol inputs for factor construction below.
    inputs.set(symbol, { spotBars, swapBars, funding, taker: taker.points });
  }

  const evaluations: FactorEvaluation[] = [];
  for (const symbol of SYMBOLS) {
    const { spotBars, swapBars, funding, taker } = inputs.get(symbol)!;
    const closes = spotBars.map(b => b.close);
    const volFactor = volatilityStateFactor(symbol, spotBars);
    const regimeLabels = volatilityRegimeLabels(volFactor);
    const leader = symbol === 'BTCUSDT' ? spot.get('ETHUSDT')! : spot.get('BTCUSDT')!;
    const factorSeries = [
      fundingExtremeFactor(symbol, spotBars, funding),
      basisFactor(symbol, spotBars, swapBars),
      orderflowFactor(symbol, spotBars, taker),
      volFactor,
      leadLagFactor(symbol, spotBars, leader),
    ];
    for (const hypothesis of HYPOTHESES) {
      const seriesForFactor = factorSeries.find(f => f.factorId === hypothesis.id)!;
      evaluations.push(evaluateFactor(hypothesis, seriesForFactor, closes, {
        horizonsBars: [1, 2, 3, 6, 12],
        regimeLabels,
        regimeHorizonBars: 3,
      }));
    }
  }

  const { totalTests, qValues } = fdrAcrossEvaluations(evaluations);
  const summary = evaluations.map(ev => ({
    factor: ev.hypothesis.id,
    symbol: ev.symbol,
    verdict: ev.verdict,
    verdictReason: ev.verdictReason,
    coverageFrom: fmtTime(ev.coverageFrom),
    coverageTo: fmtTime(ev.coverageTo),
    horizons: ev.horizons.map(h => ({
      horizonBars: h.horizonBars,
      observations: h.observations,
      ic: round(h.ic), rankIc: round(h.rankIc),
      rankIcCi: [round(h.rankIcCiLow), round(h.rankIcCiHigh)],
      pValue: round(h.rankIcPValue, 4),
      qValueFdr: round(qValues.get(`${ev.hypothesis.id}:${ev.symbol}:${h.horizonBars}`) ?? NaN, 4),
      effectiveSampleSize: h.effectiveSampleSize,
      quintileSpreadPct: round(h.quintileSpread * 100, 3),
      netSpreadAfterCostPct: round(h.netSpreadAfterCost * 100, 3),
      hitRateTopQuintile: round(h.hitRateTopQuintile, 3),
    })),
    regimes: ev.regimes.map(r => ({
      regime: r.regime, observations: r.observations,
      rankIc: round(r.rankIc), meanForwardReturnPct: round(r.meanForwardReturn * 100, 3),
    })),
  }));

  console.log(JSON.stringify({
    generatedAt: new Date().toISOString(),
    barsRequested: totalBars,
    totalTests,
    coverage,
    evaluations: summary,
  }, null, 2));
}

const inputs = new Map<string, {
  spotBars: Awaited<ReturnType<typeof fetchOkxHistoryCandles>>;
  swapBars: Awaited<ReturnType<typeof fetchOkxHistoryCandles>>;
  funding: { time: number; rate: number }[];
  taker: { time: number; sellVolume: number; buyVolume: number }[];
}>();

function round(v: number, digits = 4): number | null {
  return Number.isFinite(v) ? Number(v.toFixed(digits)) : null;
}

await main();
