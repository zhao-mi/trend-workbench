import {
  benjaminiHochberg, blockBootstrap, mean, normalPValue, pearson, spearman,
} from './stats.ts';

/** A factor observation: value known at bar close `time`, aligned by index
 * with the price series used for forward returns. */
export interface FactorSeries {
  factorId: string;
  symbol: string;
  times: number[];
  values: (number | null)[];
}

export interface Hypothesis {
  id: string;
  name: string;
  /** Why this should earn money, in economic terms. */
  profitSource: string;
  /** Who keeps creating the opportunity and why they do not stop. */
  counterparty: string;
  expectedDirection: 1 | -1;
  expectedHorizonsBars: number[];
  invalidation: string;
  dataSource: string;
}

export interface HorizonResult {
  horizonBars: number;
  observations: number;
  ic: number;
  rankIc: number;
  rankIcCiLow: number;
  rankIcCiHigh: number;
  rankIcPValue: number;
  effectiveSampleSize: number;
  /** Mean forward return of top quintile minus bottom quintile. */
  quintileSpread: number;
  quintileMeans: number[];
  /** Spread minus round-trip cost of trading the spread once. */
  netSpreadAfterCost: number;
  hitRateTopQuintile: number;
}

export interface RegimeResult {
  regime: string;
  observations: number;
  rankIc: number;
  meanForwardReturn: number;
}

export interface FactorEvaluation {
  hypothesis: Hypothesis;
  symbol: string;
  coverageFrom: number | null;
  coverageTo: number | null;
  horizons: HorizonResult[];
  regimes: RegimeResult[];
  verdict: 'evidence' | 'weak' | 'none' | 'insufficient-data';
  verdictReason: string;
}

/** Forward log returns from close[i] to close[i+horizon]. */
export function forwardReturns(closes: readonly number[], horizon: number): (number | null)[] {
  return closes.map((c, i) => {
    const j = i + horizon;
    return j < closes.length && c > 0 && closes[j] > 0
      ? Math.log(closes[j] / c) : null;
  });
}

function paired(
  values: readonly (number | null)[], returns: readonly (number | null)[],
): { xs: number[]; ys: number[]; idx: number[] } {
  const xs: number[] = [], ys: number[] = [], idx: number[] = [];
  for (let i = 0; i < Math.min(values.length, returns.length); i++) {
    const v = values[i], r = returns[i];
    if (v !== null && r !== null && Number.isFinite(v) && Number.isFinite(r)) {
      xs.push(v); ys.push(r); idx.push(i);
    }
  }
  return { xs, ys, idx };
}

function quintiles(xs: number[], ys: number[]): { means: number[]; hitTop: number } {
  const pairs = xs.map((x, i) => [x, ys[i]] as const).sort((a, b) => a[0] - b[0]);
  const means: number[] = [];
  let hitTop = NaN;
  for (let q = 0; q < 5; q++) {
    const slice = pairs.slice(
      Math.floor((q * pairs.length) / 5), Math.floor(((q + 1) * pairs.length) / 5));
    means.push(mean(slice.map(p => p[1])));
    if (q === 4 && slice.length) {
      hitTop = slice.filter(p => p[1] > 0).length / slice.length;
    }
  }
  return { means, hitTop };
}

export interface EvaluateOptions {
  horizonsBars?: number[];
  /** Round-trip cost fraction charged once against the quintile spread. */
  roundTripCostFraction?: number;
  /** Causal regime label per bar index, or null. */
  regimeLabels?: readonly (string | null)[];
  regimeHorizonBars?: number;
  minObservations?: number;
}

export function evaluateFactor(
  hypothesis: Hypothesis,
  series: FactorSeries,
  closes: readonly number[],
  options: EvaluateOptions = {},
): FactorEvaluation {
  const horizons = options.horizonsBars ?? [1, 2, 3, 6, 12];
  const cost = options.roundTripCostFraction ?? 0.0014; // 5bps fee + 2bps slip, x2 sides
  const minObs = options.minObservations ?? 200;
  const results: HorizonResult[] = [];

  for (const horizon of horizons) {
    const { xs, ys } = paired(series.values, forwardReturns(closes, horizon));
    if (xs.length < 20) {
      results.push({
        horizonBars: horizon, observations: xs.length, ic: NaN, rankIc: NaN,
        rankIcCiLow: NaN, rankIcCiHigh: NaN, rankIcPValue: NaN,
        effectiveSampleSize: xs.length, quintileSpread: NaN, quintileMeans: [],
        netSpreadAfterCost: NaN, hitRateTopQuintile: NaN,
      });
      continue;
    }
    const boot = blockBootstrap(xs, ys, (a, b) => spearman(a, b), {
      blockLength: Math.max(5, horizon * 2),
    });
    const { means, hitTop } = quintiles(xs, ys);
    const spread = means[4] - means[0];
    results.push({
      horizonBars: horizon,
      observations: xs.length,
      ic: pearson(xs, ys),
      rankIc: boot.estimate,
      rankIcCiLow: boot.ciLow,
      rankIcCiHigh: boot.ciHigh,
      rankIcPValue: normalPValue(boot.estimate, boot.se),
      effectiveSampleSize: boot.effectiveSampleSize,
      quintileSpread: spread,
      quintileMeans: means,
      netSpreadAfterCost: hypothesis.expectedDirection * spread - cost,
      hitRateTopQuintile: hitTop,
    });
  }

  const regimes: RegimeResult[] = [];
  if (options.regimeLabels) {
    const horizon = options.regimeHorizonBars ?? 3;
    const { xs, ys, idx } = paired(series.values, forwardReturns(closes, horizon));
    const byRegime = new Map<string, { xs: number[]; ys: number[] }>();
    idx.forEach((barIdx, k) => {
      const label = options.regimeLabels?.[barIdx];
      if (!label) return;
      const bucket = byRegime.get(label) ?? { xs: [], ys: [] };
      bucket.xs.push(xs[k]); bucket.ys.push(ys[k]);
      byRegime.set(label, bucket);
    });
    for (const [regime, bucket] of [...byRegime.entries()].sort()) {
      regimes.push({
        regime,
        observations: bucket.xs.length,
        rankIc: bucket.xs.length >= 20 ? spearman(bucket.xs, bucket.ys) : NaN,
        meanForwardReturn: mean(bucket.ys),
      });
    }
  }

  const usable = results.filter(r => r.observations >= minObs);
  const expected = results.filter(r => hypothesis.expectedHorizonsBars.includes(r.horizonBars));
  let verdict: FactorEvaluation['verdict'];
  let verdictReason: string;
  if (usable.length === 0) {
    verdict = 'insufficient-data';
    verdictReason = `可用观测不足 ${minObs}，不作结论，只做前向积累。`;
  } else {
    const signed = expected.map(r => hypothesis.expectedDirection * r.rankIc);
    const ciExcludesZero = expected.some(r =>
      hypothesis.expectedDirection > 0 ? r.rankIcCiLow > 0 : r.rankIcCiHigh < 0);
    const netPositive = expected.some(r => r.netSpreadAfterCost > 0);
    const consistent = signed.filter(v => v > 0).length >= Math.ceil(signed.length / 2);
    if (ciExcludesZero && netPositive && consistent) {
      verdict = 'evidence';
      verdictReason = '预期 horizon 上 RankIC 置信区间不含 0 且扣成本价差为正，具备增量预测能力证据（仍需前向验证）。';
    } else if (consistent && signed.some(v => Math.abs(v) > 0.03)) {
      verdict = 'weak';
      verdictReason = '方向与假设一致但置信区间含 0 或扣成本后不为正，证据弱，不进组合。';
    } else {
      verdict = 'none';
      verdictReason = '方向不一致或效应量接近 0，无增量预测能力证据。';
    }
  }

  const covered = series.times.filter((_, i) => series.values[i] !== null);
  return {
    hypothesis, symbol: series.symbol,
    coverageFrom: covered.length ? covered[0] : null,
    coverageTo: covered.length ? covered[covered.length - 1] : null,
    horizons: results, regimes, verdict, verdictReason,
  };
}

/** Apply BH-FDR across a batch of evaluations at the primary horizon and
 * return q-values keyed by factorId:symbol. Reports total test count so
 * selective reporting is visible. */
export function fdrAcrossEvaluations(
  evaluations: readonly FactorEvaluation[],
): { totalTests: number; qValues: Map<string, number> } {
  const entries: { key: string; p: number }[] = [];
  for (const ev of evaluations) {
    for (const h of ev.horizons) {
      entries.push({ key: `${ev.hypothesis.id}:${ev.symbol}:${h.horizonBars}`, p: h.rankIcPValue });
    }
  }
  const qs = benjaminiHochberg(entries.map(e => e.p));
  const qValues = new Map<string, number>();
  entries.forEach((e, i) => qValues.set(e.key, qs[i]));
  return { totalTests: entries.length, qValues };
}
