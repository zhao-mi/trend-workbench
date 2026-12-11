import type { Candle } from '../market-types.ts';
import { generateTrendSignals, type TrendStrategyParams } from './trend.ts';
import type { StrategySignal } from './types.ts';

/** Neighbouring parameter sets around industry-common values. The point is
 * deliberately NOT to search for a single optimum: agreement across nearby
 * parameters is evidence the signal is not a parameter island. */
export const TREND_ENSEMBLE_PARAMS: readonly TrendStrategyParams[] = Object.freeze([
  { fastEmaPeriod: 10, slowEmaPeriod: 30, donchianPeriod: 15 },
  { fastEmaPeriod: 15, slowEmaPeriod: 40, donchianPeriod: 20 },
  { fastEmaPeriod: 20, slowEmaPeriod: 50, donchianPeriod: 20 },
  { fastEmaPeriod: 20, slowEmaPeriod: 60, donchianPeriod: 25 },
  { fastEmaPeriod: 25, slowEmaPeriod: 60, donchianPeriod: 20 },
  { fastEmaPeriod: 30, slowEmaPeriod: 80, donchianPeriod: 30 },
  { fastEmaPeriod: 20, slowEmaPeriod: 50, donchianPeriod: 20, atrStopMultiple: 2.5 },
  { fastEmaPeriod: 20, slowEmaPeriod: 50, donchianPeriod: 20, atrStopMultiple: 1.5 },
  { fastEmaPeriod: 12, slowEmaPeriod: 26, donchianPeriod: 20 },
]);

export interface EnsembleOptions {
  /** Minimum share of parameter sets agreeing on the same bar/direction. */
  minVoteShare?: number; // default 0.34
}

/** Parameter-ensemble trend signals: run every parameter set, keep bars
 * where at least `minVoteShare` agree on direction, average their
 * stop/target/ATR, and set signal weight to the vote share so the backtest
 * scales risk with agreement instead of betting full size on one parameter
 * point. Extra shared params (filters etc.) merge into every set. */
export function generateEnsembleTrendSignals(
  candles: readonly Candle[],
  paramSets: readonly TrendStrategyParams[] = TREND_ENSEMBLE_PARAMS,
  shared: TrendStrategyParams = {},
  options: EnsembleOptions = {},
): StrategySignal[] {
  if (paramSets.length === 0) throw new RangeError('paramSets must not be empty');
  const minVoteShare = options.minVoteShare ?? 0.34;
  if (!(minVoteShare > 0 && minVoteShare <= 1)) {
    throw new RangeError('minVoteShare must be in (0, 1]');
  }
  const byKey = new Map<string, StrategySignal[]>();
  for (const params of paramSets) {
    for (const signal of generateTrendSignals(candles, { ...params, ...shared })) {
      const key = `${signal.index}:${signal.direction}`;
      const list = byKey.get(key) ?? [];
      list.push(signal);
      byKey.set(key, list);
    }
  }
  const out: StrategySignal[] = [];
  for (const votes of byKey.values()) {
    const share = votes.length / paramSets.length;
    if (share < minVoteShare) continue;
    const first = votes[0];
    const mean = (pick: (s: StrategySignal) => number) =>
      votes.reduce((sum, s) => sum + pick(s), 0) / votes.length;
    out.push({
      index: first.index,
      time: first.time,
      direction: first.direction,
      entryReference: first.entryReference,
      stopLoss: mean(s => s.stopLoss),
      takeProfit: mean(s => s.takeProfit),
      atr: mean(s => s.atr),
      weight: share,
      reasons: [
        `ensemble vote ${votes.length}/${paramSets.length} parameter sets agree (${first.direction})`,
        ...first.reasons,
      ],
    });
  }
  return out.sort((a, b) => a.index - b.index);
}
