import type { Candle } from '../market-types.ts';
import {
  atrSeries, priorDonchian, priorVolumeMean, sameTimeVolumeMean,
  sessionVwapSeries, vwapSeries,
} from './indicators.ts';
import { assertFinitePositive, assertPeriod, closedCandles, type StrategySignal } from './types.ts';

export interface ScalpSignalParams {
  /** Breakout lookback in bars (1-5m bars). Default 20. */
  breakoutPeriod?: number;
  vwapWindow?: number;        // default 30
  volumePeriod?: number;      // default 20
  /** Bar volume must be at least this multiple of the prior mean. Default 1.5. */
  volumeMultiple?: number;
  /** Minimum |close/VWAP - 1| in percent, in the breakout direction. Default 0. */
  minVwapDeviationPct?: number;
  /** When taker-buy share is supplied, longs need share >= this, shorts <= 1-this. Default 0.55. */
  buyShareThreshold?: number;
  atrPeriod?: number;         // default 14
  atrStopMultiple?: number;   // default 1.5
  targetRMultiple?: number;   // default 1.5
  allowShort?: boolean;       // default true
  /** Ablation toggles. Defaults preserve legacy behaviour (both on). */
  requireVwap?: boolean;      // default true
  requireVolume?: boolean;    // default true
  /** Rolling window VWAP vs UTC session VWAP. Default 'rolling'. */
  vwapMode?: 'rolling' | 'session';
  /** Volume baseline: trailing mean vs same UTC time-of-day mean. */
  volumeBaseline?: 'prior' | 'same-time'; // default 'prior'
  volumeBaselineDays?: number; // default 14 (same-time only)
}

export const SCALP_DEFAULTS = Object.freeze({
  breakoutPeriod: 20, vwapWindow: 30, volumePeriod: 20, volumeMultiple: 1.5,
  minVwapDeviationPct: 0, buyShareThreshold: 0.55,
  atrPeriod: 14, atrStopMultiple: 1.5, targetRMultiple: 1.5, allowShort: true,
  requireVwap: true, requireVolume: true, vwapMode: 'rolling' as const,
  volumeBaseline: 'prior' as const, volumeBaselineDays: 14,
});

/** Short-horizon breakout signals for 1-5 minute bars.
 *
 * Long: close breaks the prior high, sits above rolling VWAP by at least
 * the configured deviation, volume expands versus its prior mean, and —
 * when a taker-buy share series is supplied — aggressive buying dominates.
 * Signal generation only: no order placement, no credentials, and the
 * caller must still check that expected move covers fees and slippage. */
export function generateScalpSignals(
  candles: readonly Candle[],
  params: ScalpSignalParams = {},
  takerBuyShare?: readonly (number | null)[],
): StrategySignal[] {
  const p = { ...SCALP_DEFAULTS, ...params };
  assertPeriod('breakoutPeriod', p.breakoutPeriod);
  assertPeriod('vwapWindow', p.vwapWindow);
  assertPeriod('volumePeriod', p.volumePeriod);
  assertPeriod('atrPeriod', p.atrPeriod);
  assertFinitePositive('volumeMultiple', p.volumeMultiple);
  assertFinitePositive('atrStopMultiple', p.atrStopMultiple);
  assertFinitePositive('targetRMultiple', p.targetRMultiple);
  if (!(p.minVwapDeviationPct >= 0)) throw new RangeError('minVwapDeviationPct must be >= 0');
  if (!(p.buyShareThreshold > 0.5 && p.buyShareThreshold <= 1)) {
    throw new RangeError('buyShareThreshold must be in (0.5, 1]');
  }
  if (takerBuyShare && takerBuyShare.length !== candles.length) {
    throw new RangeError('takerBuyShare must align with candles by index');
  }

  const { bars, indexes } = closedCandles(candles);
  const channel = priorDonchian(bars, p.breakoutPeriod);
  const vwap = p.vwapMode === 'session' ? sessionVwapSeries(bars) : vwapSeries(bars, p.vwapWindow);
  const volumeMean = p.volumeBaseline === 'same-time'
    ? sameTimeVolumeMean(bars, p.volumeBaselineDays)
    : priorVolumeMean(bars, p.volumePeriod);
  const atr = atrSeries(bars, p.atrPeriod);
  const signals: StrategySignal[] = [];

  for (let i = 0; i < bars.length; i++) {
    const upper = channel.high[i], lower = channel.low[i];
    const vw = vwap[i], meanVolume = volumeMean[i], a = atr[i];
    if (upper == null || lower == null || a == null || a <= 0) continue;
    if (p.requireVwap && (vw == null || vw <= 0)) continue;
    if (p.requireVolume && (meanVolume == null || meanVolume <= 0)) continue;
    const bar = bars[i];
    if (p.requireVolume && bar.volume < meanVolume! * p.volumeMultiple) continue;
    const deviationPct = vw != null && vw > 0 ? ((bar.close - vw) / vw) * 100 : 0;
    const share = takerBuyShare ? takerBuyShare[indexes[i]] : null;
    if (share != null && !(share >= 0 && share <= 1)) {
      throw new RangeError(`takerBuyShare[${indexes[i]}] must be in [0, 1] or null`);
    }

    let direction: 'long' | 'short' | null = null;
    const vwapOkLong = !p.requireVwap || deviationPct >= p.minVwapDeviationPct;
    const vwapOkShort = !p.requireVwap || deviationPct <= -p.minVwapDeviationPct;
    if (bar.close > upper && vwapOkLong &&
      (share == null || share >= p.buyShareThreshold)) direction = 'long';
    else if (p.allowShort && bar.close < lower && vwapOkShort &&
      (share == null || share <= 1 - p.buyShareThreshold)) direction = 'short';
    if (!direction) continue;

    const sign = direction === 'long' ? 1 : -1;
    const stopDistance = a * p.atrStopMultiple;
    signals.push({
      index: indexes[i],
      time: bar.time,
      direction,
      entryReference: bar.close,
      stopLoss: bar.close - sign * stopDistance,
      takeProfit: bar.close + sign * stopDistance * p.targetRMultiple,
      atr: a,
      reasons: [
        direction === 'long'
          ? `close broke prior ${p.breakoutPeriod}-bar high ${upper}`
          : `close broke prior ${p.breakoutPeriod}-bar low ${lower}`,
        `VWAP(${p.vwapMode}) deviation ${deviationPct.toFixed(3)}%`,
        ...(meanVolume ? [`volume ${(bar.volume / meanVolume).toFixed(2)}x ${p.volumeBaseline} mean`] : []),
        ...(share != null ? [`taker-buy share ${(share * 100).toFixed(1)}%`] : []),
      ],
    });
  }
  return signals;
}
