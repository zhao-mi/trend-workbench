import type { Candle } from '../market-types.ts';
import { atrSeries, priorDonchian, priorVolumeMean, vwapSeries } from './indicators.ts';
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
}

export const SCALP_DEFAULTS = Object.freeze({
  breakoutPeriod: 20, vwapWindow: 30, volumePeriod: 20, volumeMultiple: 1.5,
  minVwapDeviationPct: 0, buyShareThreshold: 0.55,
  atrPeriod: 14, atrStopMultiple: 1.5, targetRMultiple: 1.5, allowShort: true,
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
  const vwap = vwapSeries(bars, p.vwapWindow);
  const volumeMean = priorVolumeMean(bars, p.volumePeriod);
  const atr = atrSeries(bars, p.atrPeriod);
  const signals: StrategySignal[] = [];

  for (let i = 0; i < bars.length; i++) {
    const upper = channel.high[i], lower = channel.low[i];
    const vw = vwap[i], meanVolume = volumeMean[i], a = atr[i];
    if (upper == null || lower == null || vw == null || vw <= 0 ||
      meanVolume == null || meanVolume <= 0 || a == null || a <= 0) continue;
    const bar = bars[i];
    if (bar.volume < meanVolume * p.volumeMultiple) continue;
    const deviationPct = ((bar.close - vw) / vw) * 100;
    const share = takerBuyShare ? takerBuyShare[indexes[i]] : null;
    if (share != null && !(share >= 0 && share <= 1)) {
      throw new RangeError(`takerBuyShare[${indexes[i]}] must be in [0, 1] or null`);
    }

    let direction: 'long' | 'short' | null = null;
    if (bar.close > upper && deviationPct >= p.minVwapDeviationPct &&
      (share == null || share >= p.buyShareThreshold)) direction = 'long';
    else if (p.allowShort && bar.close < lower && deviationPct <= -p.minVwapDeviationPct &&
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
        `VWAP deviation ${deviationPct.toFixed(3)}%`,
        `volume ${(bar.volume / meanVolume).toFixed(2)}x prior mean`,
        ...(share != null ? [`taker-buy share ${(share * 100).toFixed(1)}%`] : []),
      ],
    });
  }
  return signals;
}
