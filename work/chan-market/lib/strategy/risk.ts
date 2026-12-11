import { assertFinitePositive, assertFraction } from './types.ts';

export interface PositionSizeInput {
  equity: number;
  /** Fraction of equity risked if the stop is hit, e.g. 0.01 = 1%. */
  riskFraction: number;
  entryPrice: number;
  stopPrice: number;
  /** Hard cap on notional as a fraction of equity (leverage guard). Default 1. */
  maxNotionalFraction?: number;
  /** Optional volatility targeting: scale down when ATR% exceeds target. */
  atrPct?: number;
  targetVolatilityPct?: number;
}

export interface PositionSize {
  quantity: number;
  notional: number;
  /** Loss at the stop before fees/slippage/gaps. */
  riskAmount: number;
  cappedBy: 'risk' | 'notional' | 'volatility';
}

/** Fixed-fractional position sizing with notional and volatility caps.
 * Pure function: it never places orders and holds no credentials. */
export function positionSize(input: PositionSizeInput): PositionSize {
  assertFinitePositive('equity', input.equity);
  assertFraction('riskFraction', input.riskFraction);
  assertFinitePositive('entryPrice', input.entryPrice);
  assertFinitePositive('stopPrice', input.stopPrice);
  const maxNotionalFraction = input.maxNotionalFraction ?? 1;
  assertFinitePositive('maxNotionalFraction', maxNotionalFraction);
  const stopDistance = Math.abs(input.entryPrice - input.stopPrice);
  if (stopDistance <= 0) throw new RangeError('stopPrice must differ from entryPrice');

  const riskBudget = input.equity * input.riskFraction;
  let quantity = riskBudget / stopDistance;
  let cappedBy: PositionSize['cappedBy'] = 'risk';

  const maxNotional = input.equity * maxNotionalFraction;
  if (quantity * input.entryPrice > maxNotional) {
    quantity = maxNotional / input.entryPrice;
    cappedBy = 'notional';
  }
  if (input.atrPct !== undefined && input.targetVolatilityPct !== undefined) {
    assertFinitePositive('atrPct', input.atrPct);
    assertFinitePositive('targetVolatilityPct', input.targetVolatilityPct);
    if (input.atrPct > input.targetVolatilityPct) {
      quantity *= input.targetVolatilityPct / input.atrPct;
      cappedBy = 'volatility';
    }
  }
  return {
    quantity,
    notional: quantity * input.entryPrice,
    riskAmount: quantity * stopDistance,
    cappedBy,
  };
}

export interface DrawdownInfo {
  /** Peak-to-trough decline as a fraction in [0, 1]. */
  maxDrawdown: number;
  peakIndex: number;
  troughIndex: number;
}

export function maxDrawdown(equityCurve: readonly number[]): DrawdownInfo {
  let peak = -Infinity, peakIndex = -1;
  let worst: DrawdownInfo = { maxDrawdown: 0, peakIndex: -1, troughIndex: -1 };
  for (let i = 0; i < equityCurve.length; i++) {
    const value = equityCurve[i];
    if (!Number.isFinite(value)) throw new RangeError(`equityCurve[${i}] must be finite`);
    if (value > peak) { peak = value; peakIndex = i; }
    if (peak > 0) {
      const drawdown = (peak - value) / peak;
      if (drawdown > worst.maxDrawdown) worst = { maxDrawdown: drawdown, peakIndex, troughIndex: i };
    }
  }
  return worst;
}

export interface CircuitBreakerInput {
  peakEquity: number;
  currentEquity: number;
  /** Trip when drawdown from peak reaches this fraction, e.g. 0.15. */
  maxDrawdownFraction: number;
}

export function drawdownCircuitBreaker(input: CircuitBreakerInput): { tripped: boolean; drawdown: number } {
  assertFinitePositive('peakEquity', input.peakEquity);
  if (!Number.isFinite(input.currentEquity) || input.currentEquity < 0) {
    throw new RangeError('currentEquity must be a finite number >= 0');
  }
  assertFraction('maxDrawdownFraction', input.maxDrawdownFraction);
  const drawdown = Math.max(0, (input.peakEquity - input.currentEquity) / input.peakEquity);
  return { tripped: drawdown >= input.maxDrawdownFraction, drawdown };
}
