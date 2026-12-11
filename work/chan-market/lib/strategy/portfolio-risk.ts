import type { StrategyDirection } from './types.ts';

/** Shared portfolio risk budget. Trend (4h) and scalp (5m) sleeves draw
 * from the same budget: a scalp position consumes the same scarce risk as
 * a trend position, so the two strategies cannot each risk 1% and call
 * the total 1%. All fractions are of current equity, measured as loss if
 * every open stop is hit (before gaps/fees). */

export interface RiskBudgetLimits {
  /** Max risk per single trade. Default 0.005 (0.5%). */
  maxSingleTradeRisk: number;
  /** Max summed risk across all open positions. Default 0.015 (1.5%). */
  maxPortfolioRisk: number;
  /** Max summed risk in one direction. Default 0.01 (1.0%). */
  maxDirectionRisk: number;
  /** Max summed risk per symbol across strategies. Default 0.0075. */
  maxSymbolRisk: number;
}

export const RISK_BUDGET_DEFAULTS: RiskBudgetLimits = Object.freeze({
  maxSingleTradeRisk: 0.005,
  maxPortfolioRisk: 0.015,
  maxDirectionRisk: 0.01,
  maxSymbolRisk: 0.0075,
});

export interface OpenRisk {
  symbol: string;
  direction: StrategyDirection;
  /** Loss at stop as a fraction of current equity. */
  riskFraction: number;
}

export interface RiskRequest {
  symbol: string;
  direction: StrategyDirection;
  requestedRiskFraction: number;
}

export interface RiskBudgetState {
  consecutiveLosses: number;
  /** Current drawdown from peak equity, fraction in [0, 1]. */
  drawdown: number;
  /** Average pairwise return correlation of held symbols, if known. */
  averageCorrelation?: number | null;
}

export interface RiskBudgetOptions {
  limits?: Partial<RiskBudgetLimits>;
  /** Loss-streak de-risking tiers: at/above `losses`, scale risk. */
  lossStreakTiers?: readonly { losses: number; scale: number }[];
  /** Pause new entries at this drawdown until it recovers below resume. */
  drawdownPauseThreshold?: number;  // default 0.10
  drawdownResumeThreshold?: number; // default 0.05
  /** Above this average correlation, haircut the portfolio cap. */
  correlationThreshold?: number;    // default 0.7
  correlationHaircut?: number;      // default 0.8
}

export const RISK_BUDGET_OPTION_DEFAULTS = Object.freeze({
  lossStreakTiers: Object.freeze([
    { losses: 3, scale: 0.5 },
    { losses: 5, scale: 0.25 },
  ]),
  drawdownPauseThreshold: 0.10,
  drawdownResumeThreshold: 0.05,
  correlationThreshold: 0.7,
  correlationHaircut: 0.8,
});

/** Risk scale from loss streak and drawdown state. 0 = paused. The pause
 * uses hysteresis via `wasPaused`: once paused at the pause threshold,
 * entries stay blocked until drawdown recovers below the resume level. */
export function riskScaleForState(
  state: RiskBudgetState,
  wasPaused = false,
  options: RiskBudgetOptions = {},
): { scale: number; paused: boolean } {
  const tiers = options.lossStreakTiers ?? RISK_BUDGET_OPTION_DEFAULTS.lossStreakTiers;
  const pauseAt = options.drawdownPauseThreshold ??
    RISK_BUDGET_OPTION_DEFAULTS.drawdownPauseThreshold;
  const resumeAt = options.drawdownResumeThreshold ??
    RISK_BUDGET_OPTION_DEFAULTS.drawdownResumeThreshold;
  const paused = wasPaused ? state.drawdown >= resumeAt : state.drawdown >= pauseAt;
  if (paused) return { scale: 0, paused: true };
  let scale = 1;
  for (const tier of tiers) {
    if (state.consecutiveLosses >= tier.losses) scale = Math.min(scale, tier.scale);
  }
  return { scale, paused: false };
}

/** Allocate risk to a new request given open positions and budget state.
 * Returns the granted risk fraction (0 = rejected/paused) and which cap
 * bound it. Sequential allocation: callers granting several entries on the
 * same bar must add each grant to `open` before the next request. */
export function allocateRisk(
  request: RiskRequest,
  open: readonly OpenRisk[],
  state: RiskBudgetState,
  wasPaused = false,
  options: RiskBudgetOptions = {},
): { grantedRiskFraction: number; boundBy: string; paused: boolean } {
  const limits = { ...RISK_BUDGET_DEFAULTS, ...options.limits };
  const { scale, paused } = riskScaleForState(state, wasPaused, options);
  if (paused || scale <= 0) return { grantedRiskFraction: 0, boundBy: 'drawdown-pause', paused };
  const correlationThreshold = options.correlationThreshold ??
    RISK_BUDGET_OPTION_DEFAULTS.correlationThreshold;
  const correlationHaircut = options.correlationHaircut ??
    RISK_BUDGET_OPTION_DEFAULTS.correlationHaircut;
  const portfolioCap = state.averageCorrelation != null &&
      state.averageCorrelation > correlationThreshold
    ? limits.maxPortfolioRisk * correlationHaircut
    : limits.maxPortfolioRisk;
  const openTotal = open.reduce((s, o) => s + o.riskFraction, 0);
  const openDirection = open
    .filter(o => o.direction === request.direction)
    .reduce((s, o) => s + o.riskFraction, 0);
  const openSymbol = open
    .filter(o => o.symbol === request.symbol)
    .reduce((s, o) => s + o.riskFraction, 0);
  const caps: [string, number][] = [
    ['single-trade', limits.maxSingleTradeRisk],
    ['portfolio', portfolioCap - openTotal],
    ['direction', limits.maxDirectionRisk - openDirection],
    ['symbol', limits.maxSymbolRisk - openSymbol],
    ['requested', request.requestedRiskFraction * scale],
  ];
  const [boundBy, granted] = caps.reduce(
    (min, cap) => (cap[1] < min[1] ? cap : min), caps[0]);
  return {
    grantedRiskFraction: Math.max(0, granted),
    boundBy: scale < 1 && boundBy === 'requested' ? 'loss-streak' : boundBy,
    paused: false,
  };
}

/** Effective portfolio risk under correlation: sqrt(r'Σr) with a single
 * average correlation. At rho=1 this is the summed risk; at rho=0 it is
 * the root-sum-square. BTC/ETH/SOL typically sit far closer to 1. */
export function effectiveRisk(
  risks: readonly number[], averageCorrelation: number,
): number {
  if (risks.length === 0) return 0;
  const rho = Math.min(1, Math.max(-1, averageCorrelation));
  let variance = 0;
  for (let i = 0; i < risks.length; i++) {
    for (let j = 0; j < risks.length; j++) {
      variance += risks[i] * risks[j] * (i === j ? 1 : rho);
    }
  }
  return Math.sqrt(Math.max(0, variance));
}
