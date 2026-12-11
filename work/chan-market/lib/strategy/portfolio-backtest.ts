import type { Candle } from '../market-types.ts';
import type { BacktestTrade, ExitReason } from './backtest.ts';
import {
  allocateRisk, type OpenRisk, type RiskBudgetOptions,
} from './portfolio-risk.ts';
import { maxDrawdown, positionSize } from './risk.ts';
import {
  assertCandles, assertFinitePositive, type StrategySignal,
} from './types.ts';

/** Multi-symbol backtest on one shared equity account with a shared risk
 * budget. Series must be bar-aligned (same timestamps); trend 4h across
 * BTC/ETH/SOL is the intended use. One position per series. Entries fill
 * next bar open, stops before targets on the same bar, funding charged
 * per series — same conventions as the single-symbol engine.
 *
 * Risk budget: each entry requests `riskFraction` (scaled by signal
 * weight); allocateRisk caps it against single-trade / portfolio /
 * direction / symbol limits, loss-streak de-risking and drawdown pause.
 * Set `riskBudget: null` for the uncapped comparison arm (per-trade risk
 * only, no shared caps) so the budget's effect can be measured. */

export interface PortfolioSeries {
  symbol: string;
  strategy: string;
  candles: readonly Candle[];
  signals: readonly StrategySignal[];
  fundingRates?: readonly { time: number; rate: number }[];
}

export interface PortfolioBacktestParams {
  initialEquity?: number;
  feeBps?: number;
  slippageBps?: number;
  /** Requested risk per trade before budget caps. Default 0.005. */
  riskFraction?: number;
  maxNotionalFraction?: number;
  trailingStopAtrMultiple?: number | null;
  ignoreTakeProfit?: boolean;
  maxHoldingBars?: number | null;
  periodsPerYear?: number;
  riskBudget?: RiskBudgetOptions | null;
  /** Average correlation fed to the allocator (haircut when high). */
  averageCorrelation?: number | null;
}

export interface PortfolioTrade extends BacktestTrade {
  symbol: string;
  strategy: string;
  grantedRiskFraction: number;
}

export interface PortfolioBacktestResult {
  trades: PortfolioTrade[];
  equityCurve: { time: number; equity: number }[];
  initialEquity: number;
  finalEquity: number;
  totalReturn: number;
  maxDrawdown: number;
  sharpe: number;
  winRate: number;
  profitFactor: number;
  tradeCount: number;
  skippedSignals: number;
  budgetRejectedSignals: number;
  maxConcurrentRisk: number;
  pauseBars: number;
}

interface Position {
  seriesIndex: number;
  direction: 'long' | 'short';
  signalIndex: number;
  entryIndex: number;
  entryTime: number;
  entryPrice: number;
  quantity: number;
  stop: number;
  takeProfit: number;
  atr: number;
  entryFee: number;
  fundingCost: number;
  extreme: number;
  trailingActive: boolean;
  grantedRiskFraction: number;
}

export function runPortfolioBacktest(
  series: readonly PortfolioSeries[],
  params: PortfolioBacktestParams = {},
): PortfolioBacktestResult {
  if (series.length === 0) throw new RangeError('series must not be empty');
  const initialEquity = params.initialEquity ?? 10_000;
  const feeRate = (params.feeBps ?? 5) / 10_000;
  const slippageRate = (params.slippageBps ?? 2) / 10_000;
  const riskFraction = params.riskFraction ?? 0.005;
  const maxNotionalFraction = params.maxNotionalFraction ?? 1;
  const trailingMultiple = params.trailingStopAtrMultiple ?? null;
  const periodsPerYear = params.periodsPerYear ?? 365 * 6;
  assertFinitePositive('initialEquity', initialEquity);
  assertFinitePositive('riskFraction', riskFraction);
  const bars = series[0].candles.length;
  for (const item of series) {
    assertCandles(item.candles);
    if (item.candles.length !== bars ||
      item.candles.some((bar, i) => bar.time !== series[0].candles[i].time)) {
      throw new RangeError('all series must be bar-aligned');
    }
  }

  const signalsBySeries = series.map(item => {
    const map = new Map<number, StrategySignal>();
    for (const signal of item.signals) {
      if (!map.has(signal.index)) map.set(signal.index, signal);
    }
    return map;
  });
  const fundingBySeries = series.map(item =>
    [...(item.fundingRates ?? [])].sort((a, b) => a.time - b.time));
  const fundingCursors = series.map(() => 0);

  let cash = initialEquity;
  let peakEquity = initialEquity;
  let consecutiveLosses = 0;
  let paused = false;
  let pauseBars = 0;
  let skippedSignals = 0;
  let budgetRejectedSignals = 0;
  let maxConcurrentRisk = 0;
  const positions = new Map<number, Position>();
  const pending = new Map<number, StrategySignal>();
  const trades: PortfolioTrade[] = [];
  const equityCurve: { time: number; equity: number }[] = [];

  const markEquity = (index: number) => {
    let equity = cash;
    for (const pos of positions.values()) {
      const bar = series[pos.seriesIndex].candles[index];
      equity += (pos.direction === 'long' ? 1 : -1) *
        (bar.close - pos.entryPrice) * pos.quantity;
    }
    return equity;
  };
  const openRisks = (index: number): OpenRisk[] => {
    const equity = Math.max(1, markEquity(index));
    return [...positions.values()].map(pos => ({
      symbol: series[pos.seriesIndex].symbol,
      direction: pos.direction,
      riskFraction: pos.quantity * Math.abs(pos.entryPrice - pos.stop) / equity,
    }));
  };

  const closePosition = (pos: Position, index: number, rawPrice: number, reason: ExitReason) => {
    const sign = pos.direction === 'long' ? 1 : -1;
    const exitPrice = rawPrice * (1 - sign * slippageRate);
    const exitFee = Math.abs(pos.quantity * exitPrice) * feeRate;
    const pnl = sign * (exitPrice - pos.entryPrice) * pos.quantity -
      pos.entryFee - exitFee - pos.fundingCost;
    cash += sign * (exitPrice - pos.entryPrice) * pos.quantity - exitFee;
    consecutiveLosses = pnl < 0 ? consecutiveLosses + 1 : 0;
    trades.push({
      symbol: series[pos.seriesIndex].symbol,
      strategy: series[pos.seriesIndex].strategy,
      direction: pos.direction, signalIndex: pos.signalIndex,
      entryIndex: pos.entryIndex, entryTime: pos.entryTime,
      entryPrice: pos.entryPrice, exitIndex: index,
      exitTime: series[pos.seriesIndex].candles[index].time, exitPrice,
      quantity: pos.quantity, fees: pos.entryFee + exitFee,
      fundingCost: pos.fundingCost, pnl, exitReason: reason,
      grantedRiskFraction: pos.grantedRiskFraction,
    });
    positions.delete(pos.seriesIndex);
  };

  for (let i = 0; i < bars; i++) {
    // Entries first (pending from previous close), budget-checked in
    // series order; each grant consumes budget for the next request.
    for (let s = 0; s < series.length; s++) {
      const signal = pending.get(s);
      if (!signal) continue;
      pending.delete(s);
      if (positions.has(s)) { skippedSignals++; continue; }
      const bar = series[s].candles[i];
      const sign = signal.direction === 'long' ? 1 : -1;
      const entryPrice = bar.open * (1 + sign * slippageRate);
      const stopValid = signal.direction === 'long'
        ? signal.stopLoss < entryPrice : signal.stopLoss > entryPrice;
      if (!stopValid) { skippedSignals++; continue; }
      const equity = markEquity(i);
      const weight = Math.min(1, Math.max(0, signal.weight ?? 1)) || 1;
      let granted = riskFraction * weight;
      if (params.riskBudget !== null) {
        const drawdown = peakEquity > 0 ? Math.max(0, (peakEquity - equity) / peakEquity) : 0;
        const allocation = allocateRisk(
          {
            symbol: series[s].symbol, direction: signal.direction,
            requestedRiskFraction: granted,
          },
          openRisks(i),
          {
            consecutiveLosses, drawdown,
            averageCorrelation: params.averageCorrelation ?? null,
          },
          paused, params.riskBudget ?? {},
        );
        paused = allocation.paused;
        granted = allocation.grantedRiskFraction;
        if (granted <= 0) { budgetRejectedSignals++; continue; }
      }
      const size = positionSize({
        equity, riskFraction: granted, entryPrice,
        stopPrice: signal.stopLoss, maxNotionalFraction,
      });
      const entryFee = size.notional * feeRate;
      cash -= entryFee;
      positions.set(s, {
        seriesIndex: s, direction: signal.direction,
        signalIndex: signal.index, entryIndex: i, entryTime: bar.time,
        entryPrice, quantity: size.quantity, stop: signal.stopLoss,
        takeProfit: signal.takeProfit, atr: signal.atr, entryFee,
        fundingCost: 0, extreme: entryPrice, trailingActive: false,
        grantedRiskFraction: granted,
      });
    }
    maxConcurrentRisk = Math.max(
      maxConcurrentRisk,
      openRisks(i).reduce((sum, risk) => sum + risk.riskFraction, 0),
    );
    if (paused) pauseBars++;

    // Funding settlements.
    for (let s = 0; s < series.length; s++) {
      const schedule = fundingBySeries[s];
      while (fundingCursors[s] < schedule.length &&
        schedule[fundingCursors[s]].time <= series[s].candles[i].time) {
        const event = schedule[fundingCursors[s]++];
        const pos = positions.get(s);
        if (pos && pos.entryTime < event.time) {
          const sign = pos.direction === 'long' ? 1 : -1;
          const cost = sign * event.rate * pos.quantity * series[s].candles[i].open;
          pos.fundingCost += cost;
          cash -= cost;
        }
      }
    }

    // Exits.
    for (const pos of [...positions.values()]) {
      const bar = series[pos.seriesIndex].candles[i];
      const sign = pos.direction === 'long' ? 1 : -1;
      const stopHit = sign === 1 ? bar.low <= pos.stop : bar.high >= pos.stop;
      const targetHit = sign === 1
        ? bar.high >= pos.takeProfit : bar.low <= pos.takeProfit;
      if (stopHit) {
        const raw = sign === 1 ? Math.min(bar.open, pos.stop) : Math.max(bar.open, pos.stop);
        closePosition(pos, i, raw, pos.trailingActive ? 'trailing-stop' : 'stop');
      } else if (targetHit && !params.ignoreTakeProfit) {
        const raw = sign === 1
          ? Math.max(bar.open, pos.takeProfit) : Math.min(bar.open, pos.takeProfit);
        closePosition(pos, i, raw, 'take-profit');
      } else if (params.maxHoldingBars != null &&
        i - pos.entryIndex + 1 >= params.maxHoldingBars) {
        closePosition(pos, i, bar.close, 'time');
      } else if (trailingMultiple !== null && pos.atr > 0) {
        pos.extreme = sign === 1
          ? Math.max(pos.extreme, bar.high) : Math.min(pos.extreme, bar.low);
        const trailed = pos.extreme - sign * trailingMultiple * pos.atr;
        if (sign === 1 ? trailed > pos.stop : trailed < pos.stop) {
          pos.stop = trailed;
          pos.trailingActive = true;
        }
      }
    }

    for (let s = 0; s < series.length; s++) {
      const signal = signalsBySeries[s].get(i);
      if (signal) {
        if (positions.has(s) || pending.has(s) || i === bars - 1) skippedSignals++;
        else pending.set(s, signal);
      }
    }

    const equity = markEquity(i);
    peakEquity = Math.max(peakEquity, equity);
    equityCurve.push({ time: series[0].candles[i].time, equity });
  }

  for (const pos of [...positions.values()]) {
    const last = series[pos.seriesIndex].candles[bars - 1];
    closePosition(pos, bars - 1, last.close, 'end-of-data');
  }
  if (bars > 0) {
    equityCurve[equityCurve.length - 1] = {
      time: series[0].candles[bars - 1].time, equity: cash,
    };
  }

  const wins = trades.filter(t => t.pnl > 0);
  const grossProfit = wins.reduce((sum, t) => sum + t.pnl, 0);
  const grossLoss = -trades.filter(t => t.pnl < 0).reduce((sum, t) => sum + t.pnl, 0);
  const returns: number[] = [];
  for (let i = 1; i < equityCurve.length; i++) {
    if (equityCurve[i - 1].equity > 0) {
      returns.push(equityCurve[i].equity / equityCurve[i - 1].equity - 1);
    }
  }
  let sharpe = 0;
  if (returns.length > 1) {
    const mean = returns.reduce((a, b) => a + b, 0) / returns.length;
    const variance = returns.reduce((a, b) => a + (b - mean) ** 2, 0) / (returns.length - 1);
    const std = Math.sqrt(variance);
    if (std > 0) sharpe = (mean / std) * Math.sqrt(periodsPerYear);
  }
  return {
    trades, equityCurve, initialEquity, finalEquity: cash,
    totalReturn: cash / initialEquity - 1,
    maxDrawdown: maxDrawdown(equityCurve.map(p => p.equity)).maxDrawdown,
    sharpe,
    winRate: trades.length ? wins.length / trades.length : 0,
    profitFactor: grossLoss > 0 ? grossProfit / grossLoss : grossProfit > 0 ? Infinity : 0,
    tradeCount: trades.length, skippedSignals, budgetRejectedSignals,
    maxConcurrentRisk, pauseBars,
  };
}
