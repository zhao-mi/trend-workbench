import type { Candle } from '../market-types.ts';
import { lastAtOrBefore, type FundingRatePoint } from '../strategy/perp.ts';
import type { TakerVolumePoint } from './data.ts';
import type { FactorSeries, Hypothesis } from './evaluate.ts';
import { mean, stdev } from './stats.ts';

/** Hypothesis registry. Every factor is registered before looking at its
 * results: profit source, counterparty, expected direction/horizon and
 * invalidation. Results are reported for all registered factors. */
export const HYPOTHESES: Hypothesis[] = [
  {
    id: 'funding-extreme',
    name: '资金费率极端值（拥挤反转）',
    profitSource: '极端正资金费率意味着多头拥挤并持续付费持有，边际买盘耗尽后价格更易回落；极端负费率镜像。收益来自拥挤仓位的被迫减仓与费率均值回归。',
    counterparty: '追涨杀跌的杠杆交易者为维持仓位支付费率，情绪驱动使其在极端区仍不离场。',
    expectedDirection: -1,
    expectedHorizonsBars: [3, 6, 12],
    invalidation: '预期 horizon 上 RankIC 与假设同号且置信区间不含 0，或扣成本价差为正，则假设不成立需重登记。',
    dataSource: 'OKX 永续资金费率（约 3 个月）+ Binance Vision 归档补长历史，分开标注',
  },
  {
    id: 'basis',
    name: '现货-永续基差',
    profitSource: '永续相对现货溢价过高反映杠杆多头需求过热，基差向资金费率隐含水平回归时永续相对走弱；折价镜像。',
    counterparty: '用永续加杠杆的方向交易者推高溢价，套利资金受保证金与费率约束不能瞬间抹平。',
    expectedDirection: -1,
    expectedHorizonsBars: [1, 2, 3, 6],
    invalidation: '基差对未来收益无负向预测力，或效应小于双边成本，则不成立。',
    dataSource: 'OKX 现货与永续 4H K 线收盘价差',
  },
  {
    id: 'orderflow-imbalance',
    name: '主动买卖订单流不平衡',
    profitSource: '主动买入持续大于主动卖出反映未完成的大额买入计划与信息交易，短期价格延续方向压力。',
    counterparty: '被动挂单的做市与限价交易者为提供流动性承担逆向选择，订单拆分使压力跨时段延续。',
    expectedDirection: 1,
    expectedHorizonsBars: [1, 2, 3],
    invalidation: '订单流不平衡对未来 1-3 根收益无正向预测力，或数据覆盖不足无法判定。',
    dataSource: 'OKX rubik taker-volume SPOT 1H（约 30 天），CONTRACTS 约 3 天',
  },
  {
    id: 'volatility-state',
    name: '波动率状态（已实现波动分位）',
    profitSource: '波动率聚集与风险溢价使高波动状态下后续收益分布与风险补偿不同；低波动压缩后方向运动幅度放大。本因子先测方向预测力，不预设波动择时收益。',
    counterparty: '被迫去杠杆与保证金约束使高波动期卖压/买压非线性放大。',
    expectedDirection: -1,
    expectedHorizonsBars: [3, 6, 12],
    invalidation: '波动分位对未来收益方向无稳定预测力（仅预测幅度）则方向假设不成立，降级为风险状态变量。',
    dataSource: 'OKX 现货 4H 已实现波动（滚动收益标准差的历史分位，因果计算）',
  },
  {
    id: 'lead-lag',
    name: '跨资产领先滞后（BTC 领先 ETH/SOL）',
    profitSource: 'BTC 是加密市场主要信息与资金入口，其价格发现先于 ETH/SOL，滞后资产在随后数根 K 线补涨补跌。',
    counterparty: '只交易单一资产、调仓较慢的参与者与跨资产套利的资金/延迟约束。',
    expectedDirection: 1,
    expectedHorizonsBars: [1, 2, 3],
    invalidation: 'BTC 上一根收益对 ETH/SOL 未来收益无正向预测力，或效应小于成本，则不成立。',
    dataSource: 'OKX 现货 4H 多标的同步序列',
  },
];

function series(
  factorId: string, symbol: string, bars: readonly Candle[],
  values: (number | null)[],
): FactorSeries {
  return { factorId, symbol, times: bars.map(b => b.time), values };
}

/** Trailing z-score of the latest funding rate known at each bar close.
 * Bar close time = open time + barSeconds; funding stamped after close is
 * never used. */
export function fundingExtremeFactor(
  symbol: string, bars: readonly Candle[],
  funding: readonly FundingRatePoint[],
  barSeconds = 4 * 3600, lookbackPeriods = 90,
): FactorSeries {
  const values = bars.map(bar => {
    const closeTime = bar.time + barSeconds;
    const latest = lastAtOrBefore(funding, closeTime);
    if (!latest) return null;
    const window = funding.filter(p => p.time <= closeTime).slice(-lookbackPeriods);
    if (window.length < 30) return null;
    const rates = window.map(p => p.rate);
    const sd = stdev(rates);
    return sd > 0 ? (latest.rate - mean(rates)) / sd : null;
  });
  return series('funding-extreme', symbol, bars, values);
}

/** Swap close / spot close - 1, aligned by bar open time. */
export function basisFactor(
  symbol: string, spotBars: readonly Candle[], swapBars: readonly Candle[],
): FactorSeries {
  const swapByTime = new Map(swapBars.map(b => [b.time, b.close]));
  const values = spotBars.map(bar => {
    const swapClose = swapByTime.get(bar.time);
    return swapClose && bar.close > 0 ? swapClose / bar.close - 1 : null;
  });
  return series('basis', symbol, spotBars, values);
}

/** Taker buy share minus sell share aggregated over the 4H bar window.
 * Hourly points stamped at hour open; only hours fully inside the bar and
 * completed by bar close are used. */
export function orderflowFactor(
  symbol: string, bars: readonly Candle[],
  taker: readonly TakerVolumePoint[], barSeconds = 4 * 3600,
): FactorSeries {
  const values = bars.map(bar => {
    const inBar = taker.filter(p => p.time >= bar.time && p.time + 3600 <= bar.time + barSeconds);
    if (inBar.length < 4) return null;
    const buy = inBar.reduce((a, p) => a + p.buyVolume, 0);
    const sell = inBar.reduce((a, p) => a + p.sellVolume, 0);
    return buy + sell > 0 ? (buy - sell) / (buy + sell) : null;
  });
  return series('orderflow-imbalance', symbol, bars, values);
}

/** Realized volatility percentile: trailing 42-bar return stdev ranked
 * against its own trailing 1000-bar history (causal, expanding warmup). */
export function volatilityStateFactor(
  symbol: string, bars: readonly Candle[],
  volWindow = 42, rankWindow = 1000,
): FactorSeries {
  const returns: (number | null)[] = bars.map((bar, i) =>
    i > 0 && bars[i - 1].close > 0 ? Math.log(bar.close / bars[i - 1].close) : null);
  const vols: (number | null)[] = bars.map((_, i) => {
    if (i < volWindow) return null;
    const window = returns.slice(i - volWindow + 1, i + 1)
      .filter((r): r is number => r !== null);
    return window.length === volWindow ? stdev(window) : null;
  });
  const values = vols.map((vol, i) => {
    if (vol === null) return null;
    const history = vols.slice(Math.max(0, i - rankWindow), i)
      .filter((v): v is number => v !== null);
    if (history.length < 200) return null;
    return history.filter(v => v <= vol).length / history.length;
  });
  return series('volatility-state', symbol, bars, values);
}

/** Leader's previous-bar log return as the factor for a follower asset.
 * Bars must be time-aligned; missing leader bars yield null. */
export function leadLagFactor(
  symbol: string, followerBars: readonly Candle[], leaderBars: readonly Candle[],
): FactorSeries {
  const leaderClose = new Map(leaderBars.map(b => [b.time, b.close]));
  const values = followerBars.map((bar, i) => {
    if (i === 0) return null;
    const prev = followerBars[i - 1];
    const leaderNow = leaderClose.get(prev.time);
    const leaderPrevBar = followerBars[i - 2];
    const leaderPrev = leaderPrevBar ? leaderClose.get(leaderPrevBar.time) : undefined;
    return leaderNow && leaderPrev && leaderPrev > 0
      ? Math.log(leaderNow / leaderPrev) : null;
  });
  return series('lead-lag', symbol, followerBars, values);
}

/** Causal volatility regime labels from the volatility percentile factor. */
export function volatilityRegimeLabels(
  volFactor: FactorSeries,
): (string | null)[] {
  return volFactor.values.map(v =>
    v === null ? null : v < 1 / 3 ? 'low-volatility' : v < 2 / 3 ? 'mid-volatility' : 'high-volatility');
}
