/** Pure statistics for alpha factor evaluation. No lookahead helpers here:
 * callers align factor values (known at bar close) with forward returns. */

export function mean(xs: readonly number[]): number {
  return xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : NaN;
}

export function stdev(xs: readonly number[]): number {
  if (xs.length < 2) return NaN;
  const m = mean(xs);
  return Math.sqrt(xs.reduce((a, b) => a + (b - m) ** 2, 0) / (xs.length - 1));
}

export function pearson(xs: readonly number[], ys: readonly number[]): number {
  const n = Math.min(xs.length, ys.length);
  if (n < 3) return NaN;
  const mx = mean(xs.slice(0, n)), my = mean(ys.slice(0, n));
  let num = 0, dx = 0, dy = 0;
  for (let i = 0; i < n; i++) {
    num += (xs[i] - mx) * (ys[i] - my);
    dx += (xs[i] - mx) ** 2; dy += (ys[i] - my) ** 2;
  }
  return dx > 0 && dy > 0 ? num / Math.sqrt(dx * dy) : NaN;
}

/** Average ranks, ties share the mean rank. */
export function ranks(xs: readonly number[]): number[] {
  const order = xs.map((v, i) => [v, i] as const).sort((a, b) => a[0] - b[0]);
  const out = new Array<number>(xs.length);
  let i = 0;
  while (i < order.length) {
    let j = i;
    while (j + 1 < order.length && order[j + 1][0] === order[i][0]) j++;
    const avg = (i + j) / 2 + 1;
    for (let k = i; k <= j; k++) out[order[k][1]] = avg;
    i = j + 1;
  }
  return out;
}

export function spearman(xs: readonly number[], ys: readonly number[]): number {
  return pearson(ranks(xs), ranks(ys));
}

export function quantile(sorted: readonly number[], q: number): number {
  if (!sorted.length) return NaN;
  const pos = q * (sorted.length - 1);
  const lo = Math.floor(pos), hi = Math.ceil(pos);
  return lo === hi ? sorted[lo] : sorted[lo] + (sorted[hi] - sorted[lo]) * (pos - lo);
}

/** Deterministic RNG so bootstrap results are reproducible. */
export function mulberry32(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export interface BootstrapResult {
  estimate: number; ciLow: number; ciHigh: number; se: number;
  effectiveSampleSize: number; blocks: number;
}

/** Moving-block bootstrap of a statistic over paired series. Blocks preserve
 * serial dependence; effective sample size compares bootstrap SE with the
 * iid SE of the same statistic approximated by 1/sqrt(n) scaling. */
export function blockBootstrap(
  xs: readonly number[], ys: readonly number[],
  stat: (a: number[], b: number[]) => number,
  options: { blockLength?: number; iterations?: number; seed?: number } = {},
): BootstrapResult {
  const n = Math.min(xs.length, ys.length);
  const estimate = stat(xs.slice(0, n), ys.slice(0, n));
  if (n < 20 || !Number.isFinite(estimate)) {
    return { estimate, ciLow: NaN, ciHigh: NaN, se: NaN, effectiveSampleSize: n, blocks: 0 };
  }
  const blockLength = options.blockLength ?? Math.max(5, Math.round(Math.cbrt(n) * 2));
  const iterations = options.iterations ?? 500;
  const rand = mulberry32(options.seed ?? 42);
  const values: number[] = [];
  const blocksPerDraw = Math.ceil(n / blockLength);
  for (let it = 0; it < iterations; it++) {
    const a: number[] = [], b: number[] = [];
    for (let k = 0; k < blocksPerDraw; k++) {
      const start = Math.floor(rand() * (n - blockLength + 1));
      for (let j = 0; j < blockLength && a.length < n; j++) {
        a.push(xs[start + j]); b.push(ys[start + j]);
      }
    }
    const v = stat(a, b);
    if (Number.isFinite(v)) values.push(v);
  }
  values.sort((p, q) => p - q);
  const se = stdev(values);
  // For correlation-like statistics iid SE ~ 1/sqrt(n); ESS deflates n by
  // the variance inflation from dependence.
  const iidSe = 1 / Math.sqrt(n);
  const ess = se > 0 ? Math.min(n, Math.round(n * (iidSe / se) ** 2)) : n;
  return {
    estimate,
    ciLow: quantile(values, 0.025),
    ciHigh: quantile(values, 0.975),
    se, effectiveSampleSize: Math.max(1, ess), blocks: blocksPerDraw,
  };
}

/** Two-sided p-value from a normal approximation of estimate/se. */
export function normalPValue(estimate: number, se: number): number {
  if (!Number.isFinite(estimate) || !Number.isFinite(se) || se <= 0) return NaN;
  const z = Math.abs(estimate / se);
  // Abramowitz-Stegun erf approximation.
  const t = 1 / (1 + 0.3275911 * z / Math.SQRT2);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t
    - 0.284496736) * t + 0.254829592) * t * Math.exp(-(z ** 2) / 2);
  return Math.max(0, Math.min(1, 1 - y));
}

/** Benjamini-Hochberg FDR q-values, same order as input. */
export function benjaminiHochberg(pValues: readonly number[]): number[] {
  const m = pValues.length;
  const order = pValues.map((p, i) => [p, i] as const)
    .filter(([p]) => Number.isFinite(p)).sort((a, b) => a[0] - b[0]);
  const out = new Array<number>(m).fill(NaN);
  let prev = 1;
  for (let k = order.length - 1; k >= 0; k--) {
    const [p, i] = order[k];
    prev = Math.min(prev, (p * m) / (k + 1));
    out[i] = Math.min(1, prev);
  }
  return out;
}
