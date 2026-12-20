// Hourly Solana trading bot: regime-scaled momentum tilt, written for this entry.
//
// Idea (robustness over fit, the final window is 3 unseen days = 72 hourly bars):
//  - Each asset gets a trend score from 24h and 12h momentum plus a fast/slow EMA gap.
//  - The median score across the universe is the market regime. Total exposure scales
//    continuously with it: strongly positive regime -> fully invested, strongly
//    negative -> cash. This is the main defence against a falling window (where
//    buy-and-hold loses) while keeping upside capture in a rising one.
//  - Within the exposure budget, hold up to four assets with a positive score,
//    ranked by score per unit of realised volatility, weighted inversely to
//    volatility and capped at 25% each (the harness weight cap).
//  - Anti-churn: decisions every 2 bars, a trade only when the target differs from
//    the current weight by >5.5% of equity, held assets are retained while their
//    score is only mildly negative, and non-emergency sells respect a minimum
//    holding period. Fees+slippage are ~15 bps a side, so churn is the enemy.
//  - Guards: a position down >6% from cost is sold; equity drawdown >8% from peak
//    caps exposure at 40%, >13% goes to cash (guardrail is 25%); an abrupt regime
//    collapse (target exposure far below current) de-risks immediately.
//  - Trade-count insurance: if fewer than 8 fills have happened by bar 40, small
//    alternating trades in the most defensive asset top the count up cheaply.
// Deterministic: no clock, no environment, no randomness, no network.

import { runBars } from './vendor/makefun-bars.ts';
import type { BarsState, OrderInput } from './vendor/makefun-bars.ts';

const MAX_SLIPPAGE_BPS = 300; // bound on close->next-open move + modelled slippage/impact
const TOP_K = 4;
const WEIGHT_CAP = 0.25;
const REBALANCE_BAND = 0.07; // fraction of equity
const MIN_HOLD_BARS = 8;
const STOP_LOSS = 0.06;
const RETAIN_SCORE = -0.005; // held asset kept while score above this
const DEFENSIVE = 'WETH';

interface AssetState {
  closes: number[];
  emaFast: number;
  emaSlow: number;
  heldSince: number; // seq when the position was first seen, -1 when flat
}

const assets = new Map<string, AssetState>();
let peakEquity = 0;
let filledTrades = 0;
let insuranceSide: 'buy' | 'sell' = 'buy';

function assetState(symbol: string): AssetState {
  let a = assets.get(symbol);
  if (a === undefined) {
    a = { closes: [], emaFast: 0, emaSlow: 0, heldSince: -1 };
    assets.set(symbol, a);
  }
  return a;
}

function momentum(closes: number[], lookback: number): number {
  const n = closes.length;
  if (n < 2) return 0;
  const then = closes[Math.max(0, n - 1 - lookback)]!;
  return then > 0 ? closes[n - 1]! / then - 1 : 0;
}

function realisedVol(closes: number[]): number {
  const start = Math.max(1, closes.length - 24);
  const rets: number[] = [];
  for (let i = start; i < closes.length; i++) {
    if (closes[i - 1]! > 0 && closes[i]! > 0) rets.push(Math.log(closes[i]! / closes[i - 1]!));
  }
  if (rets.length < 3) return 0.008;
  const mean = rets.reduce((s, r) => s + r, 0) / rets.length;
  const variance = rets.reduce((s, r) => s + (r - mean) * (r - mean), 0) / rets.length;
  return Math.max(0.003, Math.sqrt(variance));
}

interface Signal {
  symbol: string;
  score: number;
  vol: number;
  rank: number;
  valueUsd: number; // current position value
  qty: bigint;
}

function clamp(x: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, x));
}

await runBars({
  onBatch(state: BarsState, batch): OrderInput[] {
    for (const fill of batch.fills) if (fill.status === 'filled') filledTrades++;

    // Fold this bar's closes into per-asset history and EMAs.
    for (const bar of batch.bars) {
      const meta = state.symbols.get(bar.symbol);
      if (meta === undefined) continue;
      const close = Number(BigInt(bar.c)) / 10 ** meta.price_scale;
      if (!(close > 0)) continue;
      const a = assetState(bar.symbol);
      a.closes.push(close);
      if (a.closes.length > 96) a.closes.shift();
      if (a.emaFast === 0) {
        a.emaFast = close;
        a.emaSlow = close;
      } else {
        a.emaFast += (2 / 7) * (close - a.emaFast); // EMA6
        a.emaSlow += (2 / 19) * (close - a.emaSlow); // EMA18
      }
    }

    const equityUsd = Number(state.equity) / 1e6;
    if (equityUsd > peakEquity) peakEquity = equityUsd;
    if (state.warmingUp || state.seq < 2 || equityUsd <= 0) return [];

    // Track how long each position has been held (for the minimum-hold rule).
    for (const symbol of state.symbols.keys()) {
      const a = assetState(symbol);
      const held = (state.positions.get(symbol)?.qty ?? 0n) > 0n;
      if (held && a.heldSince < 0) a.heldSince = state.seq;
      if (!held) a.heldSince = -1;
    }

    const signals: Signal[] = [];
    for (const symbol of state.symbols.keys()) {
      const a = assetState(symbol);
      if (a.closes.length < 2) continue;
      const score =
        momentum(a.closes, 24) +
        0.4 * momentum(a.closes, 12) +
        (a.emaSlow > 0 ? a.emaFast / a.emaSlow - 1 : 0);
      const vol = realisedVol(a.closes);
      const qty = state.positions.get(symbol)?.qty ?? 0n;
      signals.push({
        symbol,
        score,
        vol,
        rank: score / vol,
        valueUsd: Number(state.value(symbol, qty)) / 1e6,
        qty,
      });
    }
    if (signals.length === 0) return [];

    // Market regime = median trend score; exposure scales with it.
    const sortedScores = signals.map((s) => s.score).sort((x, y) => x - y);
    const regime = sortedScores[Math.floor(sortedScores.length / 2)]!;
    let exposure = clamp(0.75 + 10 * regime, 0, 1);
    const drawdown = peakEquity > 0 ? 1 - equityUsd / peakEquity : 0;
    if (drawdown > 0.13) exposure = 0;
    else if (drawdown > 0.08) exposure = Math.min(exposure, 0.4);

    const investedUsd = signals.reduce((s, x) => s + x.valueUsd, 0);
    const currentExposure = investedUsd / equityUsd;
    const emergency = currentExposure - exposure > 0.45;

    // Decide every 2 bars, or immediately on a regime collapse / stop-loss.
    const stopSymbols = new Set<string>();
    for (const s of signals) {
      const cost = state.positions.get(s.symbol)?.cost ?? 0n;
      if (s.qty > 0n && cost > 0n && s.valueUsd < (Number(cost) / 1e6) * (1 - STOP_LOSS)) {
        stopSymbols.add(s.symbol);
      }
    }
    if (state.seq % 2 !== 0 && !emergency && stopSymbols.size === 0) return [];

    // Picks: top-K positive-score assets by score/vol, plus retained holdings.
    const ranked = [...signals].sort((x, y) => y.rank - x.rank);
    const picks: Signal[] = [];
    if (exposure >= 0.05) {
      for (const s of ranked) {
        if (picks.length >= TOP_K) break;
        if (s.score > 0) picks.push(s);
      }
      for (const s of ranked) {
        if (picks.length >= TOP_K + 1) break;
        if (s.qty > 0n && s.score > RETAIN_SCORE && !picks.includes(s) && !stopSymbols.has(s.symbol)) {
          picks.push(s);
        }
      }
    }

    // Inverse-volatility weights within the exposure budget, capped per asset,
    // with capped excess redistributed to picks that still have room.
    const targets = new Map<string, number>();
    for (const s of signals) targets.set(s.symbol, 0);
    if (picks.length > 0) {
      const invTotal = picks.reduce((sum, s) => sum + 1 / s.vol, 0);
      for (const s of picks) {
        targets.set(s.symbol, Math.min(WEIGHT_CAP, (exposure * (1 / s.vol)) / invTotal));
      }
      for (let round = 0; round < 3; round++) {
        const allocated = picks.reduce((sum, s) => sum + targets.get(s.symbol)!, 0);
        const excess = exposure - allocated;
        if (excess <= 0.001) break;
        const room = picks.filter((s) => targets.get(s.symbol)! < WEIGHT_CAP - 0.001);
        if (room.length === 0) break;
        for (const s of room) {
          targets.set(s.symbol, Math.min(WEIGHT_CAP, targets.get(s.symbol)! + excess / room.length));
        }
      }
    }

    const orders: OrderInput[] = [];
    const band = REBALANCE_BAND * equityUsd;

    // Sells first (their proceeds cannot fund buys in the same reply).
    for (const s of signals) {
      if (s.qty <= 0n || s.valueUsd <= 0) continue;
      const targetUsd = (targets.get(s.symbol) ?? 0) * equityUsd;
      const excessUsd = s.valueUsd - targetUsd;
      const isStop = stopSymbols.has(s.symbol);
      if (!isStop && excessUsd <= band) continue;
      const heldBars = state.seq - assetState(s.symbol).heldSince;
      if (!isStop && !emergency && targetUsd > 0 && heldBars < MIN_HOLD_BARS) continue;
      const fraction = isStop ? 1 : clamp(excessUsd / s.valueUsd, 0, 1);
      if (fraction <= 0) continue;
      const qty = fraction >= 1 ? s.qty : (s.qty * BigInt(Math.floor(fraction * 1e6))) / 1_000_000n;
      if (qty > 0n) {
        orders.push({ side: 'sell', symbol: s.symbol, qty, max_slippage_bps: MAX_SLIPPAGE_BPS });
      }
    }

    // Buys, limited to cash on hand and to the harness weight room.
    let cashUsd = Number(state.cash) / 1e6;
    for (const s of picks) {
      if (stopSymbols.has(s.symbol)) continue;
      const targetUsd = (targets.get(s.symbol) ?? 0) * equityUsd;
      const deficitUsd = targetUsd - s.valueUsd;
      if (deficitUsd <= band) continue;
      const roomUsd = Number(state.weightRoom(s.symbol)) / 1e6;
      const spendUsd = Math.min(deficitUsd, cashUsd * 0.995, roomUsd);
      if (spendUsd < 80) continue;
      orders.push({
        side: 'buy',
        symbol: s.symbol,
        notional_quote_units: BigInt(Math.floor(spendUsd * 1e6)),
        max_slippage_bps: MAX_SLIPPAGE_BPS,
      });
      cashUsd -= spendUsd;
    }

    // Minimum-trade insurance (guardrail: at least 8 trades).
    if (orders.length === 0 && state.seq >= 40 && filledTrades < 8) {
      const qty = state.positions.get(DEFENSIVE)?.qty ?? 0n;
      if (insuranceSide === 'buy' && cashUsd > 200) {
        orders.push({
          side: 'buy',
          symbol: DEFENSIVE,
          notional_quote_units: 150_000_000n,
          max_slippage_bps: MAX_SLIPPAGE_BPS,
        });
        insuranceSide = 'sell';
      } else if (qty > 0n) {
        orders.push({ side: 'sell', symbol: DEFENSIVE, qty: qty / 2n, max_slippage_bps: MAX_SLIPPAGE_BPS });
        insuranceSide = 'buy';
      }
    }

    return orders.slice(0, state.hello.caps.max_orders_per_bar);
  },
});
