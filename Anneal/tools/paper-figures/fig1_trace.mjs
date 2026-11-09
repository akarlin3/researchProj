/**
 * Fig. 1 trace & chimera-identity diagnostics generator — regenerates the chosen
 * example run DETERMINISTICALLY from its logged seed using the SHIPPED-identical
 * RK4 core (chimera-campaign/integrator.mjs), records:
 *   - Per-population order parameters R1, R2, R_incoh = min(R1,R2), R_sync = max(R1,R2)
 *   - Inter-population coherence contrast Delta_R(t) = |R1(t) - R2(t)|
 *   - Kemeth-Haugland-Krischer correlation metric g_0(t)
 *   - Space-time phase raster theta_i(t) (co-rotating frame relative to Phi_1(t))
 *     from initialization (t=0), burn-in (t_burn=10s), metastable chimera plateau
 *     and grazes (t_graze=83.2s), to sudden collapse (t_abs=221.9s) and global sync
 *   - Polar phase-distribution snapshots of Population 1 (coherent cluster) vs.
 *     Population 2 (incoherent halo) during the chimera plateau and after collapse
 *   - Empirical instantaneous frequency profiles <dtheta_i/dt> and phase-velocity
 *     distributions confirming locked coherent frequency vs. bell-shaped drifted
 *     incoherent profile.
 *
 * Usage: node tools/paper-figures/fig1_trace.mjs > paper_figures/fig1_trace.json
 */
import { readFileSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  mulberry32,
  seedChimera,
  orderParam,
  makeScratch,
  rk4StepInPlace,
  TAU,
} from '../chimera-campaign/integrator.mjs';
import { makeLabeler } from '../absorption-recampaign/labeling.mjs';
import { breathPeriod } from '../absorption-recampaign/breath.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const cfg = JSON.parse(
  readFileSync(resolve(__dirname, 'figures.config.json'), 'utf8'),
);
const F = cfg.fig1;

const Np = F.N;
const A = F.A;
const beta = F.beta;
const dt = F.dt;
const seed = F.seed;
const sampleStride = F.sampleStride;
const tMax = F.trace_horizon_s;

const mu = (1 + A) / 2;
const nu = (1 - A) / 2;
const alpha = Math.PI / 2 - beta;
const n = 2 * Np;

const label = {
  theta: F.criterion.theta,
  W: F.criterion.W,
  T_v: F.criterion.T_v,
  recThresh: F.criterion.recoveryThreshold,
  recWin: F.criterion.recoveryWindowSec,
};

function wrapSigned(angle) {
  return (((angle + Math.PI) % TAU) + TAU) % TAU - Math.PI;
}

function instVelocities(phases, Np, mu, nu, alpha, op1, op2) {
  const v = new Array(2 * Np);
  for (let i = 0; i < Np; i++) {
    const th = phases[i];
    v[i] =
      mu * op1.R * Math.sin(op1.Phi - th - alpha) +
      nu * op2.R * Math.sin(op2.Phi - th - alpha);
  }
  for (let i = Np; i < 2 * Np; i++) {
    const th = phases[i];
    v[i] =
      mu * op2.R * Math.sin(op2.Phi - th - alpha) +
      nu * op1.R * Math.sin(op1.Phi - th - alpha);
  }
  return v;
}

const phases = seedChimera(Np, mulberry32(seed));
const scratch = makeScratch(n);

// Order indices within Pop 1 and Pop 2 by initial phase at t=0 for clean raster visualization
const initOp1 = orderParam(phases, 0, Np);
const initOp2 = orderParam(phases, Np, Np);
const idxPop1 = Array.from({ length: Np }, (_, i) => i).sort(
  (a, b) =>
    wrapSigned(phases[a] - initOp1.Phi) - wrapSigned(phases[b] - initOp1.Phi),
);
const idxPop2 = Array.from({ length: Np }, (_, i) => Np + i).sort(
  (a, b) =>
    wrapSigned(phases[a] - initOp2.Phi) - wrapSigned(phases[b] - initOp2.Phi),
);
const rasterOrder = [...idxPop1, ...idxPop2];

const nSteps = Math.round(tMax / dt);
const sampleEvery = Math.max(1, Math.round(sampleStride / dt));
const sampleDt = sampleEvery * dt;
const rasterEvery = Math.max(1, Math.round(0.5 / dt)); // 0.5 s stride for phase raster

const labeler = makeLabeler(sampleDt, label);
const R1 = [];
const R2 = [];
const Rincoh = [];
const Rsync = [];
const DeltaR = [];
const kemethG0 = [];

const rasterT = [];
const rasterPhasesRel = []; // [time_idx][osc_idx in rasterOrder] in [-pi, pi)

const unwrapped = Float64Array.from(phases);
const prevPhases = Float64Array.from(phases);
let uBurn = null,
  uPreAbs = null,
  uTrough1 = null,
  uTrough2 = null,
  uPost1 = null,
  uPost2 = null;

const snapshots = {};
const velSamplesPop1 = [];
const velSamplesPop2 = [];
const deltaCoh = 0.25; // Kemeth phase coherence threshold (rad)

function recordSnapshot(name, tNow) {
  const op1 = orderParam(phases, 0, Np);
  const op2 = orderParam(phases, Np, Np);
  const vels = instVelocities(phases, Np, mu, nu, alpha, op1, op2);
  snapshots[name] = {
    t: tNow,
    R1: op1.R,
    Phi1: op1.Phi,
    R2: op2.R,
    Phi2: op2.Phi,
    DeltaR: Math.abs(op1.R - op2.R),
    pop1_phases: Array.from(phases.slice(0, Np)),
    pop2_phases: Array.from(phases.slice(Np, 2 * Np)),
    pop1_rel: Array.from(phases.slice(0, Np)).map((th) =>
      wrapSigned(th - op1.Phi),
    ),
    pop2_rel: Array.from(phases.slice(Np, 2 * Np)).map((th) =>
      wrapSigned(th - op1.Phi),
    ),
    pop1_vel: vels.slice(0, Np),
    pop2_vel: vels.slice(Np, 2 * Np),
  };
}

function sampleAt(step) {
  const tNow = step * dt;
  const op1 = orderParam(phases, 0, Np);
  const op2 = orderParam(phases, Np, Np);
  const r1 = op1.R;
  const r2 = op2.R;
  R1.push(r1);
  R2.push(r2);
  const lo = r1 < r2 ? r1 : r2;
  const hi = r1 < r2 ? r2 : r1;
  Rincoh.push(lo);
  Rsync.push(hi);
  DeltaR.push(Math.abs(r1 - r2));

  const phiCoh = r1 >= r2 ? op1.Phi : op2.Phi;
  let cohCount = 0;
  for (let i = 0; i < n; i++) {
    if (Math.abs(wrapSigned(phases[i] - phiCoh)) < deltaCoh) cohCount++;
  }
  kemethG0.push(cohCount / n);

  labeler.push(lo);

  // Collect instantaneous velocities during metastable chimera plateau [15s, 210s]
  if (tNow >= 15.0 && tNow <= 210.0 && step % 10 === 0) {
    const vels = instVelocities(phases, Np, mu, nu, alpha, op1, op2);
    for (let i = 0; i < Np; i++) velSamplesPop1.push(vels[i]);
    for (let i = Np; i < 2 * Np; i++) velSamplesPop2.push(vels[i]);
  }
}

function sampleRaster(step) {
  const tNow = step * dt;
  if (tNow > 260.0) return;
  const op1 = orderParam(phases, 0, Np);
  rasterT.push(Number(tNow.toFixed(2)));
  const row = new Array(n);
  for (let k = 0; k < n; k++) {
    const oscIdx = rasterOrder[k];
    row[k] = Number(wrapSigned(phases[oscIdx] - op1.Phi).toFixed(4));
  }
  rasterPhasesRel.push(row);
}

sampleAt(0);
sampleRaster(0);
recordSnapshot('init', 0.0);

for (let step = 1; step <= nSteps; step++) {
  rk4StepInPlace(phases, Np, mu, nu, alpha, dt, scratch);
  for (let i = 0; i < n; i++) {
    let diff = phases[i] - prevPhases[i];
    if (diff > Math.PI) diff -= TAU;
    if (diff < -Math.PI) diff += TAU;
    unwrapped[i] += diff;
    prevPhases[i] = phases[i];
  }
  const tNow = step * dt;
  if (step % sampleEvery === 0) sampleAt(step);
  if (step % rasterEvery === 0) sampleRaster(step);

  if (Math.abs(tNow - 10.0) < 0.5 * dt) uBurn = Float64Array.from(unwrapped);
  if (Math.abs(tNow - 205.0) < 0.5 * dt) uPreAbs = Float64Array.from(unwrapped);
  if (Math.abs(tNow - 40.0) < 0.5 * dt) uTrough1 = Float64Array.from(unwrapped);
  if (Math.abs(tNow - 56.0) < 0.5 * dt) uTrough2 = Float64Array.from(unwrapped);
  if (Math.abs(tNow - 235.0) < 0.5 * dt) uPost1 = Float64Array.from(unwrapped);
  if (Math.abs(tNow - 260.0) < 0.5 * dt) uPost2 = Float64Array.from(unwrapped);

  if (Math.abs(tNow - 48.0) < 0.5 * dt) recordSnapshot('chimera', 48.0);
  if (Math.abs(tNow - 255.0) < 0.5 * dt) recordSnapshot('sync', 255.0);
}

const lab = labeler.result(tMax);

const absIdx = lab.abs_censored
  ? Rincoh.length
  : Math.round(lab.t_abs / sampleDt);
const pre = Rincoh.slice(0, Math.min(absIdx, Rincoh.length));
const bp = breathPeriod(pre, sampleDt);

const { SYNC_HI, INCOH_LO, COLLAPSE_HOLD_S } = F.supervisor;
const holdNeed = Math.max(1, Math.round(COLLAPSE_HOLD_S / sampleDt));
const firings = [];
{
  let start = -1;
  const flushEpisode = (s, e) => {
    if (e - s >= holdNeed) {
      firings.push({
        fire_idx: s + holdNeed - 1,
        fire_t: (s + holdNeed - 1) * sampleDt,
        start_t: s * sampleDt,
        end_t: (e - 1) * sampleDt,
      });
    }
  };
  for (let i = 0; i < Rincoh.length; i++) {
    const alive = Rsync[i] > SYNC_HI && Rincoh[i] < INCOH_LO;
    const notAlive = !alive;
    if (notAlive && start < 0) start = i;
    if (!notAlive && start >= 0) {
      flushEpisode(start, i);
      start = -1;
    }
  }
  if (start >= 0) flushEpisode(start, Rincoh.length);
}

const breathPeaks = (bp.peaks || []).map((p) => ({ idx: p, t: p * sampleDt }));

// Compute frequency profiles
const omegaPlateau = Array.from(
  { length: n },
  (_, i) => (uPreAbs[i] - uBurn[i]) / (205.0 - 10.0),
);
const omegaWindow = Array.from(
  { length: n },
  (_, i) => (uTrough2[i] - uTrough1[i]) / (56.0 - 40.0),
);
const omegaPost = Array.from(
  { length: n },
  (_, i) => (uPost2[i] - uPost1[i]) / (260.0 - 235.0),
);

// Also compute a canonical nonlocal ring frequency profile (N=64, r=0.15, beta=0.12)
// over t in [100, 250] to show the spatial bell-shaped frequency profile alongside two-pop
const ringN = 64,
  ringP = Math.round(0.15 * ringN),
  ringBeta = 0.12,
  ringAlpha = Math.PI / 2 - ringBeta;
const ringRng = mulberry32(20260609);
const ringPhases = new Float64Array(ringN);
const ringW = Math.round(0.5 * ringN);
const ringStart = Math.floor((ringN - ringW) / 2);
for (let k = 0; k < ringN; k++) {
  // Box-Muller for small coherent noise
  const u1 = Math.max(1e-12, ringRng());
  const u2 = ringRng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(TAU * u2);
  ringPhases[k] = 0.05 * z;
}
for (let k = ringStart; k < ringStart + ringW; k++) {
  ringPhases[k % ringN] = (ringRng() - 0.5) * TAU;
}
function ringDeriv(th, out) {
  const W = 2 * ringP + 1;
  for (let k = 0; k < ringN; k++) {
    let sr = 0,
      si = 0;
    for (let d = -ringP; d <= ringP; d++) {
      const idx = ((k + d) % ringN + ringN) % ringN;
      sr += Math.cos(th[idx]);
      si += Math.sin(th[idx]);
    }
    sr /= W;
    si /= W;
    out[k] = -(
      Math.sin(th[k] + ringAlpha) * sr -
      Math.cos(th[k] + ringAlpha) * si
    );
  }
}
const rK1 = new Float64Array(ringN),
  rK2 = new Float64Array(ringN),
  rK3 = new Float64Array(ringN),
  rK4 = new Float64Array(ringN),
  rTmp = new Float64Array(ringN);
const ringUnwrapped = Float64Array.from(ringPhases);
const ringPrev = Float64Array.from(ringPhases);
let rU1 = null,
  rU2 = null;
const ringSteps = Math.round(220.0 / dt);
for (let step = 1; step <= ringSteps; step++) {
  ringDeriv(ringPhases, rK1);
  for (let k = 0; k < ringN; k++) rTmp[k] = ringPhases[k] + 0.5 * dt * rK1[k];
  ringDeriv(rTmp, rK2);
  for (let k = 0; k < ringN; k++) rTmp[k] = ringPhases[k] + 0.5 * dt * rK2[k];
  ringDeriv(rTmp, rK3);
  for (let k = 0; k < ringN; k++) rTmp[k] = ringPhases[k] + dt * rK3[k];
  ringDeriv(rTmp, rK4);
  for (let k = 0; k < ringN; k++) {
    ringPhases[k] += (dt / 6) * (rK1[k] + 2 * rK2[k] + 2 * rK3[k] + rK4[k]);
    const diff = ringPhases[k] - ringPrev[k];
    ringUnwrapped[k] += diff;
    ringPrev[k] = ringPhases[k];
  }
  const tNow = step * dt;
  if (Math.abs(tNow - 60.0) < 0.5 * dt) rU1 = Float64Array.from(ringUnwrapped);
  if (Math.abs(tNow - 200.0) < 0.5 * dt) rU2 = Float64Array.from(ringUnwrapped);
}
const ringOmega = Array.from(
  { length: ringN },
  (_, k) => (rU2[k] - rU1[k]) / (200.0 - 60.0),
);

const out = {
  meta: {
    N: Np,
    A,
    beta,
    dt,
    seed,
    sampleDt,
    tMax,
    theta: label.theta,
    recThresh: label.recThresh,
    W: label.W,
    T_v: label.T_v,
    recWin: label.recWin,
    SYNC_HI,
    INCOH_LO,
    COLLAPSE_HOLD_S,
    t_burn: 10.0,
    delta_coh: deltaCoh,
  },
  labels: {
    t_graze: lab.t_graze,
    graze_censored: lab.graze_censored,
    t_abs: lab.t_abs,
    abs_censored: lab.abs_censored,
    n_grazes_before_abs: lab.n_grazes_before_abs,
    grazeIndex: lab.graze_censored ? -1 : Math.round(lab.t_graze / sampleDt),
    absIndex: lab.abs_censored ? -1 : Math.round(lab.t_abs / sampleDt),
  },
  breath: {
    T_b: bp.Tb,
    n_peaks: bp.nPeaks,
    cycles: bp.cyclesCompleted,
    pAuto: bp.pAuto,
    peaks: breathPeaks,
  },
  supervisor_firings: firings,
  n: Rincoh.length,
  R1,
  R2,
  R_incoh: Rincoh,
  R_sync: Rsync,
  Delta_R: DeltaR,
  kemeth_g0: kemethG0,
  raster: {
    t: rasterT,
    phases_rel: rasterPhasesRel,
  },
  snapshots,
  frequency_profile: {
    omega_plateau_pop1: omegaPlateau.slice(0, Np),
    omega_plateau_pop2: omegaPlateau.slice(Np, 2 * Np),
    omega_window_pop1: omegaWindow.slice(0, Np),
    omega_window_pop2: omegaWindow.slice(Np, 2 * Np),
    omega_post_pop1: omegaPost.slice(0, Np),
    omega_post_pop2: omegaPost.slice(Np, 2 * Np),
    ring_N: ringN,
    ring_omega: ringOmega,
    vel_samples_pop1: velSamplesPop1,
    vel_samples_pop2: velSamplesPop2,
  },
};

process.stdout.write(JSON.stringify(out));
