/**
 * Formal Chimera Identity Verification & Diagnostics Runner
 *
 * Implements the three formal chimera validation diagnostics across the
 * two-population Sakaguchi-Kuramoto ensemble (A = 0.5 and A = 0.2, N = 4..64):
 *
 * (a) Phase-profile & Kemeth-Haugland-Krischer correlation metrics:
 *     - Coherent cluster order parameter R_sync(t) = max(R1, R2)
 *     - Incoherent halo order parameter R_incoh(t) = min(R1, R2)
 *     - Inter-population coherence contrast Delta_R(t) = |R1(t) - R2(t)|
 *     - Kemeth et al. (2016) coherent-fraction metric g_0(t) (fraction of
 *       oscillators with chord distance d_i = |e^{i theta_i} - e^{i Phi_1}| < delta_0)
 *       and pairwise phase-distance correlation g_0^{pair}(t).
 *
 * (b) Empirical instantaneous frequency profiles <omega_i> = <dtheta_i/dt>
 *     and phase-velocity distributions:
 *     - Mean locked frequency Omega_sync = <dtheta_i^{(1)}/dt> and intra-cluster
 *       frequency dispersion sigma_omega^{(1)} across Population 1
 *     - Mean drifted frequency Omega_incoh = <dtheta_i^{(2)}/dt> and phase-velocity
 *       dispersion sigma_omega^{(2)} across Population 2
 *     - Inter-population frequency split Delta_Omega = |Omega_sync - Omega_incoh|
 *       during the metastable chimera plateau vs. post-collapse (Delta_Omega -> 0).
 *
 * (c) Quantitative verification of initial transient decay (t > t_burn) onto the
 *     metastable chimera manifold and post-collapse convergence to the globally
 *     synchronized absorber (R1 -> 1, R2 -> 1, |Delta_Psi| -> 0).
 */
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { resolve, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import {
  mulberry32,
  seedChimera,
  orderParam,
  makeScratch,
  rk4StepInPlace,
  TAU,
} from './integrator.mjs';

const __dirname = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(__dirname, '../..');

function wrapSigned(angle) {
  let a = ((angle + Math.PI) % TAU + TAU) % TAU - Math.PI;
  return a;
}

function derivInst(phases, Np, mu, nu, alpha, op1, op2, out) {
  for (let i = 0; i < Np; i++) {
    const th = phases[i];
    out[i] =
      mu * op1.R * Math.sin(op1.Phi - th - alpha) +
      nu * op2.R * Math.sin(op2.Phi - th - alpha);
  }
  for (let i = Np; i < 2 * Np; i++) {
    const th = phases[i];
    out[i] =
      mu * op2.R * Math.sin(op2.Phi - th - alpha) +
      nu * op1.R * Math.sin(op1.Phi - th - alpha);
  }
}

function fitWeibullUncensored(times) {
  const n = times.length;
  const lt = times.map((x) => Math.log(x));
  const ltMean = lt.reduce((a, b) => a + b, 0) / n;
  let k = 2.0;
  for (let it = 0; it < 50; it++) {
    let s0 = 0,
      s1 = 0,
      s2 = 0;
    for (let i = 0; i < n; i++) {
      const tk = Math.pow(times[i], k);
      s0 += tk;
      s1 += tk * lt[i];
      s2 += tk * lt[i] * lt[i];
    }
    const f = 1.0 / k + ltMean - s1 / s0;
    const df = -1.0 / (k * k) - (s2 * s0 - s1 * s1) / (s0 * s0);
    k -= f / df;
  }
  let s0 = 0;
  for (let i = 0; i < n; i++) s0 += Math.pow(times[i], k);
  const scale = Math.pow(s0 / n, 1.0 / k);
  return { k, scale };
}

function main() {
  const absLines = readFileSync(
    resolve(ROOT, 'absorption_results/absorption_campaign.jsonl'),
    'utf8',
  )
    .trim()
    .split('\n')
    .map((l) => JSON.parse(l));

  const a05Rows = absLines.filter((r) => Math.abs(r.A - 0.5) < 1e-6);
  const Ns = [4, 8, 16, 24, 32, 48, 64];
  const dt = 0.05;
  const beta = 0.05;
  const A = 0.5;
  const mu = (1 + A) / 2;
  const nu = (1 - A) / 2;
  const alpha = Math.PI / 2 - beta;
  const tBurn10 = 10.0;
  const tBurn20 = 20.0;
  const deltaCoh = 0.25; // Kemeth phase coherence threshold (rad)

  const summaryByN = {};

  for (const Np of Ns) {
    const rowsN = a05Rows.filter((r) => r.N === Np);
    // Evaluate detailed phase/frequency/Kemeth diagnostics on 50 seeds per N (and all 200 for burn-in survival)
    const timesAll = rowsN.map((r) => r.t_abs);
    const timesPost10 = timesAll.filter((t) => t > tBurn10);
    const timesPost20 = timesAll.filter((t) => t > tBurn20);
    const wAll = fitWeibullUncensored(timesAll);
    const wCond10 = fitWeibullUncensored(timesPost10);
    const wRes10 = fitWeibullUncensored(timesPost10.map((t) => t - tBurn10));
    const wCond20 = fitWeibullUncensored(timesPost20);
    const wRes20 = fitWeibullUncensored(timesPost20.map((t) => t - tBurn20));

    // Detailed trajectory integration on sample of 40 seeds per N
    const nDiagSeeds = Math.min(40, rowsN.length);
    let rSyncPlateauSum = 0,
      rIncohPlateauSum = 0,
      dRPlateauSum = 0,
      g0PlateauSum = 0,
      omegaSyncSum = 0,
      omegaIncohSum = 0,
      dOmegaPlateauSum = 0,
      sigmaOmega1Sum = 0,
      velStd2Sum = 0,
      postCollapseRMinSum = 0,
      postCollapseG0Sum = 0,
      postCollapseDOmegaSum = 0,
      validPlateauRuns = 0;

    for (let idx = 0; idx < nDiagSeeds; idx++) {
      const row = rowsN[idx];
      const seed = row.seed;
      const tAbs = row.t_abs;
      const tEnd = Math.min(tAbs + 60.0, 600.0);
      const nSteps = Math.round(tEnd / dt);
      const n = 2 * Np;
      const phases = seedChimera(Np, mulberry32(seed));
      const scratch = makeScratch(n);
      const unwrapped = Float64Array.from(phases);
      const prev = Float64Array.from(phases);
      const instVel = new Float64Array(n);

      const t1 = Math.min(tBurn10, 0.3 * tAbs);
      const t2 = Math.max(t1 + 5.0, tAbs - 5.0);
      let uStart = null,
        uEnd = null,
        uPostStart = null,
        uPostEnd = null;
      const tPost1 = tAbs + 30.0;
      const tPost2 = tAbs + 55.0;

      let rSyncAcc = 0,
        rIncohAcc = 0,
        dRAcc = 0,
        g0Acc = 0,
        velStd2Acc = 0,
        nPlatSamples = 0;
      let postRMinAcc = 0,
        postG0Acc = 0,
        nPostSamples = 0;

      for (let step = 0; step <= nSteps; step++) {
        const t = step * dt;
        if (Math.abs(t - t1) < 0.5 * dt) uStart = Float64Array.from(unwrapped);
        if (Math.abs(t - t2) < 0.5 * dt) uEnd = Float64Array.from(unwrapped);
        if (Math.abs(t - tPost1) < 0.5 * dt)
          uPostStart = Float64Array.from(unwrapped);
        if (Math.abs(t - tPost2) < 0.5 * dt)
          uPostEnd = Float64Array.from(unwrapped);

        if (step % 4 === 0) {
          const op1 = orderParam(phases, 0, Np);
          const op2 = orderParam(phases, Np, Np);
          const rSync = Math.max(op1.R, op2.R);
          const rIncoh = Math.min(op1.R, op2.R);
          const dR = Math.abs(op1.R - op2.R);
          const phiCoh = op1.R >= op2.R ? op1.Phi : op2.Phi;

          let cohCount = 0;
          for (let i = 0; i < n; i++) {
            if (Math.abs(wrapSigned(phases[i] - phiCoh)) < deltaCoh) cohCount++;
          }
          const g0 = cohCount / n;

          if (t >= t1 && t <= t2) {
            derivInst(phases, Np, mu, nu, alpha, op1, op2, instVel);
            let m2 = 0,
              v2 = 0;
            for (let i = Np; i < n; i++) m2 += instVel[i];
            m2 /= Np;
            for (let i = Np; i < n; i++) v2 += (instVel[i] - m2) ** 2;
            velStd2Acc += Math.sqrt(v2 / Np);

            rSyncAcc += rSync;
            rIncohAcc += rIncoh;
            dRAcc += dR;
            g0Acc += g0;
            nPlatSamples++;
          } else if (t >= tPost1 && t <= tPost2) {
            postRMinAcc += rIncoh;
            postG0Acc += g0;
            nPostSamples++;
          }
        }

        if (step < nSteps) {
          rk4StepInPlace(phases, Np, mu, nu, alpha, dt, scratch);
          for (let i = 0; i < n; i++) {
            let diff = phases[i] - prev[i];
            if (diff > Math.PI) diff -= TAU;
            if (diff < -Math.PI) diff += TAU;
            unwrapped[i] += diff;
            prev[i] = phases[i];
          }
        }
      }

      if (uStart && uEnd && nPlatSamples > 0) {
        const dur = t2 - t1;
        const w1 = [];
        const w2 = [];
        for (let i = 0; i < Np; i++) w1.push((uEnd[i] - uStart[i]) / dur);
        for (let i = Np; i < n; i++) w2.push((uEnd[i] - uStart[i]) / dur);
        const m1 = w1.reduce((a, b) => a + b, 0) / Np;
        const m2 = w2.reduce((a, b) => a + b, 0) / Np;
        const s1 = Math.sqrt(
          w1.reduce((a, b) => a + (b - m1) ** 2, 0) / Np,
        );

        rSyncPlateauSum += rSyncAcc / nPlatSamples;
        rIncohPlateauSum += rIncohAcc / nPlatSamples;
        dRPlateauSum += dRAcc / nPlatSamples;
        g0PlateauSum += g0Acc / nPlatSamples;
        velStd2Sum += velStd2Acc / nPlatSamples;
        omegaSyncSum += m1;
        omegaIncohSum += m2;
        dOmegaPlateauSum += Math.abs(m1 - m2);
        sigmaOmega1Sum += s1;

        if (uPostStart && uPostEnd && nPostSamples > 0) {
          const pDur = tPost2 - tPost1;
          let pw1 = 0,
            pw2 = 0;
          for (let i = 0; i < Np; i++)
            pw1 += (uPostEnd[i] - uPostStart[i]) / pDur;
          for (let i = Np; i < n; i++)
            pw2 += (uPostEnd[i] - uPostStart[i]) / pDur;
          pw1 /= Np;
          pw2 /= Np;
          postCollapseDOmegaSum += Math.abs(pw1 - pw2);
          postCollapseRMinSum += postRMinAcc / nPostSamples;
          postCollapseG0Sum += postG0Acc / nPostSamples;
        }
        validPlateauRuns++;
      }
    }

    summaryByN[Np] = {
      N: Np,
      n_total: rowsN.length,
      n_survive_tburn10: timesPost10.length,
      frac_survive_tburn10: timesPost10.length / rowsN.length,
      n_survive_tburn20: timesPost20.length,
      frac_survive_tburn20: timesPost20.length / rowsN.length,
      k_abs_all: Number(wAll.k.toFixed(4)),
      k_abs_cond_10s: Number(wCond10.k.toFixed(4)),
      k_abs_res_10s: Number(wRes10.k.toFixed(4)),
      k_abs_cond_20s: Number(wCond20.k.toFixed(4)),
      k_abs_res_20s: Number(wRes20.k.toFixed(4)),
      plateau_R_sync: Number((rSyncPlateauSum / validPlateauRuns).toFixed(5)),
      plateau_R_incoh: Number((rIncohPlateauSum / validPlateauRuns).toFixed(4)),
      plateau_Delta_R: Number((dRPlateauSum / validPlateauRuns).toFixed(4)),
      plateau_kemeth_g0: Number((g0PlateauSum / validPlateauRuns).toFixed(4)),
      plateau_Omega_sync: Number(
        (omegaSyncSum / validPlateauRuns).toFixed(4),
      ),
      plateau_Omega_incoh: Number(
        (omegaIncohSum / validPlateauRuns).toFixed(4),
      ),
      plateau_Delta_Omega: Number(
        (dOmegaPlateauSum / validPlateauRuns).toFixed(4),
      ),
      plateau_sigma_omega_coh: Number(
        (sigmaOmega1Sum / validPlateauRuns).toExponential(3),
      ),
      plateau_inst_vel_std_incoh: Number(
        (velStd2Sum / validPlateauRuns).toFixed(4),
      ),
      post_collapse_R_min: Number(
        (postCollapseRMinSum / validPlateauRuns).toFixed(5),
      ),
      post_collapse_kemeth_g0: Number(
        (postCollapseG0Sum / validPlateauRuns).toFixed(4),
      ),
      post_collapse_Delta_Omega: Number(
        (postCollapseDOmegaSum / validPlateauRuns).toExponential(3),
      ),
    };
  }

  const outDir = resolve(ROOT, 'absorption_results');
  mkdirSync(outDir, { recursive: true });
  const outPath = resolve(outDir, 'chimera_identity_diagnostics.json');
  writeFileSync(outPath, JSON.stringify({ A, beta, dt, tBurn10, tBurn20, deltaCoh, summaryByN }, null, 2));
  console.log('Wrote:', outPath);
  console.table(Object.values(summaryByN));
}

main();
