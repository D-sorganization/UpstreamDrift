/**
 * BallSpinImpactPanel — spinning ball on its spin axis and illustrative ball
 * compression for the ball-flight screen (issue #18320).
 *
 * The ball turns about the flight model's own spin axis (UD-07 frame:
 * x downrange, y left, z up) at a readable slowed rate with the factor stated
 * on screen. Ball compression is schematic: no validated contact model
 * supplies deformation or contact time here, so it is labelled "Illustrative".
 */
import { Fragment, useEffect, useMemo, useState, type ReactNode } from "react";
import {
  formatAxisTilt, formatSpinRate, impactFrameAt, projectBallPoints,
  DIMPLES, LOGO,
  type CurveDirection, type ImpactContract, type SpinReadout,
} from "@/pages/ballFlightModel";

const SPIN_R = 64;
const AXIS_LEN = SPIN_R + 26;

function useElapsedSeconds(active: boolean): number {
  const [timeS, setTimeS] = useState(0);
  useEffect(() => {
    if (!active || typeof requestAnimationFrame !== "function") return;
    const start = performance.now();
    let frame = 0;
    const tick = (now: number) => {
      setTimeS((now - start) / 1000);
      frame = requestAnimationFrame(tick);
    };
    frame = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(frame);
  }, [active]);
  return timeS;
}

const prefersReducedMotion = () =>
  typeof window !== "undefined" && typeof window.matchMedia === "function" &&
  window.matchMedia("(prefers-reduced-motion: reduce)").matches;

function CurveArrowIcon({ direction }: { direction: CurveDirection }) {
  const paths: Record<CurveDirection, [string, string]> = {
    left: ["M38 32 C38 16 28 9 12 9", "2,9 12,4 12,14"],
    right: ["M10 32 C10 16 20 9 36 9", "46,9 36,4 36,14"],
    straight: ["M24 32 L24 8", "24,2 19,10 29,10"],
  };
  const [path, head] = paths[direction];
  return (
    <svg viewBox="0 0 48 36" className="w-10 h-7 shrink-0" aria-hidden="true" data-testid={`curve-arrow-${direction}`}>
      <path d={path} fill="none" stroke="#fbbf24" strokeWidth={2.5} strokeLinecap="round" />
      <polygon points={head} fill="#fbbf24" />
    </svg>
  );
}

export function BallSpinImpactPanel({
  readout,
  impactContract,
}: {
  readout: SpinReadout;
  impactContract: ImpactContract;
}) {
  const animate = useMemo(() => !prefersReducedMotion(), []);
  const timeS = useElapsedSeconds(animate);
  // Spin axis unit vector comes from the headless core via the API (#18328).
  const axis = readout.spin_axis_unit;
  const spinAngle = animate ? timeS * readout.display_rev_per_sec * 2 * Math.PI : 0.9;
  const dimples = projectBallPoints(DIMPLES, axis, spinAngle);
  const logo = projectBallPoints([LOGO], axis, spinAngle)[0];
  // SVG screen: right = -y, up = -z (y grows down). The JSX draws the plus
  // end at cy - uy * AXIS_LEN, so uy = az aligns it with the projected pole.
  const [, ay, az] = axis;
  const ux = -ay, uy = az;
  const impact = impactFrameAt(
    animate ? timeS / impactContract.cycle_s : impactContract.static_pos,
    impactContract,
  );
  const cx = 120, cy = 104;
  const spinAria = `Golf ball spinning on its spin axis: ${formatSpinRate(readout.spin_rate_rpm)}, axis tilt ${formatAxisTilt(readout.axis_tilt_deg)}, ${readout.curve_label}. Spin shown at 1/${readout.slowdown_factor} real speed.`;
  const rows: Array<[string, string, ReactNode]> = [
    ["Spin rate", "spin-rate-readout", formatSpinRate(readout.spin_rate_rpm)],
    ["Axis tilt", "spin-axis-tilt-readout", `${formatAxisTilt(readout.axis_tilt_deg)} from 0° backspin`],
    ["Curve direction", "curve-direction-readout", <span className="flex items-center gap-1.5"><CurveArrowIcon direction={readout.curve_direction} />{readout.curve_label}</span>],
    ["Playback", "spin-slowdown-readout", `Shown at 1/${readout.slowdown_factor} real speed${readout.display_period_s !== null ? ` (${readout.display_rev_per_sec.toFixed(2)} rev/s on screen)` : ""}`],
  ];

  return (
    <section data-testid="ball-spin-impact-panel" aria-label="Ball spin and impact" className="grid grid-cols-1 xl:grid-cols-2 gap-4 px-4 pt-4">
      <div className="rounded-lg border border-gray-800 bg-gray-900 p-4">
        <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider mb-3">Ball Spin on Its Axis</h3>
        <div className="flex flex-col items-center gap-3">
          <svg viewBox="0 0 240 208" className="w-44 h-auto shrink-0" role="img" aria-label={spinAria} data-testid="spin-axis-ball">
            <line x1={cx - SPIN_R - 20} y1={cy} x2={cx + SPIN_R + 20} y2={cy} stroke="#4b5563" strokeWidth={1} strokeDasharray="4 4" />
            <circle cx={cx} cy={cy} r={SPIN_R} fill="#f3f4f6" stroke="#9ca3af" strokeWidth={1.5} />
            {dimples.map((d, i) => <circle key={i} cx={cx + d.x * SPIN_R} cy={cy - d.y * SPIN_R} r={4.4 * d.scale} fill="#6b7280" opacity={d.opacity} />)}
            {logo && <circle cx={cx + logo.x * SPIN_R} cy={cy - logo.y * SPIN_R} r={6.5 * logo.scale} fill="#f59e0b" opacity={logo.opacity} />}
            <line x1={cx - ux * AXIS_LEN} y1={cy + uy * AXIS_LEN} x2={cx + ux * AXIS_LEN} y2={cy - uy * AXIS_LEN} stroke="#fbbf24" strokeWidth={2.5} strokeLinecap="round" />
            <circle cx={cx + ux * AXIS_LEN} cy={cy - uy * AXIS_LEN} r={4} fill="#fbbf24" />
          </svg>
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1.5 text-xs w-full">
            {rows.map(([label, id, value]) => (
              <Fragment key={id}>
                <dt className="text-gray-400">{label}</dt>
                <dd className="text-gray-100" data-testid={id}>{value}</dd>
              </Fragment>
            ))}
          </dl>
        </div>
        <p className="mt-3 text-xs text-gray-400">Axis tilt and spin rate are the committed launch conditions sent to the flight models that drew this trajectory.</p>
      </div>

      <div className="rounded-lg border border-gray-800 bg-gray-900 p-4">
        <div className="flex items-center justify-between mb-3">
          <h3 className="text-xs font-semibold text-gray-400 uppercase tracking-wider">Impact Compression</h3>
          <span data-testid="compression-illustrative-badge" className="px-2 py-0.5 rounded bg-amber-900/60 text-amber-300 text-xs font-semibold uppercase tracking-wide">{impactContract.illustrative ? "Illustrative" : "Modelled"}</span>
        </div>
        <svg
          viewBox="0 0 300 150"
          className="w-full max-w-md h-auto"
          role="img"
          aria-label={`Illustrative impact animation: ball compression at contact. ${impactContract.phase_labels[impact.phase]}.`}
          data-testid="impact-compression-view"
          data-phase={impact.phase}
          data-compression={impact.compression.toFixed(3)}
        >
          <line x1={20} y1={122} x2={280} y2={122} stroke="#4b5563" strokeWidth={2} />
          <rect x={impact.faceX} y={56} width={16} height={76} rx={3} fill="#9ca3af" opacity={impact.phase === "launch" ? 1 - impact.progress * 0.6 : 1} />
          {impact.ballOpacity > 0 && (
            <g opacity={impact.ballOpacity} data-testid="impact-ball">
              <ellipse cx={impact.ballCx} cy={impact.ballCy} rx={impact.ballRx} ry={impact.ballRy} fill="#f9fafb" stroke="#9ca3af" strokeWidth={1.2} />
              {[[-0.35, -0.3], [0.3, -0.1], [-0.05, 0.35]].map(([fx, fy], i) => (
                <circle key={i} cx={impact.ballCx + fx * impact.ballRx} cy={impact.ballCy + fy * impact.ballRy} r={2.3} fill="#9ca3af" />
              ))}
            </g>
          )}
          {impact.compression > 0.05 && (
            <path d="M135 92 l34 -20 M135 92 l42 4 M135 92 l32 26" stroke="#f59e0b" strokeWidth={2} strokeLinecap="round" opacity={impact.compression} />
          )}
        </svg>
        <p className="mt-2 text-xs text-gray-300" data-testid="impact-phase-label">Phase: {impactContract.phase_labels[impact.phase]}</p>
        <p className="mt-1 text-xs text-gray-400">Illustrative ball compression: schematic deformation and contact timing, not from a validated contact model.</p>
      </div>
    </section>
  );
}
