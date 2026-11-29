/** Hero Win% estimate bars and fork edit-shift section for the Tabletop decision dock. */

import type { ReactNode } from "react";
import type { EvaluationPair } from "@/lib/types";
import { summarizeWinEstimate } from "@/lib/wdlFormat";

export function deltaToneClass(delta: number): string {
  if (delta > 0) return "text-[var(--win)] font-semibold";
  if (delta < 0) return "text-[var(--loss)] font-semibold";
  return "text-[var(--text-3)]";
}

function signedPoints(delta: number): string {
  return delta > 0 ? `+${delta}pp` : `${delta}pp`;
}

function WinEstimateBar(props: {
  label: string;
  winPct: number;
  barColor: string;
  delta?: number;
}): ReactNode {
  const showDelta = props.delta !== undefined && props.delta !== 0;
  const barWidth = `${Math.max(2, props.winPct)}%`;
  return (
    <div className="flex flex-col gap-0.5">
      <div className="flex items-center justify-between gap-2 text-[10.5px]">
        <span className="font-semibold text-[var(--text-2)] truncate">{props.label}</span>
        <span className="tabular flex items-center gap-1.5 shrink-0">
          <strong className="text-[var(--text)]">{props.winPct}%</strong>
          {showDelta ? (
            <span className={deltaToneClass(props.delta ?? 0)}>
              {signedPoints(props.delta ?? 0)}
            </span>
          ) : null}
        </span>
      </div>
      <div className="h-[7px] rounded-full bg-[var(--surface-2)] overflow-hidden">
        <div
          className="h-full rounded-full transition-all duration-200"
          style={{ width: barWidth, background: props.barColor }}
        />
      </div>
    </div>
  );
}

export function WinEstimateSection(props: {
  labelA: string;
  labelB: string;
  showCompare: boolean;
  showEditShift: boolean;
  evaluation: EvaluationPair;
  baseEvaluation: EvaluationPair;
  forkBusy: boolean;
}): ReactNode {
  const est = summarizeWinEstimate({
    primary: props.evaluation.primary.wdl,
    compare: props.evaluation.compare.wdl,
    basePrimary: props.baseEvaluation.primary.wdl,
    showCompare: props.showCompare,
    showEditShift: props.showEditShift,
  });
  if (est.mode === "none") return null;
  if (est.mode === "edit" && est.curA !== null) {
    return (
      <div className="px-3 py-2.5 border-b border-[var(--border)] bg-[var(--fork-soft)]/30 flex flex-col gap-1.5">
        <div className="flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-[var(--fork)]">
          <span>Hero Win Estimate · Edit Shift</span>
          {props.forkBusy ? <span className="tabular">Re-scoring…</span> : null}
        </div>
        <WinEstimateBar
          label={`Before edit (${props.labelA})`}
          winPct={est.baseA}
          barColor="#d97706"
        />
        <WinEstimateBar
          label={`After edit (${props.labelA})`}
          winPct={est.curA}
          barColor="var(--fork-fill)"
          delta={est.deltaA}
        />
      </div>
    );
  }
  return (
    <div className="px-3 py-2.5 border-b border-[var(--border)] flex flex-col gap-1.5">
      <div className="flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-[var(--text-3)]">
        <span>Hero Win Estimate</span>
        {est.subLabel ? <span className="tabular text-[var(--text-2)]">{est.subLabel}</span> : null}
      </div>
      {est.curA === null ? null : (
        <WinEstimateBar
          label={props.labelA}
          winPct={est.curA}
          barColor="var(--accent)"
          delta={est.deltaA}
        />
      )}
      {est.curB === null ? null : (
        <WinEstimateBar label={props.labelB} winPct={est.curB} barColor="#d97706" />
      )}
    </div>
  );
}
