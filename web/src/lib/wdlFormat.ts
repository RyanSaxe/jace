/** Formatting and summary helpers for nullable neural critic WDL and win-rate estimates. */

import type { WdlEstimate } from "@/lib/types";

export function formatWinPct(val: number | null): string {
  return val === null ? "—" : `${(val * 100).toFixed(1)}%`;
}

export function formatSignedDelta(delta: number | null): string {
  if (delta === null) return "—";
  const pts = delta * 100;
  return `${pts > 0.05 ? "+" : ""}${pts.toFixed(1)}%`;
}

export function formatMeanShift(delta: number | null): string {
  return delta === null ? "—" : `${(delta * 100).toFixed(1)} pp`;
}

export function formatWdlCell(wdl: WdlEstimate | null): { text: string; title: string } {
  if (!wdl) return { text: "—", title: "No critic value estimate" };
  const winPct = Math.round(wdl.win * 100);
  const drawPct = Math.round(wdl.draw * 100);
  const lossPct = Math.max(0, 100 - winPct - drawPct);
  return {
    text: `${winPct}%`,
    title: `Win ${winPct}% · Draw ${drawPct}% · Loss ${lossPct}%`,
  };
}

function wdlPct(wdl: WdlEstimate | null): number | null {
  return wdl ? Math.round(wdl.win * 100) : null;
}

function wdlSubLabel(wdl: WdlEstimate | null): string | null {
  if (!wdl) return null;
  const winPct = Math.round(wdl.win * 100);
  const drawPct = Math.round(wdl.draw * 100);
  return drawPct > 0 ? `${drawPct}% Draw` : `${Math.max(0, 100 - winPct)}% Loss`;
}

export interface WinEstimateSummary {
  mode: "none" | "edit" | "bars";
  curA: number | null;
  curB: number | null;
  baseA: number;
  subLabel: string | null;
  deltaA: number | undefined;
}

export function summarizeWinEstimate(args: {
  primary: WdlEstimate | null;
  compare: WdlEstimate | null;
  basePrimary: WdlEstimate | null;
  showCompare: boolean;
  showEditShift: boolean;
}): WinEstimateSummary {
  const curA = wdlPct(args.primary);
  const curB = args.showCompare ? wdlPct(args.compare) : null;
  const baseA = wdlPct(args.basePrimary);
  if (curA === null && curB === null) {
    return { mode: "none", curA: null, curB: null, baseA: 0, subLabel: null, deltaA: undefined };
  }
  if (args.showEditShift && curA !== null && baseA !== null) {
    return { mode: "edit", curA, curB, baseA, subLabel: null, deltaA: curA - baseA };
  }
  const deltaA = curA === null || curB === null ? undefined : curA - curB;
  return {
    mode: "bars",
    curA,
    curB,
    baseA: baseA ?? 0,
    subLabel: wdlSubLabel(args.primary),
    deltaA,
  };
}
