/** Opening Hand vs Deck Scorer baseline comparison and pre-game Deck Scorer summary strip. */

import type { ReactNode } from "react";
import type {
  BeliefInferResponse,
  BoardState,
  DeckScorerInfo,
  EvaluationPair,
  SearchEvaluateResponse,
} from "@/lib/types";
import {
  type TabletopBeliefDockProps,
  formatSignedDeltaPct,
  signedToneClass,
} from "./useBeliefSearch";

function resolveDeckScoreEquity(
  deckScorer: DeckScorerInfo | null,
  belief: BeliefInferResponse | null,
  searchResult: SearchEvaluateResponse | null,
): number | null {
  if (deckScorer) return deckScorer.deck_score_equity;
  if (belief) return belief.deck_score_equity;
  return searchResult?.deck_score_equity ?? null;
}

function resolveDeckScorerContext(
  board: BoardState,
  ctrl: TabletopBeliefDockProps,
): { deckScorer: DeckScorerInfo | null; isTurnZero: boolean; deckScoreEquity: number | null } {
  const deckScorer = ctrl.belief?.deck_scorer ?? ctrl.searchResult?.deck_scorer ?? null;
  const isTurnZero =
    board.turn === 0 || board.action_space_kind === "MULLIGAN" || Boolean(deckScorer?.is_turn0);
  const deckScoreEquity = resolveDeckScoreEquity(deckScorer, ctrl.belief, ctrl.searchResult);
  return { deckScorer, isTurnZero, deckScoreEquity };
}

function resolveOpeningHandNumbers(
  deckScorer: DeckScorerInfo | null,
  deckScoreEquity: number | null,
  primaryWin: number,
): { keepV: number; delta: number | null; rec: "Keep" | "Mulligan" } {
  const keepV = deckScorer ? deckScorer.keep_v : primaryWin;
  let delta: number | null = null;
  if (deckScorer) delta = deckScorer.delta;
  else if (deckScoreEquity !== null) delta = keepV - deckScoreEquity;
  let rec: "Keep" | "Mulligan" = "Keep";
  if (deckScorer) rec = deckScorer.recommendation;
  else if (delta !== null && delta < 0) rec = "Mulligan";
  return { keepV, delta, rec };
}

function OpeningHandDeckScorerStrip(props: {
  keepV: number;
  deckScoreEquity: number | null;
  delta: number | null;
  rec: "Keep" | "Mulligan";
  onInferBelief: () => void;
}): ReactNode {
  const recCls =
    props.rec === "Keep" ? "text-[var(--win)] font-semibold" : "text-[var(--loss)] font-semibold";
  const deckScoreText =
    props.deckScoreEquity === null ? "—" : `${(props.deckScoreEquity * 100).toFixed(1)}%`;
  const deltaText = props.delta === null ? "—" : formatSignedDeltaPct(props.delta);
  const deltaCls = props.delta === null ? "text-[var(--text-3)]" : signedToneClass(props.delta);

  return (
    <div className="px-3 py-2 border-b border-[var(--border)] flex flex-col gap-1 shrink-0">
      <div className="flex items-center justify-between text-[10px] font-bold uppercase tracking-wider text-[var(--text-3)]">
        <span>Turn 0 · Opening Hand vs Deck Scorer</span>
        {props.deckScoreEquity === null ? (
          <button
            type="button"
            onClick={props.onInferBelief}
            className="normal-case font-medium text-[var(--accent)] hover:underline cursor-pointer"
          >
            Compute Deck Score
          </button>
        ) : (
          <span className={`normal-case tabular ${recCls}`}>{props.rec}</span>
        )}
      </div>
      <div className="grid grid-cols-3 gap-2 text-[10.5px] tabular">
        <div className="flex flex-col">
          <span className="text-[9.5px] text-[var(--text-3)]">Hand V(H)</span>
          <strong className="text-[var(--text)]">{(props.keepV * 100).toFixed(1)}%</strong>
        </div>
        <div className="flex flex-col">
          <span className="text-[9.5px] text-[var(--text-3)]">Deck Scorer</span>
          <strong className="text-[var(--text)]">{deckScoreText}</strong>
        </div>
        <div className="flex flex-col text-right">
          <span className="text-[9.5px] text-[var(--text-3)]">Delta</span>
          <span className={deltaCls}>{deltaText}</span>
        </div>
      </div>
    </div>
  );
}

export function DeckScorerStrip(props: {
  board: BoardState;
  evaluation: EvaluationPair;
  ctrl: TabletopBeliefDockProps;
}): ReactNode {
  const { deckScorer, isTurnZero, deckScoreEquity } = resolveDeckScorerContext(
    props.board,
    props.ctrl,
  );
  if (!isTurnZero && deckScoreEquity === null) return null;
  if (!isTurnZero && deckScoreEquity !== null) {
    return (
      <div className="px-3 py-1.5 border-b border-[var(--border)] flex items-center justify-between text-[10.5px] shrink-0">
        <span className="text-[10px] font-bold uppercase tracking-wider text-[var(--text-3)]">
          Pre-game Deck Scorer
        </span>
        <span className="tabular font-semibold text-[var(--text-2)]">
          {(deckScoreEquity * 100).toFixed(1)}%
        </span>
      </div>
    );
  }
  const primaryWin = props.evaluation.primary.wdl?.win ?? null;
  if (deckScorer === null && primaryWin === null) return null;
  const { keepV, delta, rec } = resolveOpeningHandNumbers(
    deckScorer,
    deckScoreEquity,
    primaryWin ?? 0.5,
  );
  return (
    <OpeningHandDeckScorerStrip
      keepV={keepV}
      deckScoreEquity={deckScoreEquity}
      delta={delta}
      rec={rec}
      onInferBelief={props.ctrl.onInferBelief}
    />
  );
}
