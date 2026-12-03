/** Unit tests for cross-set eval metric discovery, labels, default selection, and CI bands. */

import { describe, expect, it } from "vitest";
import { prepareAllSeries } from "@/components/runs/chartMath";
import {
  discoverCatalogMetrics,
  humanizeMetricKey,
  selectDefaultMetricIds,
} from "@/components/runs/metrics";

describe("cross-set eval metrics", () => {
  it("humanizes FDN and LOS acronyms cleanly", () => {
    expect(humanizeMetricKey("cross_set_fdn_win_rate")).toBe("Cross Set FDN Win%");
    expect(humanizeMetricKey("cross_set_fdn_los")).toBe("Cross Set FDN LOS");
  });

  it("includes cross-set win rate alongside held-out win rate in default plots", () => {
    const metrics = discoverCatalogMetrics({
      evalMetricKeys: ["cross_set_fdn_win_rate", "held_out_det_win_rate", "missed_land_drop_rate"],
      trainMetricKeys: ["entropy", "clip_fraction", "collection_kl", "value_loss"],
      details: {},
      runs: [],
    });
    const selected = selectDefaultMetricIds(metrics, 6);
    expect(selected).toContain("eval:held_out_det_win_rate");
    expect(selected).toContain("eval:cross_set_fdn_win_rate");
    expect(selected.indexOf("eval:held_out_det_win_rate")).toBeLessThan(
      selected.indexOf("eval:cross_set_fdn_win_rate"),
    );
  });

  it("computes 95% CI half-width from cross_set_fdn_ci_low and cross_set_fdn_ci_high", () => {
    const prepared = prepareAllSeries({
      series: [
        {
          id: "run-1",
          label: "run-1",
          color: "#4f46e5",
          totalUpdates: 400,
          points: [
            {
              update: 200,
              cross_set_fdn_win_rate: 0.56,
              cross_set_fdn_ci_low: 0.49,
              cross_set_fdn_ci_high: 0.63,
            },
          ],
        },
      ],
      metricKey: "cross_set_fdn_win_rate",
      xMode: "updates",
      smoothing: 0,
    });
    expect(prepared).toHaveLength(1);
    expect(prepared[0]?.points[0]?.ciHalf).toBeCloseTo(0.07, 4);
  });
});
