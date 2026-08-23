import React, { useMemo } from "react";
import {
  Area,
  Bar,
  CartesianGrid,
  ComposedChart,
  Legend,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import defaultBundle from "../json/decomposition_export.json";

const RESERVED = new Set([
  "q", "trend", "fitted", "prediction", "actual", "residual", "estimate_type",
  "is_forecast", "information_date", "horizon_months", "coverage_ratio",
  "months_available_by_series", "vintage_quality", "target_vintage", "lower_80",
  "upper_80", "lower_95", "upper_95", "model_id", "growth_qoq", "growth_yoy",
]);

const COLORS = ["#176b87", "#cf6f32", "#2b8a66", "#a45773", "#7b6ca8", "#8b7b31"];
const ATTRIBUTION_LABELS = {
  ai: "semiconductor equity expectations",
  ip: "industrial production",
  pmi: "composite PMI",
  pmi_spliced_legacy: "legacy PMI/CLI splice",
  pmi_cli_proxy: "OECD CLI (separate proxy)",
  usd: "broad USD conditions",
  vix: "market volatility",
  em_spread: "EM sovereign spreads",
};
const pct = (value) => value == null ? "—" : `${value >= 0 ? "+" : ""}${Number(value).toFixed(1)}%`;
const label = (text = "") => text.replaceAll("_", " ");

export default function GlobalGDPNowcast({ bundle = defaultBundle }) {
  const rows = bundle?.records || [];
  const focus = rows.find((row) => row.actual == null) || rows.at(-1);
  const attributions = useMemo(() => {
    if (!focus) return [];
    return Object.entries(focus)
      .filter(([key, value]) => !RESERVED.has(key) && typeof value === "number")
      .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  }, [focus]);
  const chartRows = useMemo(() => rows.slice(-28).map((row) => ({
    ...row,
    intervalBase: row.lower_80,
    intervalBand: row.lower_80 == null ? null : row.upper_80 - row.lower_80,
  })), [rows]);

  if (!focus) return <div style={{ padding: 24 }}>No versioned nowcast records loaded.</div>;

  const cards = [
    ["Annualized q/q", pct(focus.fitted), focus.q],
    ["Ordinary q/q", pct(focus.growth_qoq), label(focus.estimate_type)],
    ["Year over year", pct(focus.growth_yoy), "implied displayed path"],
    ["95% interval", `${pct(focus.lower_95)} to ${pct(focus.upper_95)}`, label(bundle.vintage_quality)],
  ];

  return (
    <main style={{ background: "#f7f6f1", color: "#17202a", minHeight: "100vh", padding: 28, fontFamily: "system-ui" }}>
      <div style={{ maxWidth: 1240, margin: "auto" }}>
        <div style={{ color: "#65717c", fontSize: 11, textTransform: "uppercase", letterSpacing: ".12em" }}>
          {bundle.panel_label}
        </div>
        <h1 style={{ fontFamily: "Georgia, serif", marginBottom: 6 }}>World real GDP research nowcast</h1>
        <p style={{ color: "#65717c", maxWidth: 900 }}>
          Release-lag-reconstructed development evidence. This is not a validated real-time performance claim.
        </p>
        <span style={{ display: "inline-block", border: "1px solid #e5c78e", background: "#fff2d9", color: "#8b5100", borderRadius: 20, padding: "4px 10px", fontWeight: 700 }}>
          {label(bundle.publication_status)} · {bundle.model_id}
        </span>

        <section style={{ display: "grid", gridTemplateColumns: "repeat(4, 1fr)", gap: 12, margin: "20px 0" }}>
          {cards.map(([title, value, note]) => <div key={title} style={cardStyle}>
            <div style={eyebrowStyle}>{title}</div><div style={{ fontSize: 24, fontWeight: 750 }}>{value}</div>
            <div style={{ color: "#65717c", fontSize: 12 }}>{note}</div>
          </div>)}
        </section>

        <section style={{ display: "grid", gridTemplateColumns: "2fr 1fr", gap: 16 }}>
          <div style={cardStyle}>
            <h2>Growth estimate and uncertainty</h2>
            <p style={mutedStyle}>Annualized q/q; shaded region is the research candidate’s empirical 80% interval.</p>
            <ResponsiveContainer width="100%" height={340}>
              <ComposedChart data={chartRows}>
                <CartesianGrid stroke="#e6e9ea" vertical={false} />
                <XAxis dataKey="q" tick={{ fontSize: 10 }} />
                <YAxis tick={{ fontSize: 10 }} unit="%" />
                <Tooltip formatter={(value) => pct(value)} />
                <Legend />
                <Area dataKey="intervalBase" stackId="interval" stroke="none" fill="transparent" legendType="none" />
                <Area dataKey="intervalBand" stackId="interval" stroke="none" fill="#8ab5c5" fillOpacity={0.22} name="80% interval" />
                <Line dataKey="actual" stroke="#17202a" dot={false} strokeWidth={2} name="Available GDP target" />
                <Line dataKey="fitted" stroke="#176b87" dot={false} strokeWidth={2} name="Research estimate" />
              </ComposedChart>
            </ResponsiveContainer>
          </div>
          <div style={cardStyle}>
            <h2>Model-implied predictive attribution</h2>
            <p style={mutedStyle}>{focus.q}; percentage-point effects, not causal contributions.</p>
            {attributions.map(([key, value], index) => <div key={key} style={{ display: "grid", gridTemplateColumns: "1fr auto", gap: 8, padding: "6px 0", borderBottom: "1px solid #edf0f1" }}>
              <span><i style={{ display: "inline-block", width: 8, height: 8, borderRadius: 8, marginRight: 7, background: COLORS[index % COLORS.length] }} />{ATTRIBUTION_LABELS[key] || label(key)}</span>
              <strong style={{ color: value >= 0 ? "#24724d" : "#a13d34" }}>{value >= 0 ? "+" : ""}{value.toFixed(2)}</strong>
            </div>)}
          </div>
        </section>

        <section style={{ ...cardStyle, marginTop: 16 }}>
          <h2>Governance</h2>
          <p>
            No qualifying champion is declared. The primary first-release GDP target history is unavailable,
            and the frozen prospective shadow test is {bundle.prospective_test.completed_first_release_quarters}/
            {bundle.prospective_test.required_first_release_quarters} quarters complete. The best naive benchmark
            in the current sensitivity evaluation is {bundle.benchmark_comparison.best_naive_benchmark}.
          </p>
          <p style={mutedStyle}>
            Information date {bundle.information_date}; target {label(bundle.target_vintage)}; vintage quality {label(bundle.vintage_quality)}.
            Predictive attributions are algebraic model effects, not national-accounts or causal contributions.
          </p>
        </section>
      </div>
    </main>
  );
}

const cardStyle = { background: "#fff", border: "1px solid #dfe5e8", borderRadius: 9, padding: 16 };
const eyebrowStyle = { color: "#65717c", fontSize: 10, textTransform: "uppercase", letterSpacing: ".08em" };
const mutedStyle = { color: "#65717c", fontSize: 12 };
