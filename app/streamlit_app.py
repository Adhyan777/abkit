"""abkit Streamlit app: analyse, plan and stress-test A/B experiments.

Run locally:  streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from abkit import (  # noqa: E402
    adjust_pvalues,
    beta_binomial_test,
    cuped_test,
    mde_mean,
    mde_proportion,
    mean_test,
    normal_mean_test,
    obf_boundaries,
    proportion_test,
    sample_size_mean,
    sample_size_proportion,
    simulate_peeking,
    srm_check,
)

CONTROL_COLOR = "#257de0"
TREAT_COLOR = "#f47230"
GRID = "rgba(128,128,128,0.18)"

st.set_page_config(page_title="abkit: A/B testing toolkit", page_icon="🧪", layout="wide")


def style(fig: go.Figure, height: int = 320) -> go.Figure:
    fig.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=40, b=10),
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", y=1.12, x=0),
        hoverlabel=dict(bgcolor="white", font_color="#191919"),
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def is_binary(s: pd.Series) -> bool:
    return set(pd.unique(s.dropna())) <= {0, 1}


def run_test(c: pd.Series, t: pd.Series):
    if is_binary(pd.concat([c, t])):
        return proportion_test(int(c.sum()), int(c.size), int(t.sum()), int(t.size))
    return mean_test(c.to_numpy(), t.to_numpy())


@st.cache_data
def load_sample() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data" / "sample_experiment.csv")


st.title("🧪 abkit: A/B testing toolkit")
st.caption(
    "Frequentist, sequential and Bayesian analysis of A/B tests, with SRM checks, CUPED "
    "and multiple-testing corrections. Every method is validated by Monte Carlo simulation."
)

tab_analyze, tab_plan, tab_peek = st.tabs(
    ["📊 Analyse an experiment", "📐 Plan an experiment", "👀 Peeking simulator"]
)

# =====================================================================
# Analyse
# =====================================================================
with tab_analyze:
    src = st.radio(
        "Data", ["Use sample data (simulated checkout redesign)", "Upload a CSV"], horizontal=True
    )
    if src.startswith("Upload"):
        up = st.file_uploader(
            "CSV with one row per user: a group column plus one or more metric columns",
            type="csv",
        )
        if up is None:
            st.info("Upload a CSV to begin, or switch to the sample data.")
            st.stop()
        df = pd.read_csv(up)
    else:
        df = load_sample()
        st.caption("⚠️ The sample data is simulated, with known true effects, for demonstration.")

    with st.expander("Preview data", expanded=False):
        st.dataframe(df.head(50), width="stretch")

    cols = list(df.columns)
    c1, c2, c3 = st.columns(3)
    group_col = c1.selectbox(
        "Group column", cols, index=cols.index("group") if "group" in cols else 0
    )
    groups = sorted(df[group_col].dropna().astype(str).unique())
    if len(groups) != 2:
        st.error(f"Group column must have exactly 2 values; found {len(groups)}: {groups[:10]}")
        st.stop()
    control = c2.selectbox(
        "Control group", groups, index=groups.index("control") if "control" in groups else 0
    )
    treatment = [g for g in groups if g != control][0]
    c3.text_input("Treatment group", treatment, disabled=True)

    numeric = [c for c in cols if c != group_col and pd.api.types.is_numeric_dtype(df[c])]
    numeric = [c for c in numeric if df[c].nunique() > 1 and c.lower() not in {"user_id", "id", "userid"}]
    if not numeric:
        st.error("No numeric metric columns found.")
        st.stop()

    m1, m2 = st.columns([3, 1])
    metrics = m1.multiselect(
        "Metrics to test", numeric, default=[c for c in numeric if c != "pre_revenue"][:4]
    )
    split = m2.number_input("Planned treatment share", 0.01, 0.99, 0.5, 0.05)
    if not metrics:
        st.stop()

    g = df[group_col].astype(str)
    dc, dt = df[g == control], df[g == treatment]

    # ---- 1. SRM ----
    st.subheader("1 · Is the experiment healthy?")
    srm = srm_check([len(dc), len(dt)], [1 - split, split])
    if srm.mismatch:
        st.error(
            f"**Sample Ratio Mismatch detected** (p = {srm.p_value:.2g}). Observed "
            f"{len(dc):,} vs {len(dt):,}, expected about {srm.expected[0]:,.0f} vs "
            f"{srm.expected[1]:,.0f}. Assignment or logging is likely broken; "
            "don't trust the results below until you find the cause."
        )
    else:
        st.success(
            f"Traffic split looks fine: {len(dc):,} control vs {len(dt):,} treatment "
            f"(SRM p = {srm.p_value:.3f})."
        )

    # ---- 2. All metrics with correction ----
    st.subheader("2 · Results across all metrics")
    method = st.radio(
        "Multiple-testing correction",
        ["holm", "bh", "bonferroni"],
        format_func={
            "holm": "Holm (controls any false positive)",
            "bh": "Benjamini-Hochberg (controls false discovery rate)",
            "bonferroni": "Bonferroni",
        }.get,
        horizontal=True,
    )
    results = {m: run_test(dc[m].dropna(), dt[m].dropna()) for m in metrics}
    adj = adjust_pvalues([r.p_value for r in results.values()], method)
    table = pd.DataFrame(
        {
            "Metric": metrics,
            "Test": [r.method for r in results.values()],
            "Control": [r.control_mean for r in results.values()],
            "Treatment": [r.treatment_mean for r in results.values()],
            "Lift": [r.rel_lift for r in results.values()],
            "Lift 95% CI": [f"{r.rel_ci[0]:+.2%} to {r.rel_ci[1]:+.2%}" for r in results.values()],
            "p-value": [r.p_value for r in results.values()],
            "Adjusted p": adj,
            "Significant": ["✅ yes" if a < 0.05 else "no" for a in adj],
        }
    )
    st.dataframe(
        table.style.format(
            {"Control": "{:.4f}", "Treatment": "{:.4f}", "Lift": "{:+.2%}", "p-value": "{:.4f}", "Adjusted p": "{:.4f}"}
        ),
        width="stretch",
        hide_index=True,
    )

    fig = go.Figure()
    for i, (m, r) in enumerate(results.items()):
        sig = adj[i] < 0.05
        fig.add_trace(
            go.Scatter(
                x=[r.rel_lift],
                y=[m],
                mode="markers",
                marker=dict(size=11, color=TREAT_COLOR if sig else "#9c9c9c"),
                error_x=dict(
                    type="data",
                    symmetric=False,
                    array=[r.rel_ci[1] - r.rel_lift],
                    arrayminus=[r.rel_lift - r.rel_ci[0]],
                    thickness=2,
                    width=6,
                ),
                name="significant" if sig else "not significant",
                showlegend=False,
                hovertemplate=f"<b>{m}</b><br>lift %{{x:+.2%}}<br>95% CI {r.rel_ci[0]:+.2%} to {r.rel_ci[1]:+.2%}<br>adj. p {adj[i]:.4f}<extra></extra>",
            )
        )
    fig.add_vline(x=0, line_width=1, line_color="#666666")
    fig.update_xaxes(tickformat="+.0%", title="Relative lift (treatment vs control), 95% CI")
    fig.update_layout(title="Lift by metric (orange = significant after correction)")
    st.plotly_chart(style(fig, 90 + 55 * len(metrics)), width="stretch")

    # ---- 3. Deep dive ----
    st.subheader("3 · Deep dive on the primary metric")
    d1, d2 = st.columns(2)
    primary = d1.selectbox(
        "Primary metric", metrics, index=metrics.index("revenue") if "revenue" in metrics else 0
    )
    covariate_opts = ["(none)"] + [c for c in numeric if c != primary]
    cov = d2.selectbox(
        "Pre-experiment covariate for CUPED",
        covariate_opts,
        index=covariate_opts.index("pre_revenue") if "pre_revenue" in covariate_opts else 0,
        help="A metric measured BEFORE the experiment started, e.g. the same user's spend last month.",
    )

    r = results[primary]
    binary = is_binary(df[primary])
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Control", f"{r.control_mean:.4f}")
    k2.metric("Treatment", f"{r.treatment_mean:.4f}", f"{r.rel_lift:+.2%}")
    k3.metric("p-value (uncorrected)", f"{r.p_value:.4f}")
    k4.metric("95% CI of lift", f"{r.rel_ci[0]:+.1%} … {r.rel_ci[1]:+.1%}")

    rc = None
    left, right = st.columns(2)
    with left:
        st.markdown("**CUPED variance reduction**")
        if cov == "(none)":
            st.caption("Choose a pre-experiment covariate to reduce noise.")
        else:
            sub_c = dc[[primary, cov]].dropna()
            sub_t = dt[[primary, cov]].dropna()
            rc, vr = cuped_test(sub_c[primary], sub_c[cov], sub_t[primary], sub_t[cov])
            width = lambda x: x.rel_ci[1] - x.rel_ci[0]
            st.write(
                f"Variance reduced by **{vr:.1%}**, so this experiment needed about "
                f"**{vr:.0%} fewer users** for the same power."
            )
            st.write(
                f"Lift {rc.rel_lift:+.2%} (95% CI {rc.rel_ci[0]:+.2%} to {rc.rel_ci[1]:+.2%}), "
                f"p = {rc.p_value:.4f}; the interval is {1 - width(rc) / width(r):.0%} narrower "
                "than without CUPED."
            )
            if binary:
                st.caption("Note: CUPED here uses a t-test on the adjusted 0/1 metric.")

    with right:
        st.markdown("**Bayesian view**")
        if binary:
            b = beta_binomial_test(int(dc[primary].sum()), len(dc[primary].dropna()), int(dt[primary].sum()), len(dt[primary].dropna()))
            unit = "conversion-rate points"
            loss_fmt = lambda v: f"{v * 100:.3f} pp"
        else:
            b = normal_mean_test(dc[primary].dropna(), dt[primary].dropna())
            unit = "metric units"
            loss_fmt = lambda v: f"{v:.3f}"
        st.write(f"Probability treatment is better: **{b.prob_b_better:.1%}**")
        st.write(f"95% credible interval for lift: {b.lift_ci[0]:+.2%} to {b.lift_ci[1]:+.2%}")
        st.write(
            f"Expected loss if we ship treatment: {loss_fmt(b.expected_loss_ship_b)} "
            f"vs keeping control: {loss_fmt(b.expected_loss_keep_a)} ({unit})"
        )

    # ---- 4. Verdict ----
    st.subheader("4 · Recommendation")
    # Use the CUPED result for the primary metric when a covariate was chosen,
    # still corrected together with the other metrics' p-values.
    final = rc if rc is not None else r
    pvals = [res.p_value for res in results.values()]
    pvals[metrics.index(primary)] = final.p_value
    primary_adj = adjust_pvalues(pvals, method)[metrics.index(primary)]
    basis = f"using CUPED on {cov}, " if rc is not None else ""
    if srm.mismatch:
        st.error("Don't decide yet: fix the sample ratio mismatch first.")
    elif primary_adj < 0.05 and final.rel_lift > 0:
        st.success(
            f"**Ship it.** {primary} improved by {final.rel_lift:+.2%} "
            f"(95% CI {final.rel_ci[0]:+.2%} to {final.rel_ci[1]:+.2%}), {basis}significant after "
            f"correction (adjusted p = {primary_adj:.4f}). Check the other metrics above for harm "
            "before rolling out."
        )
    elif primary_adj < 0.05:
        st.error(f"**Don't ship.** {primary} got significantly worse ({final.rel_lift:+.2%}).")
    else:
        st.warning(
            f"**No clear winner.** The {primary} change ({final.rel_lift:+.2%}) is not significant after "
            "correction. Either the effect is smaller than this test can detect, or there is none. "
            "Use the planning tab to see how many users you'd need."
        )

# =====================================================================
# Plan
# =====================================================================
with tab_plan:
    st.subheader("How many users do I need?")
    kind = st.radio("Metric type", ["Conversion rate", "Average value (e.g. revenue per user)"], horizontal=True)
    p1, p2, p3 = st.columns(3)
    alpha = p1.select_slider("Significance level α", [0.01, 0.05, 0.10], 0.05)
    power = p2.select_slider("Power", [0.7, 0.8, 0.9, 0.95], 0.8)
    daily = p3.number_input("Users per day entering the experiment (both groups)", 100, 10_000_000, 20_000, 1000)

    if kind == "Conversion rate":
        q1, q2 = st.columns(2)
        base = q1.number_input("Baseline conversion rate", 0.001, 0.99, 0.10, 0.01, format="%.3f")
        mde = q2.number_input("Minimum lift to detect (relative)", 0.005, 1.0, 0.05, 0.005, format="%.3f")
        n = sample_size_proportion(base, mde, alpha, power)
        st.metric("Users needed per group", f"{n:,}")
        st.write(
            f"Detects {base:.2%} → {base * (1 + mde):.2%}. At {daily:,} users/day this takes "
            f"**{2 * n / daily:.1f} days**. Run whole weeks to cover weekday/weekend behaviour."
        )
        lifts = np.linspace(max(mde / 4, 0.005), mde * 3, 40)
        ns = [sample_size_proportion(base, l, alpha, power) for l in lifts]
        xlab = "Minimum detectable lift (relative)"
        fig = go.Figure(go.Scatter(x=lifts, y=ns, mode="lines", line=dict(color=CONTROL_COLOR, width=2),
                                   hovertemplate="lift %{x:.1%}<br>%{y:,} users/group<extra></extra>"))
        fig.update_xaxes(tickformat=".0%", title=xlab)
    else:
        q1, q2, q3 = st.columns(3)
        sd = q1.number_input("Standard deviation of the metric", 0.01, 1e9, 400.0)
        delta = q2.number_input("Minimum change to detect (absolute)", 0.001, 1e9, 10.0)
        rho = q3.slider("Correlation with pre-experiment covariate (CUPED)", 0.0, 0.95, 0.0, 0.05)
        n_plain = sample_size_mean(sd, delta, alpha, power)
        n = sample_size_mean(sd, delta, alpha, power, cuped_rho=rho)
        a, b2 = st.columns(2)
        a.metric("Users per group (plain t-test)", f"{n_plain:,}")
        b2.metric("Users per group with CUPED", f"{n:,}", f"-{1 - n / n_plain:.0%}" if rho else None, delta_color="inverse")
        st.write(f"At {daily:,} users/day this takes **{2 * n / daily:.1f} days**.")
        ds = np.linspace(delta / 3, delta * 3, 40)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=ds, y=[sample_size_mean(sd, d, alpha, power) for d in ds], name="plain t-test",
                                 line=dict(color="#9c9c9c", width=2)))
        if rho:
            fig.add_trace(go.Scatter(x=ds, y=[sample_size_mean(sd, d, alpha, power, rho) for d in ds],
                                     name=f"CUPED (ρ = {rho})", line=dict(color=CONTROL_COLOR, width=2)))
        fig.update_xaxes(title="Minimum detectable change")
    fig.update_yaxes(title="Users per group", type="log")
    fig.update_layout(title="Smaller effects need far more users")
    st.plotly_chart(style(fig), width="stretch")

    with st.expander("Or: what can I detect with the users I have?"):
        n_have = st.number_input("Users per group available", 100, 100_000_000, 20_000, 1000)
        if kind == "Conversion rate":
            try:
                st.write(f"Smallest detectable lift: **{mde_proportion(base, n_have, alpha, power):.2%}** relative.")
            except ValueError as e:
                st.write(str(e))
        else:
            st.write(f"Smallest detectable change: **{mde_mean(sd, n_have, alpha, power, rho):.3f}**.")

# =====================================================================
# Peeking
# =====================================================================
with tab_peek:
    st.subheader("Why you shouldn't check results every day")
    st.write(
        "Each simulated experiment below has **no real effect**. Checking repeatedly and stopping "
        "at the first p < 0.05 makes false positives far more common than 5%. O'Brien-Fleming "
        "boundaries fix this by being strict at early looks."
    )
    s1, s2 = st.columns(2)
    looks = s1.slider("Number of looks", 1, 30, 10)
    sims = s2.select_slider("Simulated experiments", [500, 1000, 2000, 5000], 2000)
    if st.button("Run simulation", type="primary"):
        rows = []
        for k in sorted({1, 2, 3, 5, 10, 15, 20, 30, looks}):
            res = simulate_peeking(20_000, k, 0.10, 0.0, sims=sims, rng=np.random.default_rng(k))
            rows.append({"looks": k, "Naive peeking": res["naive_peeking"], "O'Brien-Fleming": res["obrien_fleming"]})
        sim = pd.DataFrame(rows)
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=sim["looks"], y=sim["Naive peeking"], name="Naive peeking", mode="lines+markers",
                                 line=dict(color=TREAT_COLOR, width=2), marker=dict(size=8)))
        fig.add_trace(go.Scatter(x=sim["looks"], y=sim["O'Brien-Fleming"], name="O'Brien-Fleming", mode="lines+markers",
                                 line=dict(color=CONTROL_COLOR, width=2), marker=dict(size=8)))
        fig.add_hline(y=0.05, line_dash="dot", line_color="#666666", annotation_text="promised 5%")
        fig.update_yaxes(tickformat=".0%", title="False positive rate", rangemode="tozero")
        fig.update_xaxes(title="Number of times results are checked")
        fig.update_traces(hovertemplate="%{x} looks: %{y:.1%}")
        st.plotly_chart(style(fig, 360), width="stretch")
        chosen = sim[sim["looks"] == looks].iloc[0]
        st.write(
            f"With {looks} looks: naive peeking gives **{chosen['Naive peeking']:.1%}** false positives; "
            f"O'Brien-Fleming gives **{chosen[chr(79) + chr(39) + 'Brien-Fleming']:.1%}**."
        )
    st.markdown("**O'Brien-Fleming z thresholds for your number of looks**")
    b = obf_boundaries(looks)
    st.dataframe(
        pd.DataFrame({"Look": range(1, looks + 1), "Data collected": [f"{i / looks:.0%}" for i in range(1, looks + 1)],
                      "Stop if |z| ≥": np.round(b, 3)}),
        hide_index=True,
        width="content",
    )
