import altair as alt
import pandas as pd
import streamlit as st

from prediction_helper import CATEGORIES, HIGH_FROM, MEDIUM_FROM, predict
from report import build_report

# section -> key: (label, minimum, maximum, whole number)
SECTIONS = {
    "Applicant": {
        "age": ("Age (years)", 18, 100, True),
        "income": ("Annual income", 1, None, True),
        "number_of_dependants": ("Dependants", 0, 20, True),
        "years_at_current_address": ("Years at current address", 0, 100, True),
    },
    "Loan": {
        "loan_amount": ("Loan amount", 1, None, True),
        "loan_tenure_months": ("Loan tenure (months)", 1, 480, True),
    },
    "Credit history": {
        "number_of_open_accounts": ("Open accounts", 0, 50, True),
        "number_of_closed_accounts": ("Closed accounts", 0, 50, True),
        "total_loan_months": ("Total loan months", 0, 1200, True),
        "total_dpd": ("Total days past due", 0, 10000, True),
        "enquiry_count": ("Credit enquiries", 0, 100, True),
        "credit_utilization_ratio": ("Credit utilisation (%)", 0, 100, False),
    },
}
CHOICES = {"Applicant": ["residence_type"], "Loan": ["loan_purpose", "loan_type"]}
LABELS = {k: v[0] for fields in SECTIONS.values() for k, v in fields.items()} | {
    "loan_purpose": "Loan purpose", "residence_type": "Residence type", "loan_type": "Loan type"}
COLOURS = {"Low": "green", "Medium": "orange", "High": "red"}

HELP = {
    "age": "Applicant's age in completed years.",
    "income": "Total yearly income, as a plain number without commas.",
    "number_of_dependants": "People who rely on the applicant financially.",
    "years_at_current_address": "Full years lived at the present address.",
    "residence_type": "Whether the home is owned, rented or under a mortgage.",
    "loan_amount": "Amount requested, in the same currency as income.",
    "loan_tenure_months": "Time to repay the loan. For example, 3 years = 36.",
    "loan_purpose": "What the loan will be used for.",
    "loan_type": "Secured loans are backed by an asset (collateral); unsecured loans are not.",
    "number_of_open_accounts": "Loan accounts that are still active.",
    "number_of_closed_accounts": "Loan accounts already closed.",
    "total_loan_months": "Combined length, in months, of the applicant's loans.",
    "total_dpd": "DPD means days past due: total days payments were late. Enter 0 if never late.",
    "enquiry_count": "Times lenders have checked the applicant's credit report.",
    "credit_utilization_ratio": "Share of available credit in use. 30,000 used of a 100,000 limit = 30.",
}

st.set_page_config(page_title="Credit risk assessment", page_icon="📊", layout="wide")
st.title("Credit risk assessment")
st.caption("Estimate the probability of loan default and see what drives it.")

with st.sidebar:
    st.header("Risk categories")
    st.markdown(f":green-badge[Low] below {MEDIUM_FROM:.0%}\n\n"
                f":orange-badge[Medium] {MEDIUM_FROM:.0%} to below {HIGH_FROM:.0%}\n\n"
                f":red-badge[High] {HIGH_FROM:.0%} and above")
    st.divider()
    st.caption("LightGBM model with calibrated probabilities. For decision support only.")

with st.expander("What do these fields mean?"):
    st.markdown("\n".join(f"- **{LABELS[k]}:** {text}" for k, text in HELP.items()))

inputs = {}
with st.form("applicant"):
    for column, (section, fields) in zip(st.columns(3), SECTIONS.items()):
        with column.container(border=True, height="stretch"):
            st.subheader(section)
            for name in CHOICES.get(section, []):
                inputs[name] = st.selectbox(LABELS[name], CATEGORIES[name], help=HELP[name])
            # Credit history has six fields, so lay it out in two columns.
            grid = st.columns(2) if len(fields) > 4 else [st]
            for i, (name, (label, low, high, whole)) in enumerate(fields.items()):
                kind = int if whole else float
                inputs[name] = grid[i % len(grid)].number_input(
                    label, min_value=kind(low), max_value=None if high is None else kind(high),
                    value=None, step=kind(1), help=HELP[name])
    submitted = st.form_submit_button("Assess risk", type="primary", width="stretch")

if not submitted:
    st.info("Fill in the three sections and select **Assess risk**.")
    st.stop()

missing = [LABELS[k] for k, v in inputs.items() if v is None]
if missing:
    st.error("Fill in these fields: " + ", ".join(missing))
    st.stop()

probability, category, contributions = predict(inputs)
shown = "below 0.1%" if probability < 0.001 else f"{probability:.1%}"
colour = COLOURS[category]

left, right = st.columns([1, 2])
with left.container(border=True, height="stretch"):
    st.subheader("Result")
    st.markdown(f":{colour}-badge[{category} risk]")
    st.metric("Probability of default", shown)
    st.progress(min(probability, 1.0))
    ratio = inputs["loan_amount"] / inputs["income"]
    st.metric("Loan to annual income", f"{ratio:.2f}×")
    st.download_button(
        "Download PDF report",
        data=build_report(inputs, probability, category, contributions, LABELS),
        file_name="credit_risk_report.pdf", mime="application/pdf",
        on_click="ignore", width="stretch")

with right.container(border=True, height="stretch"):
    st.subheader("What drove this result")
    top = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
    chart = pd.DataFrame([
        {"Factor": f"{LABELS[k]}: {inputs[k]}", "Effect": v,
         "Direction": "Raises risk" if v > 0 else "Lowers risk"} for k, v in top])
    st.altair_chart(
        alt.Chart(chart).mark_bar(cornerRadius=3).encode(
            x=alt.X("Effect:Q", title="SHAP value (log-odds)"),
            y=alt.Y("Factor:N", sort=None, title=None, axis=alt.Axis(labelLimit=260)),
            color=alt.Color("Direction:N", title=None, legend=alt.Legend(orient="bottom"),
                            scale=alt.Scale(domain=["Raises risk", "Lowers risk"],
                                            range=["#c0392b", "#2e8b57"])),
            tooltip=["Factor", alt.Tooltip("Effect:Q", format="+.2f")],
        ).properties(height=300),
        width="stretch")
    st.caption("SHAP values describe the model's behaviour, not proven causes.")
