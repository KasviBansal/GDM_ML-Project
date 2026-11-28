from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import shap
import streamlit as st

def make_features(raw):
    result = raw.copy()
    result["pulse_pressure"] = raw["systolic"] - raw["diastolic"]
    result["mean_arterial_pressure"] = (raw["systolic"] + 2 * raw["diastolic"]) / 3
    result["age_bmi"] = (raw["age"] - 30) * (raw["bmi"] - 25)
    result["bmi_sedentary"] = (raw["bmi"] - 25) * raw["sedentary"]
    result["bmi_family_history"] = (raw["bmi"] - 25) * raw["family_history"]
    result["age_family_history"] = (raw["age"] - 30) * raw["family_history"]
    result["prior_outcome_count"] = raw["prenatal_loss"] + raw["large_child"]
    result["metabolic_flag_count"] = raw["family_history"] + raw["pcos"] + raw["sedentary"]
    return result

def make_explainer(pipeline, background):
    estimator = pipeline.named_steps["model"]
    names = background.columns.tolist()

    def positive_score(values):
        return estimator.predict_proba(pd.DataFrame(values, columns=names))[:, 1]

    return shap.PermutationExplainer(positive_score, shap.maskers.Independent(background), seed=42)

st.set_page_config(page_title="Sumathi GDM Project", layout="wide")
HERE = Path(__file__).resolve().parent


@st.cache_resource
def load_project():
    return joblib.load(HERE / "model.joblib")


project = load_project()


@st.cache_resource
def load_explainer():
    return make_explainer(project["selected"]["pipeline"], project["background"])

st.title("Gestational Diabetes Classification")
st.caption("Sumathi dataset · BTech machine learning project")
st.info("Classroom demonstration. Enter fictional values only. Do not use for screening, diagnosis or treatment.")
profile_tab, results_tab, explain_tab, data_tab = st.tabs(["Try a profile", "Model results", "SHAP explanations", "Data and features"])

with profile_tab:
    st.subheader("Fictional profile")
    st.caption("Enter 12 source values. The dashboard calculates the eight additional model features.")
    values = {}
    with st.form("profile"):
        columns = st.columns(2, gap="large")
        for i, (key, _, label, limits, default) in enumerate(project["fields"]):
            with columns[i // 6]:
                if limits is None:
                    values[key] = st.selectbox(label, [0, 1, None], index=default, key=key,
                                               format_func={0: "No", 1: "Yes", None: "Leave blank"}.get)
                else:
                    step = 1 if isinstance(default, int) else 0.1
                    values[key] = st.number_input(label, *limits, value=default, step=step, key=key)
        submitted = st.form_submit_button("Score fictional profile", type="primary")

    if submitted:
        a, b = values["systolic"], values["diastolic"]
        if a is not None and b is not None and a <= b:
            st.warning("Check the pressure fields. Systolic must be greater than diastolic for this example.")
        else:
            frame = make_features(pd.DataFrame([values], dtype=float))
            selected = project["selected"]
            score = float(selected["pipeline"].predict_proba(frame[selected["columns"]])[0, 1])
            threshold = project["threshold"]
            st.metric("Model score", f"{score:.3f}")
            st.write(f"{'At or above' if score >= threshold else 'Below'} the demonstration threshold of {threshold:.2f}.")
            st.subheader("Why the model gave this score")
            columns = selected["columns"]
            processed = selected["pipeline"].named_steps["preprocess"].transform(frame[columns])
            explanation = load_explainer()(processed, max_evals=4 * (2 * len(columns) + 1), silent=True)[0]
            base = float(explanation.base_values)
            if not np.isclose(base + explanation.values.sum(), score, atol=1e-6):
                st.error("Could not verify the explanation for this score.")
            else:
                effects = pd.Series(explanation.values, index=processed.columns, name="Contribution")
                shown = effects.loc[effects.abs().nlargest(8).index].rename_axis("Feature").reset_index()
                st.caption(f"Reference score {base:.3f}. Positive values raise the score and negative values lower it.")
                st.bar_chart(shown, x="Feature", y="Contribution", horizontal=True, color="#57707A")
                st.caption("The chart shows the eight largest contributions for this fictional profile.")
            derived = frame[project["formulas"]["Derived feature"].tolist()].T.round(2)
            derived.columns = ["Computed value"]
            st.dataframe(derived, width="stretch")

with results_tab:
    st.subheader("Held-out test results")
    name, training, n_features = project["selected_key"]
    st.caption(f"Selected by five-fold training CV · {name} · {training} · {n_features} features")
    st.dataframe(project["test_metrics"].round(3), hide_index=True, width="stretch")
    st.subheader("Feature and training-size comparison")
    st.dataframe(project["deltas"].round(3), hide_index=True, width="stretch")
    st.subheader("Sensitivity to missing data")
    st.caption("Measurement gaps differ by label in this dataset and can inflate apparent performance.")
    st.dataframe(project["sensitivity"].round(3), hide_index=True, width="stretch")
    for label, filename in list(project["plots"].items())[3:6]:
        st.image(str(HERE / filename), caption=label, width="stretch")

with explain_tab:
    st.subheader("Global feature contributions")
    st.caption("Mean absolute SHAP across 100 original test cases. The chart explains the trained model.")
    for label, filename in list(project["plots"].items())[6:]:
        st.image(str(HERE / filename), caption=label, width="stretch")

with data_tab:
    st.subheader("Original cases and training rows")
    st.caption("SMOTENC generates synthetic training rows. Cross-validation and testing use original cases.")
    st.dataframe(project["splits"].round(2), width="stretch")
    st.dataframe(project["formulas"], hide_index=True, width="stretch")
    for label, filename in list(project["plots"].items())[:3]:
        st.image(str(HERE / filename), caption=label, width="stretch")
