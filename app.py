import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

from experiments.registry import EXPERIMENTS
from utils.analysis import analyze_result
from utils.comparison import compare_experiment, explain_comparison
from utils.education import (
    check_answer,
    explain_answer,
    grade_questions,
    make_challenge,
    make_experiment_questions,
)
from utils.physics_assistant import (
    answer_with_api,
    is_explanation_request,
    local_answer,
)
from utils.localization import (
    LANGUAGES,
    experiment_category,
    experiment_description,
    experiment_name,
    localize_result,
    localized_error,
    parameter_label,
    ui_texts,
)
from utils.pdf_report import create_pdf_report
from utils.storage import (
    initialize_storage,
    list_experiment_runs,
    list_quiz_scores,
    profile_progress,
    result_from_record,
    save_experiment_run,
    save_quiz_score,
)


st.set_page_config(
    page_title="VPLab – Virtual Physics Laboratory",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

initialize_storage()
pending_record = st.session_state.pop("vplab_pending_load", None)
if pending_record:
    loaded_key = pending_record["experiment_key"]
    st.session_state["vplab_experiment"] = loaded_key
    st.session_state["vplab_experiment_key"] = loaded_key
    st.session_state["vplab_result"] = result_from_record(pending_record)
    st.session_state["vplab_simulation_generation"] = (
        st.session_state.get("vplab_simulation_generation", 0) + 1
    )
    for parameter_key, value in pending_record["parameters"].items():
        if parameter_key == "formula":
            st.session_state["vplab_custom_formula"] = value
        else:
            st.session_state[f"{loaded_key}_{parameter_key}"] = value

st.markdown(
    """
<style>
:root {
  --vplab-text: #000000;
  --vplab-input: #F2F2F2;
  --vplab-blue: #003366;
  --vplab-border: #D9D9D9;
}
.stApp {
  background: #FFFFFF;
  color: var(--vplab-text);
}
.stApp p, .stApp label, .stApp h1, .stApp h2, .stApp h3,
.stApp h4, .stApp h5, .stApp h6, .stApp [data-testid="stCaption"],
.stApp [data-testid="stMarkdownContainer"] {
  color: var(--vplab-text);
}
.block-container {padding-top: 1.15rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {
  background: #FFFFFF;
  border-right: 1px solid var(--vplab-border);
}
[data-testid="stSidebar"] * {color: var(--vplab-text);}
[data-testid="stMetric"] {
  background: var(--vplab-input);
  border: 1px solid var(--vplab-border);
  border-radius: 14px;
  padding: 12px;
}
.vplab-hero {
  padding: 1.2rem 1.5rem;
  border: 1px solid var(--vplab-border);
  border-left: 5px solid var(--vplab-blue);
  border-radius: 14px;
  margin-bottom: 1rem;
  background: #FFFFFF;
  color: var(--vplab-text);
  box-shadow: 0 6px 18px #0000000d;
}
.vplab-hero h1, .vplab-hero p {color:var(--vplab-text); margin:0;}
.vplab-hero p {margin:.35rem 0 0;}
[data-testid="stTextInput"] input,
[data-testid="stNumberInput"] input,
[data-testid="stTextArea"] textarea,
[data-baseweb="input"] input,
[data-baseweb="select"] > div {
  background: var(--vplab-input) !important;
  color: var(--vplab-text) !important;
  border-color: var(--vplab-border) !important;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stNumberInput"] input:focus,
[data-testid="stTextArea"] textarea:focus,
[data-baseweb="input"] input:focus,
[data-baseweb="select"] > div:focus-within {
  border-color: var(--vplab-blue) !important;
  box-shadow: 0 0 0 1px var(--vplab-blue) !important;
}
[role="listbox"], [role="option"], [data-baseweb="menu"] {
  background: #FFFFFF;
  color: var(--vplab-text);
}
[role="option"][aria-selected="true"],
[role="option"]:hover {
  background: var(--vplab-blue) !important;
  color: #FFFFFF !important;
}
[role="option"][aria-selected="true"] *,
[role="option"]:hover * {color:#FFFFFF !important;}
[data-testid="stButton"] > button,
[data-testid="stFormSubmitButton"] > button,
[data-testid="stDownloadButton"] > button {
  background: var(--vplab-blue);
  color: #FFFFFF;
  border: 1px solid var(--vplab-blue);
  border-radius: 8px;
}
[data-testid="stButton"] > button:hover,
[data-testid="stFormSubmitButton"] > button:hover,
[data-testid="stDownloadButton"] > button:hover {
  background: #004080;
  color: #FFFFFF;
  border-color: #004080;
}
[data-testid="stButton"] > button:disabled,
[data-testid="stFormSubmitButton"] > button:disabled,
[data-testid="stDownloadButton"] > button:disabled {
  background: var(--vplab-border);
  color: var(--vplab-text);
  border-color: var(--vplab-border);
}
[data-testid="stRadio"] input,
[data-testid="stCheckbox"] input,
[data-baseweb="slider"] [role="slider"] {
  accent-color: var(--vplab-blue);
}
[data-testid="stRadio"] label:has(input:checked) {
  background: var(--vplab-blue);
  color: #FFFFFF;
  border-radius: 7px;
  padding: .3rem .55rem;
}
[data-testid="stRadio"] label:has(input:checked) * {color:#FFFFFF;}
[role="tab"][aria-selected="true"],
[data-testid="stSegmentedControl"] button[aria-pressed="true"] {
  background: var(--vplab-blue) !important;
  color: #FFFFFF !important;
}
[role="tab"][aria-selected="true"] *,
[data-testid="stSegmentedControl"] button[aria-pressed="true"] * {
  color: #FFFFFF !important;
}
[data-testid="stExpander"] {
  border: 1px solid var(--vplab-border);
  border-radius: 10px;
}
[data-testid="stDataFrame"] {
  border: 1px solid var(--vplab-border);
}
[data-testid="stProgressBar"] > div > div {
  background: var(--vplab-blue);
}
a {color:var(--vplab-blue);}
</style>
""",
    unsafe_allow_html=True,
)


def configured_api_key():
    key = os.environ.get("OPENAI_API_KEY")
    secrets_file = Path(".streamlit") / "secrets.toml"
    if key:
        return key
    if secrets_file.is_file():
        return st.secrets.get("OPENAI_API_KEY", "")
    return ""


def series_color(name, index):
    label = name.casefold()
    if any(term in label for term in ("force", "tension", "accélération", "acceleration")):
        return "#dc2626"
    if any(term in label for term in ("vitesse", "velocity")):
        return "#f97316"
    if any(term in label for term in ("énergie", "energie", "energy")):
        return "#8b5cf6"
    if any(term in label for term in ("champ", "field")):
        return "#10b981"
    if any(term in label for term in ("courant", "current")):
        return "#0891b2"
    if any(term in label for term in ("puissance", "power")):
        return "#eab308"
    return ["#ec4899", "#14b8a6", "#6366f1", "#64748b"][index % 4]


def format_parameters(experiment, parameters, language):
    labels = {
        parameter.key: parameter_label(parameter, language, experiment.key)
        for parameter in experiment.parameters
    }
    labels["formula"] = ui_texts(language)["custom"]
    return ", ".join(
        f"{labels.get(key, key)}={value}" for key, value in parameters.items()
    )


with st.sidebar:
    st.markdown("## 🔬 **VPLab**")
    st.caption("VPLab")
    language_before_selection = st.session_state.get("vplab_language", "fr")
    lang = st.radio(
        ui_texts(language_before_selection)["language"],
        options=list(LANGUAGES),
        format_func=lambda value: LANGUAGES[value],
        horizontal=True,
        key="vplab_language",
    )
    tr = ui_texts(lang)
    experiment_by_key = {experiment.key: experiment for experiment in EXPERIMENTS}
    profile_name = st.text_input(
        tr["profile"], max_chars=64, key="vplab_profile"
    )
    st.caption(tr["profile_notice"])
    if profile_name.strip():
        saved_runs = list_experiment_runs(profile_name, limit=100)
        progress_summary = profile_progress(profile_name)
        st.caption(
            f"{tr['saved_runs_count']}: {progress_summary['run_count']} · "
            f"{tr['quiz_scores_count']}: {progress_summary['quiz_count']}"
        )
        if progress_summary["best_percent"] is not None:
            st.caption(
                f"{tr['best_score']}: "
                f"{progress_summary['best_percent']:.1f}%"
            )
        if progress_summary["quiz_count"]:
            st.caption(tr["achievement_first_quiz"])
        if saved_runs:
            run_labels = {
                row["id"]: (
                    f"{row['created_at'][:10]} · "
                    f"{experiment_name(experiment_by_key[row['experiment_key']], lang)}"
                )
                for row in saved_runs
                if row["experiment_key"] in experiment_by_key
            }
            if run_labels:
                selected_run_id = st.selectbox(
                    tr["history"],
                    list(run_labels),
                    format_func=lambda run_id: run_labels[run_id],
                    key=f"saved_run_{profile_name.casefold()}",
                )
                if st.button(tr["load_run"], key="load_saved_run"):
                    st.session_state["vplab_pending_load"] = next(
                        row for row in saved_runs if row["id"] == selected_run_id
                    )
                    st.rerun()
    st.markdown("---")
    st.subheader(tr["select"])
    selected_key = st.selectbox(
        tr["select"],
        [experiment.key for experiment in EXPERIMENTS],
        format_func=lambda key: (
            f"{experiment_by_key[key].icon}  "
            f"{experiment_category(experiment_by_key[key], lang)}"
            f" · {experiment_name(experiment_by_key[key], lang)}"
        ),
        label_visibility="collapsed",
        key="vplab_experiment",
    )
    experiment = experiment_by_key[selected_key]
    st.markdown("---")
    st.subheader(tr["params"])
    params = {}
    if experiment.key == "custom":
        params["formula"] = st.text_input(
            tr["custom"], "exp(-0.2*x)*cos(3*x)", key="vplab_custom_formula"
        )
    for parameter in experiment.parameters:
        label = parameter_label(parameter, lang, experiment.key)
        minimum, maximum = parameter.minimum, parameter.maximum
        if minimum is not None and maximum is not None:
            widget_key = f"{selected_key}_{parameter.key}"
            if all(
                isinstance(value, int)
                for value in (minimum, maximum, parameter.default, parameter.step)
            ):
                params[parameter.key] = st.slider(
                    label, minimum, maximum, parameter.default, parameter.step,
                    key=widget_key,
                )
            else:
                params[parameter.key] = st.slider(
                    label, float(minimum), float(maximum), float(parameter.default),
                    float(parameter.step), key=widget_key,
                )
        else:
            params[parameter.key] = st.number_input(
                label,
                value=float(parameter.default),
                format=parameter.format,
                key=f"{selected_key}_{parameter.key}",
            )
    st.markdown("---")
    simulation_speed = st.select_slider(
        tr["speed"], options=[0.25, 0.5, 1.0, 2.0, 4.0], value=1.0
    )

direction = "rtl" if lang == "ar" else "ltr"
alignment = "right" if lang == "ar" else "left"
st.markdown(
    f"""
<style>
.stApp, [data-testid="stSidebar"], [data-testid="stMain"] {{
    direction: {direction};
    text-align: {alignment};
}}
.stPlotlyChart {{ direction: ltr; }}
</style>
""",
    unsafe_allow_html=True,
)

st.markdown(
    f'<div class="vplab-hero"><h1>🔬 {tr["title"]}</h1>'
    f'<p>{tr["subtitle"]} &nbsp;·&nbsp; {experiment.icon} '
    f'{experiment_name(experiment, lang)}</p></div>',
    unsafe_allow_html=True,
)

with st.expander(tr["lesson"], expanded=False):
    st.markdown(f"**{tr['description']}**")
    st.write(experiment_description(experiment, lang))
    st.markdown(
        f"**{tr['parameters_current']}:** "
        f"{format_parameters(experiment, params, lang)}"
    )
    saved_result = st.session_state.get("vplab_result")
    if st.session_state.get("vplab_experiment_key") == selected_key and saved_result:
        st.markdown(f"**{tr['equation']}**")
        st.latex(saved_result.equation)

with st.expander(f"🤖 {tr['assistant']}", expanded=False):
    st.caption(
        "Local text help works offline. Optional text chat uses OPENAI_API_KEY."
        if lang == "en" else
        "L'aide écrite locale fonctionne hors ligne. Le chat distant est facultatif."
        if lang == "fr" else
        "تعمل المساعدة النصية محلياً دون اتصال. المحادثة الخارجية اختيارية."
    )
    assistant_key = configured_api_key()
    history_key = f"vplab_chat_{selected_key}_{lang}"
    history = st.session_state.setdefault(history_key, [])
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    model_col, experiment_col, results_col = st.columns(3)
    response_type = None
    if model_col.button(
        tr["explain_model"], key=f"assistant_model_{selected_key}_{lang}"
    ):
        response_type = "model"
    elif experiment_col.button(
        tr["explain_experiment"], key=f"assistant_experiment_{selected_key}_{lang}"
    ):
        response_type = "experiment"
    elif results_col.button(
        tr["interpret_results"], key=f"assistant_results_{selected_key}_{lang}"
    ):
        response_type = "results"

    with st.form(f"assistant_form_{selected_key}_{lang}", clear_on_submit=True):
        question = st.text_input(tr["assistant_question"])
        submitted = st.form_submit_button(tr["ask"], type="primary")
    if response_type or (submitted and question.strip()):
        prompt = {
            "model": tr["explain_model"],
            "experiment": tr["explain_experiment"],
            "results": tr["interpret_results"],
        }.get(response_type, question.strip())
        history.append({"role": "user", "content": prompt})
        try:
            current_result = experiment.simulate(params)
            current_name = experiment_name(experiment, lang)
            description = experiment_description(experiment, lang)
            if (
                assistant_key
                and response_type is None
                and not is_explanation_request(prompt)
            ):
                reply = answer_with_api(
                    prompt,
                    current_name,
                    current_result.equation,
                    params,
                    assistant_key,
                    lang,
                )
            else:
                reply = local_answer(
                    prompt,
                    current_name,
                    current_result.equation,
                    params,
                    lang,
                    description,
                    current_result,
                    response_type,
                )
            history.append({"role": "assistant", "content": reply})
        except (RuntimeError, ValueError, KeyError) as error:
            st.error(
                f"{tr['assistant_error']}: {localized_error(error, lang)}"
            )
        st.rerun()

col_start, col_reset = st.columns([3, 1])
with col_start:
    start = st.button(tr["start"], type="primary", width="stretch")
with col_reset:
    reset = st.button(tr["reset"], width="stretch")

if reset:
    st.session_state.pop("vplab_result", None)
    st.session_state["vplab_progress"] = 0
if start:
    try:
        st.session_state["vplab_result"] = experiment.simulate(params)
        st.session_state["vplab_experiment_key"] = selected_key
        st.session_state["vplab_progress"] = 0
        st.session_state["vplab_simulation_generation"] = (
            st.session_state.get("vplab_simulation_generation", 0) + 1
        )
    except (ValueError, RuntimeError, FloatingPointError, TypeError) as error:
        st.error(
            f"{tr['simulation_error']}: {localized_error(error, lang)}"
        )

result = st.session_state.get("vplab_result")
if st.session_state.get("vplab_experiment_key") != selected_key:
    result = None
if result is not None:
    display_result = localize_result(result, experiment, lang)
    x = np.asarray(result.x, dtype=float)
    y = np.asarray(result.y, dtype=float)
    df = pd.DataFrame({
        display_result.x_label: x,
        display_result.y_label: y,
    })
    for name, values in display_result.series.items():
        values = np.asarray(values)
        if values.size == x.size:
            df[name] = values

    c1, c2, c3, c4 = st.columns(4)
    c1.metric(tr["points"], len(x))
    c2.metric(tr["maximum"], f"{np.nanmax(y):.5g}")
    c3.metric(tr["minimum"], f"{np.nanmin(y):.5g}")
    c4.metric(tr["mean"], f"{np.nanmean(y):.5g}")

    st.subheader(tr["analysis"])
    try:
        st.markdown(analyze_result(display_result, lang))
    except ValueError as error:
        st.warning(f"{tr['analysis_error']}: {error}")

    main = go.Figure()
    main.add_trace(
        go.Scatter(
            x=x, y=y, mode="lines", name=display_result.title,
            line=dict(color="#2563eb", width=3),
            fill="tozeroy", fillcolor="rgba(37,99,235,0.08)",
        )
    )
    main.update_layout(
        template="plotly_white", height=470,
        title=display_result.title, xaxis_title=display_result.x_label,
        yaxis_title=display_result.y_label,
        margin=dict(l=20, r=20, t=60, b=20), legend=dict(orientation="h"),
        colorway=["#2563eb", "#f97316", "#10b981", "#8b5cf6", "#ec4899", "#0891b2"],
        hovermode="x unified",
    )

    plot_col, equation_col = st.columns([2.2, 1])
    with plot_col:
        st.subheader(tr["plot"])
        st.plotly_chart(main, width="stretch")
    with equation_col:
        st.subheader(tr["model"])
        st.latex(
            display_result.equation.replace(" ", "\\ ").replace("×", "*").replace("²", "^2")
            if "\\" in display_result.equation or "^" in display_result.equation
            else display_result.equation
        )
        if display_result.notes:
            st.info(display_result.notes)

    st.subheader(tr["timeline"])
    progress = st.slider(
        tr["timeline"], 0, 100, st.session_state.get("vplab_progress", 0),
        label_visibility="collapsed", key="vplab_timeline",
    )
    st.session_state["vplab_progress"] = progress

    if len(x) > 1:
        index = int(np.clip(round(progress / 100 * (len(x) - 1)), 0, len(x) - 1))
        animation = go.Figure(
            data=[
                go.Scatter(
                    x=x, y=y, mode="lines", name=tr["animation"],
                    line=dict(color="#2563eb", width=3),
                ),
                go.Scatter(
                    x=[x[index]], y=[y[index]], mode="markers", name=experiment_name(experiment, lang),
                    marker=dict(size=17, color="#f97316", line=dict(width=2, color="white")),
                ),
            ]
        )
        frame_indices = np.linspace(0, len(x) - 1, min(len(x), 60), dtype=int)
        animation.frames = [
            go.Frame(
                data=[go.Scatter(x=[x[i]], y=[y[i]])],
                name=str(frame_number),
                traces=[1],
            )
            for frame_number, i in enumerate(frame_indices)
        ]
        animation.update_layout(
            updatemenus=[{
                "type": "buttons",
                "buttons": [
                    {
                        "label": "تشغيل" if lang == "ar" else "Lire" if lang == "fr" else "Play",
                        "method": "animate",
                        "args": [None, {
                            "frame": {"duration": max(20, int(50 / simulation_speed)),
                                      "redraw": True},
                            "fromcurrent": True,
                        }],
                    },
                    {
                        "label": "إيقاف مؤقت" if lang == "ar" else "Pause",
                        "method": "animate",
                        "args": [[None], {
                            "mode": "immediate",
                            "frame": {"duration": 0, "redraw": False},
                        }],
                    },
                ],
                "x": 0,
                "y": 1.16,
            }]
        )
        animation.update_layout(
            template="plotly_white", height=390,
            title=tr["animation"], xaxis_title=display_result.x_label,
            yaxis_title=display_result.y_label, hovermode="closest",
            margin=dict(l=20, r=20, t=70, b=20),
        )
        st.plotly_chart(animation, width="stretch")
        st.caption(tr["play_help"])

    if result.series:
        chart = go.Figure()
        colors = []
        for i, (name, values) in enumerate(display_result.series.items()):
            values = np.asarray(values)
            if values.size == len(x):
                color = series_color(name, i)
                colors.append(color)
                chart.add_trace(
                    go.Scatter(
                        x=x, y=values, name=name, mode="lines",
                        line=dict(color=color, width=2),
                    )
                )
        chart.update_layout(
            template="plotly_white", height=380,
            xaxis_title=display_result.x_label,
            title=tr["related"],
            colorway=colors or ["#2563eb"], hovermode="x unified",
        )
        chart.update_traces(line=dict(width=3))
        chart.update_xaxes(showgrid=True, gridcolor="#e2e8f0")
        chart.update_yaxes(
            showgrid=True, gridcolor="#e2e8f0", zerolinecolor="#94a3b8"
        )
        if selected_key == "ideal_gas" and "Produit PV (J)" in result.series:
            pv_values = np.asarray(result.series["Produit PV (J)"], dtype=float)
            chart.update_yaxes(
                range=[0, float(np.nanmax(pv_values)) * 1.2],
                fixedrange=True,
            )
        st.plotly_chart(chart, width="stretch")

    st.subheader(tr["table"])
    st.dataframe(df, width="stretch", height=320)

    questions = make_experiment_questions(
        experiment, result, lang, "easy", params
    )
    generation = st.session_state.get("vplab_simulation_generation", 0)
    practice_result_key = (
        f"experiment_quiz_result_{selected_key}_{generation}"
    )
    with st.expander(tr["questions"], expanded=False):
        practice_answers = {}
        with st.form(f"experiment_quiz_{selected_key}_{generation}_{lang}"):
            for question in questions:
                st.markdown(f"**{question['prompt']}**")
                answer_key = (
                    f"experiment_answer_{selected_key}_{generation}_"
                    f"{question['id']}_{lang}"
                )
                if question["kind"] == "multiple_choice":
                    practice_answers[question["id"]] = st.radio(
                        tr["question_mc"],
                        question["choices"],
                        key=answer_key,
                        label_visibility="collapsed",
                    )
                else:
                    practice_answers[question["id"]] = st.number_input(
                        tr["your_answer"],
                        value=0.0,
                        key=answer_key,
                    )
            practice_submitted = st.form_submit_button(
                tr["submit_answers"], type="primary"
            )
        if practice_submitted:
            score, _ = grade_questions(questions, practice_answers, lang)
            st.session_state[practice_result_key] = {
                "answers": practice_answers,
                "score": score,
                "saved": False,
            }
            if profile_name.strip():
                try:
                    save_quiz_score(
                        profile_name, selected_key, "experiment-easy",
                        score, len(questions),
                    )
                    st.session_state[practice_result_key]["saved"] = True
                except (ValueError, OSError) as error:
                    st.error(f"{tr['save_error']}: {localized_error(error, lang)}")
        practice_outcome = st.session_state.get(practice_result_key)
        if practice_outcome:
            practice_percent = practice_outcome["score"] / len(questions)
            st.metric(
                tr["score"],
                f"{practice_outcome['score']}/{len(questions)} "
                f"({practice_percent:.0%})",
            )
            _, feedback_items = grade_questions(
                questions, practice_outcome["answers"], lang
            )
            for question, feedback in zip(questions, feedback_items):
                verdict = tr["correct"] if feedback["correct"] else tr["incorrect"]
                st.markdown(f"**{verdict}** — {feedback['explanation']}")
            if not practice_outcome["saved"]:
                st.info(tr["profile_required"])

    with st.expander(tr["compare"], expanded=False):
        comparable_parameters = [
            parameter for parameter in experiment.parameters
            if parameter.minimum is not None
            and parameter.maximum is not None
            and parameter.key in params
            and isinstance(params[parameter.key], (int, float))
        ]
        if comparable_parameters:
            selected_parameter = st.selectbox(
                tr["choose_parameter"],
                comparable_parameters,
                format_func=lambda parameter: parameter_label(
                    parameter, lang, experiment.key
                ),
                key=f"compare_parameter_{selected_key}",
            )
            comparison_value = st.number_input(
                tr["comparison_value"],
                min_value=float(selected_parameter.minimum),
                max_value=float(selected_parameter.maximum),
                value=float(params[selected_parameter.key]),
                step=float(selected_parameter.step),
                key=(
                    f"compare_value_{selected_key}_{selected_parameter.key}"
                ),
            )
            if st.button(
                tr["run_comparison"], key=f"run_compare_{selected_key}"
            ):
                try:
                    comparison = compare_experiment(
                        experiment, params, selected_parameter.key, comparison_value
                    )
                    st.session_state["vplab_comparison"] = {
                        "experiment_key": selected_key,
                        "parameters": dict(params),
                        "comparison": comparison,
                    }
                except (ValueError, RuntimeError, FloatingPointError, TypeError) as error:
                    st.error(
                        f"{tr['comparison_error']}: {localized_error(error, lang)}"
                    )
            comparison_state = st.session_state.get("vplab_comparison")
            if (
                comparison_state
                and comparison_state["experiment_key"] == selected_key
                and comparison_state["parameters"] == params
            ):
                comparison = comparison_state["comparison"]
                original_result = localize_result(
                    comparison["original_result"], experiment, lang
                )
                modified_result = localize_result(
                    comparison["modified_result"], experiment, lang
                )
                original_col, modified_col = st.columns(2)
                for column, comparison_result, label, color in (
                    (
                        original_col, original_result, tr["original"], "#2563eb"
                    ),
                    (
                        modified_col, modified_result, tr["modified"], "#f97316"
                    ),
                ):
                    with column:
                        st.plotly_chart(
                            go.Figure(
                                data=[
                                    go.Scatter(
                                        x=comparison_result.x,
                                        y=comparison_result.y,
                                        mode="lines",
                                        name=label,
                                        line=dict(color=color, width=3),
                                    )
                                ],
                                layout=go.Layout(
                                    template="plotly_white",
                                    title=f"{experiment_name(experiment, lang)} · {label}",
                                    xaxis_title=comparison_result.x_label,
                                    yaxis_title=comparison_result.y_label,
                                    height=340,
                                ),
                            ),
                            width="stretch",
                        )
                        finite_values = np.asarray(
                            comparison_result.y, dtype=float
                        )
                        finite_values = finite_values[
                            np.isfinite(finite_values)
                        ]
                        if finite_values.size:
                            st.metric(
                                f"{tr['final_value']} · {comparison_result.y_label}",
                                f"{finite_values[-1]:.5g}",
                            )
                            st.caption(
                                f"{tr['minimum']}: {np.min(finite_values):.5g} · "
                                f"{tr['maximum']}: {np.max(finite_values):.5g}"
                            )
                parameter_text = parameter_label(
                    selected_parameter, lang, experiment.key
                )
                st.markdown(
                    explain_comparison(comparison, parameter_text, lang)
                )
        else:
            st.info(tr["no_comparison"])

    if st.button(tr["saved"], key=f"save_run_{selected_key}"):
        if not profile_name.strip():
            st.error(tr["profile_required"])
        else:
            try:
                save_experiment_run(
                    profile_name,
                    selected_key,
                    params,
                    result,
                    lang,
                )
                st.success(tr["save_success"])
            except (ValueError, TypeError, OSError) as error:
                st.error(f"{tr['save_error']}: {localized_error(error, lang)}")

    st.subheader(tr["export"])
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    st.download_button(tr["csv"], csv_bytes, "vplab_results.csv", "text/csv")
    report_language = st.selectbox(
        tr["report_language"],
        options=["fr", "en"],
        index=0 if lang == "fr" else 1,
        format_func=lambda value: (
            tr["report_fr"] if value == "fr" else tr["report_en"]
        ),
        key="vplab_report_language",
    )
    try:
        pdf_bytes = create_pdf_report(
            experiment, params, result, report_language, profile_name
        )
        st.download_button(
            tr["download_report"],
            pdf_bytes,
            f"vplab_report_{report_language}.pdf",
            "application/pdf",
        )
    except (ValueError, TypeError, OSError) as error:
        st.error(f"{tr['export']}: {localized_error(error, lang)}")
else:
    description = experiment_description(experiment, lang)
    st.info(description)

with st.expander(tr["quiz"], expanded=False):
    difficulty = st.selectbox(
        tr["difficulty"],
        ["easy", "medium", "advanced"],
        format_func=lambda value: tr[value],
        key="challenge_difficulty",
    )
    time_limit_minutes = st.slider(
        tr["time_limit"], min_value=0, max_value=30, value=0, step=1,
        key="challenge_time_limit",
    )
    if st.button(tr["start_quiz"], type="primary", key="start_challenge"):
        try:
            challenge_questions = make_challenge(EXPERIMENTS, difficulty, lang)
            challenge_id = st.session_state.get("vplab_challenge_id", 0) + 1
            st.session_state["vplab_challenge_id"] = challenge_id
            st.session_state["vplab_challenge"] = {
                "questions": challenge_questions,
                "experiment_keys": list(dict.fromkeys(
                    question["experiment_key"] for question in challenge_questions
                )),
                "difficulty": difficulty,
                "time_limit": time_limit_minutes * 60,
                "started_at": time.time(),
                "language": lang,
                "id": challenge_id,
            }
            st.session_state.pop("vplab_challenge_result", None)
        except (ValueError, RuntimeError, FloatingPointError, TypeError) as error:
            st.error(
                f"{tr['simulation_error']}: {localized_error(error, lang)}"
            )

    challenge = st.session_state.get("vplab_challenge")
    if challenge:
        if challenge["language"] != lang:
            selected_experiments = [
                experiment_by_key[key]
                for key in challenge["experiment_keys"]
                if key in experiment_by_key
            ]
            challenge["questions"] = make_challenge(
                selected_experiments, challenge["difficulty"], lang
            )
            challenge["language"] = lang
        challenge_questions = challenge["questions"]
        if challenge["time_limit"]:
            remaining = max(
                0,
                int(challenge["time_limit"] - (time.time() - challenge["started_at"])),
            )
            components.html(
                f"""
                <div dir="{direction}" style="font:600 16px sans-serif;">
                  {tr['time_remaining']}: <span id="vplab-countdown"></span>
                </div>
                <script>
                  let remainingSeconds = {remaining};
                  const timer = document.getElementById("vplab-countdown");
                  function updateTimer() {{
                    const minutes = Math.floor(remainingSeconds / 60);
                    const seconds = remainingSeconds % 60;
                    timer.textContent = `${{minutes}}:${{String(seconds).padStart(2, "0")}}`;
                    if (remainingSeconds > 0) remainingSeconds -= 1;
                  }}
                  updateTimer();
                  setInterval(updateTimer, 1000);
                </script>
                """,
                height=44,
            )

        with st.form(f"challenge_form_{challenge['id']}"):
            challenge_answers = {}
            for index, question in enumerate(challenge_questions, start=1):
                st.markdown(
                    f"**{index}. {question['experiment_name']}**  \n"
                    f"{question['prompt']}"
                )
                answer_key = (
                    f"challenge_{challenge['id']}_{question['id']}_{lang}"
                )
                if question["kind"] == "multiple_choice":
                    challenge_answers[question["id"]] = st.radio(
                        tr["question_mc"],
                        question["choices"],
                        key=answer_key,
                        label_visibility="collapsed",
                    )
                else:
                    challenge_answers[question["id"]] = st.number_input(
                        tr["your_answer"], value=0.0, key=answer_key,
                    )
            challenge_submitted = st.form_submit_button(
                tr["submit_answers"], type="primary"
            )

        if challenge_submitted:
            score, _ = grade_questions(
                challenge_questions, challenge_answers, lang
            )
            timed_out = bool(
                challenge["time_limit"]
                and time.time() - challenge["started_at"] > challenge["time_limit"]
            )
            if timed_out:
                score = 0
            challenge_result = {
                "answers": challenge_answers,
                "score": score,
                "timed_out": timed_out,
                "saved": False,
            }
            if profile_name.strip():
                try:
                    save_quiz_score(
                        profile_name,
                        None,
                        challenge["difficulty"],
                        score,
                        len(challenge_questions),
                    )
                    challenge_result["saved"] = True
                except (ValueError, OSError) as error:
                    st.error(f"{tr['save_error']}: {localized_error(error, lang)}")
            st.session_state["vplab_challenge_result"] = challenge_result

        challenge_result = st.session_state.get("vplab_challenge_result")
        if challenge_result:
            st.subheader(tr["challenge_summary"])
            challenge_percent = (
                challenge_result["score"] / len(challenge_questions)
            )
            st.metric(
                tr["score"],
                f"{challenge_result['score']}/{len(challenge_questions)} "
                f"({challenge_percent:.0%})",
            )
            if challenge_result["timed_out"]:
                st.warning(tr["timed_out"])
            for question in challenge_questions:
                answer = challenge_result["answers"].get(question["id"])
                correct = (
                    False
                    if challenge_result["timed_out"]
                    else check_answer(question, answer)
                )
                verdict = tr["correct"] if correct else tr["incorrect"]
                st.markdown(
                    f"**{question['experiment_name']} — {verdict}**  \n"
                    f"{explain_answer(question, correct, lang)}"
                )
            if not challenge_result["saved"]:
                st.info(tr["profile_required"])

if profile_name.strip():
    with st.expander(tr["history"], expanded=False):
        stored_runs = list_experiment_runs(profile_name, limit=20)
        if stored_runs:
            run_rows = [
                {
                    tr["date"]: row["created_at"][:10],
                    tr["select"]: experiment_name(
                        experiment_by_key[row["experiment_key"]], lang
                    ),
                    tr["parameters_current"]: format_parameters(
                        experiment_by_key[row["experiment_key"]],
                        row["parameters"],
                        lang,
                    ),
                }
                for row in stored_runs
                if row["experiment_key"] in experiment_by_key
            ]
            st.subheader(tr["experiment_history"])
            st.dataframe(pd.DataFrame(run_rows), width="stretch", hide_index=True)
        else:
            st.info(tr["no_history"])
        stored_scores = list_quiz_scores(profile_name, limit=20)
        st.subheader(tr["quiz_history"])
        if stored_scores:
            score_rows = [
                {
                    tr["date"]: row["created_at"][:10],
                    tr["difficulty"]: tr.get(
                        row["difficulty"].replace("experiment-", ""),
                        row["difficulty"],
                    ),
                    tr["score"]: f"{row['score']}/{row['total']}",
                }
                for row in stored_scores
            ]
            st.dataframe(pd.DataFrame(score_rows), width="stretch", hide_index=True)
        else:
            st.info(tr["no_history"])
