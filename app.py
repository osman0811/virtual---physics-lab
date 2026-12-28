import io
import os
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

from experiments.registry import EXPERIMENTS
from utils.analysis import analyze_result
from utils.physics_assistant import (
    answer_with_api,
    is_explanation_request,
    local_answer,
    synthesize_speech,
    transcribe_audio,
)


st.set_page_config(
    page_title="VPLab – Virtual Physics Laboratory",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
.block-container {padding-top: 1.15rem; padding-bottom: 2rem;}
[data-testid="stSidebar"] {background: linear-gradient(180deg,#101827 0%,#172554 100%);}
[data-testid="stSidebar"] * {color: #e5edff;}
[data-testid="stMetric"] {
  background: linear-gradient(135deg,#f8fbff,#edf4ff);
  border: 1px solid #dbeafe; border-radius: 14px; padding: 12px;
}
.vplab-hero {
  padding: 1.2rem 1.5rem; border-radius: 18px; margin-bottom: 1rem;
  background: linear-gradient(110deg,#102a56,#2563eb 60%,#06b6d4);
  color: white; box-shadow: 0 12px 30px #1e3a8a30;
}
.vplab-hero h1 {color:white; margin:0;}
.vplab-hero p {color:#e0f2fe; margin:.35rem 0 0;}
div[data-testid="stButton"] > button[kind="primary"] {
  background: linear-gradient(90deg,#2563eb,#0891b2); border:0;
}
</style>
""",
    unsafe_allow_html=True,
)

texts = {
    "fr": {
        "title": "Laboratoire Virtuel de Physique",
        "subtitle": "Explorez. Simulez. Découvrez.",
        "select": "Choisir une expérience",
        "params": "Paramètres",
        "start": "Lancer la simulation",
        "reset": "Réinitialiser",
        "plot": "Graphique",
        "table": "Table des valeurs",
        "export": "Exporter",
        "results": "Résultats",
        "custom": "Équation personnalisée y = f(x)",
        "csv": "Télécharger CSV",
        "pdf": "Créer rapport PDF",
        "speed": "Vitesse",
        "timeline": "Progression",
        "analysis": "Analyse scientifique automatique",
    },
    "en": {
        "title": "Virtual Physics Laboratory",
        "subtitle": "Explore. Simulate. Discover.",
        "select": "Choose an experiment",
        "params": "Parameters",
        "start": "Run simulation",
        "reset": "Reset",
        "plot": "Graph",
        "table": "Values table",
        "export": "Export",
        "results": "Results",
        "custom": "Custom equation y = f(x)",
        "csv": "Download CSV",
        "pdf": "Create PDF report",
        "speed": "Speed",
        "timeline": "Progress",
        "analysis": "Automatic scientific analysis",
    },
}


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


with st.sidebar:
    st.markdown("## 🔬 **VPLab**")
    st.caption("Virtual Physics Laboratory")
    language = st.radio("Language / Langue", ["FR", "EN"], horizontal=True)
    lang = language.lower()
    tr = texts[lang]
    st.markdown("---")
    st.subheader(tr["select"])
    experiment_by_key = {experiment.key: experiment for experiment in EXPERIMENTS}
    selected_key = st.selectbox(
        tr["select"],
        [experiment.key for experiment in EXPERIMENTS],
        format_func=lambda key: (
            f"{experiment_by_key[key].icon}  "
            f"{experiment_by_key[key].category_fr if lang == 'fr' else experiment_by_key[key].category_en}"
            f" · {experiment_by_key[key].name_fr if lang == 'fr' else experiment_by_key[key].name_en}"
        ),
        label_visibility="collapsed",
    )
    experiment = experiment_by_key[selected_key]
    st.markdown("---")
    st.subheader(tr["params"])
    params = {}
    if experiment.key == "custom":
        params["formula"] = st.text_input(tr["custom"], "exp(-0.2*x)*cos(3*x)")
    for parameter in experiment.parameters:
        label = parameter.label_fr if lang == "fr" else parameter.label_en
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

st.markdown(
    f'<div class="vplab-hero"><h1>🔬 {tr["title"]}</h1>'
    f'<p>{tr["subtitle"]} &nbsp;·&nbsp; {experiment.icon} '
    f'{experiment.name_fr if lang == "fr" else experiment.name_en}</p></div>',
    unsafe_allow_html=True,
)

with st.expander("🤖 AI Physics Assistant · Assistant de physique", expanded=False):
    st.caption(
        "Text help works locally. Optional voice transcription, spoken replies, and "
        "AI chat use OPENAI_API_KEY from the environment or .streamlit/secrets.toml."
        if lang == "en"
        else
        "L'assistance écrite fonctionne localement. La voix et les réponses IA utilisent "
        "OPENAI_API_KEY depuis l'environnement ou .streamlit/secrets.toml."
    )
    assistant_key = configured_api_key()
    history_key = f"vplab_chat_{selected_key}_{lang}"
    history = st.session_state.setdefault(history_key, [])
    voice_reply_key = f"vplab_voice_reply_{selected_key}"
    if st.session_state.get(voice_reply_key):
        st.audio(st.session_state[voice_reply_key], format="audio/mp3")
    for message in history:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    model_col, experiment_col, results_col = st.columns(3)
    response_type = None
    if model_col.button(
        "Explain the Model", key=f"assistant_model_{selected_key}_{lang}"
    ):
        response_type = "model"
    elif experiment_col.button(
        "Explain the Experiment", key=f"assistant_experiment_{selected_key}_{lang}"
    ):
        response_type = "experiment"
    elif results_col.button(
        "Interpret the Results", key=f"assistant_results_{selected_key}_{lang}"
    ):
        response_type = "results"

    with st.form(f"assistant_form_{selected_key}_{lang}", clear_on_submit=True):
        question = st.text_input(
            "Ask about configuring or running this experiment"
            if lang == "en"
            else "Question sur le réglage ou la simulation"
        )
        submitted = st.form_submit_button("Ask / Demander", type="primary")
    if response_type or (submitted and question.strip()):
        prompt = {
            "model": "Explain the Model",
            "experiment": "Explain the Experiment",
            "results": "Interpret the Results",
        }.get(response_type, question.strip())
        history.append({"role": "user", "content": prompt})
        try:
            current_result = experiment.simulate(params)
            experiment_name = (
                experiment.name_en if lang == "en" else experiment.name_fr
            )
            description = (
                experiment.description_en if lang == "en"
                else experiment.description_fr
            )
            if (
                assistant_key
                and response_type is None
                and not is_explanation_request(prompt)
            ):
                reply = answer_with_api(
                    prompt,
                    experiment_name,
                    current_result.equation,
                    params,
                    assistant_key,
                )
            else:
                reply = local_answer(
                    prompt,
                    experiment_name,
                    current_result.equation,
                    params,
                    lang,
                    description,
                    current_result,
                    response_type,
                )
            history.append({"role": "assistant", "content": reply})
        except (RuntimeError, ValueError, KeyError) as error:
            st.error(f"Assistant request failed: {error}")
        st.rerun()

    if hasattr(st, "audio_input"):
        recorded_audio = st.audio_input(
            "Record a question" if lang == "en" else "Enregistrer une question",
            key=f"vplab_audio_{selected_key}_{lang}",
        )
        if recorded_audio and st.button(
            "Transcribe and ask" if lang == "en" else "Transcrire et demander",
            key=f"vplab_audio_submit_{selected_key}_{lang}",
        ):
            if not assistant_key:
                st.warning(
                    "Set OPENAI_API_KEY to enable voice transcription."
                    if lang == "en"
                    else "Définissez OPENAI_API_KEY pour activer la transcription vocale."
                )
            else:
                try:
                    transcript = transcribe_audio(
                        recorded_audio.getvalue(), "question.wav", assistant_key
                    )
                    history.append({"role": "user", "content": transcript})
                    reply = answer_with_api(
                        transcript,
                        experiment.name_en if lang == "en" else experiment.name_fr,
                        (
                            st.session_state["vplab_result"].equation
                            if st.session_state.get("vplab_experiment_key") == selected_key
                            else ""
                        ),
                        params,
                        assistant_key,
                    )
                    history.append({"role": "assistant", "content": reply})
                    st.session_state[voice_reply_key] = synthesize_speech(
                        reply, assistant_key
                    )
                    st.rerun()
                except (RuntimeError, ValueError, KeyError) as error:
                    st.error(f"Voice assistant request failed: {error}")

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
    except (ValueError, RuntimeError, FloatingPointError, TypeError) as error:
        st.error(f"Simulation failed: {error}")

result = st.session_state.get("vplab_result")
if st.session_state.get("vplab_experiment_key") != selected_key:
    result = None
if result is not None:
    x = np.asarray(result.x, dtype=float)
    y = np.asarray(result.y, dtype=float)
    df = pd.DataFrame({"x": x, "y": y})
    for name, values in result.series.items():
        values = np.asarray(values)
        if values.size == x.size:
            df[name] = values

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Points" if lang == "en" else "Points", len(x))
    c2.metric("Maximum" if lang == "en" else "Maximum", f"{np.nanmax(y):.5g}")
    c3.metric("Minimum" if lang == "en" else "Minimum", f"{np.nanmin(y):.5g}")
    c4.metric("Mean" if lang == "en" else "Moyenne", f"{np.nanmean(y):.5g}")

    st.subheader(tr["analysis"])
    try:
        st.markdown(analyze_result(result, lang))
    except ValueError as error:
        st.warning(f"Analysis unavailable: {error}")

    main = go.Figure()
    main.add_trace(
        go.Scatter(
            x=x, y=y, mode="lines", name=result.title,
            line=dict(color="#2563eb", width=3),
            fill="tozeroy", fillcolor="rgba(37,99,235,0.08)",
        )
    )
    main.update_layout(
        template="plotly_white", height=470,
        title=result.title, xaxis_title=result.x_label, yaxis_title=result.y_label,
        margin=dict(l=20, r=20, t=60, b=20), legend=dict(orientation="h"),
        colorway=["#2563eb", "#f97316", "#10b981", "#8b5cf6", "#ec4899", "#0891b2"],
        hovermode="x unified",
    )

    plot_col, equation_col = st.columns([2.2, 1])
    with plot_col:
        st.subheader(tr["plot"])
        st.plotly_chart(main, width="stretch")
    with equation_col:
        st.subheader("Modèle" if lang == "fr" else "Model")
        st.latex(
            result.equation.replace(" ", "\\ ").replace("×", "*").replace("²", "^2")
            if "\\" in result.equation or "^" in result.equation
            else result.equation
        )
        st.info(result.notes)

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
                    x=x, y=y, mode="lines", name="Trajectory",
                    line=dict(color="#2563eb", width=3),
                ),
                go.Scatter(
                    x=[x[index]], y=[y[index]], mode="markers", name="Object",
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
                        "label": "Play",
                        "method": "animate",
                        "args": [None, {
                            "frame": {"duration": max(20, int(50 / simulation_speed)),
                                      "redraw": True},
                            "fromcurrent": True,
                        }],
                    },
                    {
                        "label": "Pause",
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
            title="Interactive simulation", xaxis_title=result.x_label,
            yaxis_title=result.y_label, hovermode="closest",
            margin=dict(l=20, r=20, t=70, b=20),
        )
        st.plotly_chart(animation, width="stretch")
        st.caption(
            "Use Play/Pause on the animation or the timeline slider."
            if lang == "en"
            else "Utilisez les commandes Play/Pause ou le curseur temporel."
        )

    if result.series:
        chart = go.Figure()
        colors = []
        for i, (name, values) in enumerate(result.series.items()):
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
            xaxis_title=result.x_label,
            title="Related physical quantities",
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

    st.subheader(tr["export"])
    csv_bytes = df.to_csv(index=False).encode("utf-8-sig")
    left, right = st.columns(2)
    with left:
        st.download_button(tr["csv"], csv_bytes, "vplab_results.csv", "text/csv")
    with right:
        buffer = io.BytesIO()
        pdf = canvas.Canvas(buffer, pagesize=A4)
        pdf.setTitle("VPLab Report")
        pdf.drawString(50, 800, "VPLab – Virtual Physics Laboratory")
        pdf.drawString(50, 780, result.title)
        pdf.drawString(50, 760, result.equation)
        pdf.drawString(
            50, 740,
            f"Points: {len(x)}  Min: {np.nanmin(y):.5g}  Max: {np.nanmax(y):.5g}",
        )
        pdf.setFont("Helvetica", 9)
        y_pos = 710
        for row in df.head(40).itertuples(index=False):
            pdf.drawString(50, y_pos, " | ".join(f"{value:.5g}" for value in row))
            y_pos -= 14
            if y_pos < 50:
                break
        pdf.save()
        st.download_button(
            tr["pdf"], buffer.getvalue(), "vplab_report.pdf", "application/pdf"
        )
else:
    description = experiment.description_fr if lang == "fr" else experiment.description_en
    st.info(description)
