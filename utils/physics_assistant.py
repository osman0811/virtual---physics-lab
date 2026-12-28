import json
import re
import urllib.error
import urllib.request
import uuid

import numpy as np


API_URL = "https://api.openai.com/v1"
EXPLANATION_TERMS = (
    "explain", "describe", "overview", "summary", "summarize",
    "ملخص", "اشرح", "لخص",
)


def is_explanation_request(question):
    lowered = question.casefold()
    return any(
        re.search(rf"(?<!\w){re.escape(term)}(?!\w)", lowered)
        for term in EXPLANATION_TERMS
    )


def _request(url, api_key, body, content_type="application/json"):
    request = urllib.request.Request(
        url,
        data=body,
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": content_type},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        raise RuntimeError(
            f"Physics assistant service returned HTTP {error.code}."
        ) from None
    except urllib.error.URLError as error:
        raise RuntimeError("Could not reach the physics assistant service.") from error


def answer_with_api(question, experiment_name, equation, parameters, api_key):
    context = (
        f"Experiment: {experiment_name}\nModel: {equation}\n"
        f"Current parameters: {json.dumps(parameters, ensure_ascii=False)}"
    )
    payload = {
        "model": "gpt-4o-mini",
        "messages": [
            {
                "role": "system",
                "content": (
                    "You are a careful physics-lab tutor. Help configure and interpret "
                    "simulations using the supplied experiment context. Explain relevant "
                    "equations and units, state assumptions, and never claim to have run a "
                    "simulation unless results are supplied."
                ),
            },
            {"role": "user", "content": f"{context}\n\nQuestion: {question}"},
        ],
        "temperature": 0.3,
    }
    data = _request(
        f"{API_URL}/chat/completions",
        api_key,
        json.dumps(payload).encode("utf-8"),
    )
    response = json.loads(data)
    return response["choices"][0]["message"]["content"].strip()


def local_answer(
    question,
    experiment_name,
    equation,
    parameters,
    lang="en",
    description="",
    result=None,
    response_type=None,
):
    """Generate concise, experiment-aware teaching responses offline."""
    lowered = question.casefold()
    is_french = lang == "fr"
    if response_type is None:
        if any(
            word in lowered
            for word in ("model", "equation", "assumption", "modèle", "équation")
        ):
            response_type = "model"
        elif any(
            word in lowered
            for word in ("result", "résultat", "resultat", "interpret", "graph")
        ):
            response_type = "results"
        elif is_explanation_request(question):
            response_type = "experiment"
        else:
            response_type = "guidance"

    formatted_parameters = ", ".join(
        f"{name} = {value}" for name, value in parameters.items()
    ) or ("non spécifiés" if is_french else "not specified")
    model_equation = equation or (
        "non spécifiée" if is_french else "not specified"
    )
    is_ideal_gas = any(
        name in experiment_name.casefold()
        for name in ("ideal gas", "gaz parfait")
    )

    if response_type == "model":
        if is_ideal_gas and is_french:
            guidance = (
                "**Modèle :** PV = nRT; à n et T constants, P = nRT/V et PV reste "
                "constant (loi de Boyle). Hypothèses : gaz idéal, transformation "
                "isotherme et quantité de matière fixe; volume moléculaire et interactions "
                "négligés."
            )
        elif is_ideal_gas:
            guidance = (
                "**Model:** PV = nRT; at fixed n and T, P = nRT/V and PV remains "
                "constant (Boyle's law). Assumptions: ideal gas, isothermal process, "
                "fixed amount of gas, and negligible molecular volume and interactions."
            )
        elif is_french:
            guidance = (
                f"**Modèle :** {model_equation}. Les paramètres saisis sont maintenus "
                "constants pendant le calcul; les effets absents de l'équation sont négligés."
            )
        else:
            guidance = (
                f"**Model:** {model_equation}. Entered parameters are held fixed during "
                "the calculation; effects not represented in the equation are neglected."
            )
    elif response_type == "experiment":
        purpose = description or (
            "Étudier les relations physiques décrites par le modèle."
            if is_french else "Study the physical relationships represented by the model."
        )
        if is_french:
            guidance = (
                f"**But :** {purpose} **Principe :** les grandeurs sont reliées par "
                f"{model_equation}; modifiez les paramètres pour observer cette relation."
            )
        else:
            guidance = (
                f"**Purpose:** {purpose} **Principle:** the quantities are related by "
                f"{model_equation}; vary the inputs to observe that relationship."
            )
    elif response_type == "results":
        if result is None:
            guidance = (
                "Lancez la simulation pour obtenir les valeurs calculées."
                if is_french else "Run the simulation to obtain calculated values."
            )
        else:
            x = np.asarray(result.x, dtype=float)
            y = np.asarray(result.y, dtype=float)
            finite = np.isfinite(x) & np.isfinite(y)
            x, y = x[finite], y[finite]
            if not y.size:
                guidance = (
                    "La simulation ne contient aucune valeur finie à interpréter."
                    if is_french else "The simulation has no finite values to interpret."
                )
            else:
                tolerance = max(float(np.ptp(y)) * 1e-5, 1e-12)
                delta = float(y[-1] - y[0])
                if abs(delta) <= tolerance:
                    trend = (
                        "reste presque constante"
                        if is_french else "is nearly constant"
                    )
                elif delta > 0:
                    trend = "augmente" if is_french else "increases"
                else:
                    trend = "diminue" if is_french else "decreases"
                if is_french:
                    guidance = (
                        f"Pour **{result.y_label}**, la valeur {trend} sur l'intervalle "
                        f"{x[0]:.5g}–{x[-1]:.5g} : {y[0]:.5g} → {y[-1]:.5g} "
                        f"(minimum {np.min(y):.5g}, maximum {np.max(y):.5g})."
                    )
                else:
                    guidance = (
                        f"**{result.y_label}** {trend} over {result.x_label} "
                        f"{x[0]:.5g}–{x[-1]:.5g}: {y[0]:.5g} → {y[-1]:.5g} "
                        f"(minimum {np.min(y):.5g}, maximum {np.max(y):.5g})."
                    )
                for name, values in result.series.items():
                    values = np.asarray(values, dtype=float)
                    values = values[np.isfinite(values)]
                    if values.size:
                        if is_french:
                            guidance += (
                                f" **{name} :** moyenne {np.mean(values):.5g} "
                                f"(de {np.min(values):.5g} à {np.max(values):.5g})."
                            )
                        else:
                            guidance += (
                                f" **{name}:** mean {np.mean(values):.5g} "
                                f"({np.min(values):.5g} to {np.max(values):.5g})."
                            )
                        break
    elif is_french:
        guidance = (
            "Changez un seul paramètre à la fois, puis comparez les courbes et les unités "
            "pour isoler son effet."
        )
    else:
        guidance = (
            "Change one parameter at a time, then compare the curves and units to isolate "
            "its effect."
        )

    if is_french:
        return (
            f"**{experiment_name}**\n\n{guidance}\n\n"
            f"Paramètres actuels : {formatted_parameters}"
        )
    return (
        f"**{experiment_name}**\n\n{guidance}\n\n"
        f"Current parameters: {formatted_parameters}"
    )


def transcribe_audio(audio_bytes, filename, api_key):
    boundary = f"----VPLab{uuid.uuid4().hex}"
    parts = [
        f"--{boundary}\r\n".encode(),
        f'Content-Disposition: form-data; name="model"\r\n\r\nwhisper-1\r\n'.encode(),
        f"--{boundary}\r\n".encode(),
        (
            f'Content-Disposition: form-data; name="file"; filename="{filename}"\r\n'
            "Content-Type: audio/wav\r\n\r\n"
        ).encode(),
        audio_bytes,
        f"\r\n--{boundary}--\r\n".encode(),
    ]
    response = _request(
        f"{API_URL}/audio/transcriptions",
        api_key,
        b"".join(parts),
        f"multipart/form-data; boundary={boundary}",
    )
    return json.loads(response)["text"].strip()


def synthesize_speech(text, api_key):
    payload = {
        "model": "tts-1",
        "voice": "alloy",
        "input": text[:4000],
        "response_format": "mp3",
    }
    return _request(
        f"{API_URL}/audio/speech",
        api_key,
        json.dumps(payload).encode("utf-8"),
    )
