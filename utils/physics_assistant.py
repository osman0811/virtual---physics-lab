import json
import urllib.error
import urllib.request
import uuid


API_URL = "https://api.openai.com/v1"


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


def local_answer(question, experiment_name, equation, parameters, lang="en"):
    """Give useful experiment-aware guidance without requiring network access or a key."""
    lowered = question.casefold()
    if lang == "fr":
        if any(word in lowered for word in ("param", "config", "régl", "regl")):
            guidance = (
                "Changez un seul paramètre à la fois pour isoler son effet. "
                "Commencez par les valeurs par défaut, lancez la simulation, puis "
                "comparez les courbes et unités après chaque modification."
            )
        elif any(word in lowered for word in ("équation", "equation", "loi", "modèle", "modele")):
            guidance = f"Le modèle de cette expérience est **{equation or 'non spécifié'}**."
        elif any(word in lowered for word in ("graph", "courbe", "résultat", "resultat")):
            guidance = (
                "Lancez la simulation pour afficher les métriques, les courbes et "
                "l'analyse scientifique calculée à partir des données."
            )
        else:
            guidance = (
                "Précisez la grandeur que vous voulez étudier et l'effet à observer. "
                "Je peux suggérer un réglage, expliquer le modèle ou aider à interpréter "
                "les résultats."
            )
        return (
            f"**{experiment_name}**\n\n{guidance}\n\n"
            f"Paramètres actuels : {json.dumps(parameters, ensure_ascii=False)}"
        )

    if any(word in lowered for word in ("parameter", "configure", "setting", "change")):
        guidance = (
            "Change one parameter at a time to isolate its effect. Start from the "
            "defaults, run the simulation, and compare the resulting curves and units."
        )
    elif any(word in lowered for word in ("equation", "model", "law")):
        guidance = f"The model for this experiment is **{equation or 'not specified'}**."
    elif any(word in lowered for word in ("graph", "plot", "result", "interpret")):
        guidance = (
            "Run the simulation to see its metrics, plots, and data-derived scientific "
            "analysis. Compare the trends with the model equation."
        )
    else:
        guidance = (
            "Tell me which quantity you want to investigate and what effect you expect. "
            "I can suggest a parameter change, explain the model, or help interpret results."
        )
    return (
        f"**{experiment_name}**\n\n{guidance}\n\n"
        f"Current parameters: {json.dumps(parameters, ensure_ascii=False)}"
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
