import random

import numpy as np

from utils.localization import (
    experiment_name,
    localize_result,
    parameter_label,
    ui_texts,
)


DISTRACTOR_EQUATIONS = (
    "F = m a",
    "V = R I",
    "PV = nRT",
    "F = -k x",
    "N(t) = N₀ e⁻λᵗ",
    "y(t) = y₀ eᵏᵗ",
)

DIFFICULTY_EXPERIMENT_COUNTS = {
    "easy": 3,
    "medium": 4,
    "advanced": 5,
}

NUMERIC_STATISTICS = {
    "easy": "final",
    "medium": "maximum",
    "advanced": "mean",
}

DIFFICULTY_TEXT = {
    "fr": {"easy": "facile", "medium": "moyen", "advanced": "avancé"},
    "en": {"easy": "easy", "medium": "medium", "advanced": "advanced"},
    "ar": {"easy": "سهل", "medium": "متوسط", "advanced": "متقدم"},
}


def _finite_y(result):
    values = np.asarray(result.y, dtype=float)
    values = values[np.isfinite(values)]
    if not values.size:
        raise ValueError("The simulation has no finite values for a quiz question.")
    return values


def _expected_value(result, statistic):
    values = _finite_y(result)
    if statistic == "final":
        original = np.asarray(result.y, dtype=float)
        finite = original[np.isfinite(original)]
        return float(finite[-1])
    if statistic == "maximum":
        return float(np.max(values))
    if statistic == "mean":
        return float(np.mean(values))
    raise ValueError(f"Unknown quiz statistic: {statistic}")


def _equation_choices(experiment, result, seed):
    correct = result.equation.strip()
    choices = [correct]
    choices.extend(
        equation for equation in DISTRACTOR_EQUATIONS
        if equation.strip().casefold() != correct.casefold()
    )
    random.Random(seed).shuffle(choices)
    return choices[:4]


def make_experiment_questions(
    experiment, result, language, difficulty="easy", parameters=None
):
    text = ui_texts(language)
    shown_result = localize_result(result, experiment, language)
    name = experiment_name(experiment, language)
    parameter_values = parameters or {}
    localized_parameters = {
        parameter_label(parameter, language, experiment.key): parameter_values[
            parameter.key
        ]
        for parameter in experiment.parameters
        if parameter.key in parameter_values
    }
    if "formula" in parameter_values:
        localized_parameters[text["custom"]] = parameter_values["formula"]
    statistic = NUMERIC_STATISTICS.get(difficulty, "final")
    stat_names = {
        "final": {
            "en": "final value",
            "fr": "valeur finale",
            "ar": "القيمة النهائية",
        },
        "maximum": {
            "en": "maximum value",
            "fr": "valeur maximale",
            "ar": "القيمة العظمى",
        },
        "mean": {
            "en": "mean value",
            "fr": "valeur moyenne",
            "ar": "القيمة المتوسطة",
        },
    }
    return [
        {
            "id": "model",
            "kind": "multiple_choice",
            "prompt": (
                f"{text['question_mc']} ({name})"
                if language == "en"
                else f"{text['question_mc']} ({name})"
            ),
            "choices": _equation_choices(
                experiment, result, f"{experiment.key}:{difficulty}"
            ),
            "expected": result.equation.strip(),
            "equation": result.equation,
            "parameters": localized_parameters,
            "experiment_name": name,
            "quantity": shown_result.y_label,
        },
        {
            "id": f"numeric_{statistic}",
            "kind": "numeric",
            "prompt": (
                f"{text['question_numeric'].format(quantity=shown_result.y_label)} "
                f"({stat_names[statistic][language]})"
            ),
            "expected": _expected_value(result, statistic),
            "equation": result.equation,
            "parameters": localized_parameters,
            "experiment_name": name,
            "quantity": shown_result.y_label,
            "statistic": statistic,
        },
    ]


def make_challenge(experiments, difficulty, language):
    if difficulty not in DIFFICULTY_EXPERIMENT_COUNTS:
        raise ValueError("Choose Easy, Medium, or Advanced difficulty.")
    eligible = [experiment for experiment in experiments if experiment.key != "custom"]
    count = DIFFICULTY_EXPERIMENT_COUNTS[difficulty]
    selected = random.sample(eligible, min(count, len(eligible)))
    questions = []
    for experiment in selected:
        params = {
            parameter.key: parameter.default
            for parameter in experiment.parameters
        }
        result = experiment.simulate(params)
        for question in make_experiment_questions(
            experiment, result, language, difficulty, params
        ):
            question["id"] = f"{experiment.key}_{question['id']}"
            question["experiment_key"] = experiment.key
            questions.append(question)
    return questions


def check_answer(question, answer):
    if question["kind"] == "multiple_choice":
        return str(answer).strip() == question["expected"]
    try:
        numeric_answer = float(answer)
    except (TypeError, ValueError):
        return False
    expected = float(question["expected"])
    if not np.isfinite(numeric_answer):
        return False
    tolerance = max(abs(expected) * 0.01, 1e-6)
    return abs(numeric_answer - expected) <= tolerance


def explain_answer(question, is_correct, language):
    expected = question["expected"]
    equation = question["equation"]
    params = question.get("parameters", {})
    text = ui_texts(language)
    if question["kind"] == "multiple_choice":
        if language == "fr":
            prefix = "Correct." if is_correct else "Pas tout à fait."
            detail = (
                f" Le modèle de {question.get('experiment_name', 'cette expérience')} "
                f"utilise **{equation}**. Cette équation relie les grandeurs physiques "
                "et les paramètres indiqués; les autres choix correspondent à d'autres lois."
            )
        elif language == "ar":
            prefix = "إجابة صحيحة." if is_correct else "ليست هذه الإجابة."
            detail = (
                f" يستخدم نموذج {question.get('experiment_name', 'هذه التجربة')} "
                f"المعادلة **{equation}**. تربط المعادلة الكميات الفيزيائية ومعلمات الإدخال؛ "
                "أما الخيارات الأخرى فتمثل قوانين مختلفة."
            )
        else:
            prefix = "Correct." if is_correct else "Not quite."
            detail = (
                f" The model for {question.get('experiment_name', 'this experiment')} "
                f"uses **{equation}**. It relates the physical quantities and input "
                "parameters; the other choices represent different laws."
            )
        return prefix + detail

    formatted = f"{float(expected):.6g}"
    if language == "fr":
        prefix = "Correct." if is_correct else "Réponse incorrecte."
        parameter_text = ", ".join(f"{key} = {value}" for key, value in params.items())
        return (
            f"{prefix} La valeur calculée est **{formatted}**. Elle provient de la "
            f"simulation de {question.get('experiment_name', 'cette expérience')} selon "
            f"**{equation}**, avec les paramètres actuels ({parameter_text}). "
            "Une tolérance de 1 % tient compte de l'arrondi."
        )
    if language == "ar":
        prefix = "إجابة صحيحة." if is_correct else "إجابة غير صحيحة."
        parameter_text = "، ".join(f"{key} = {value}" for key, value in params.items())
        return (
            f"{prefix} القيمة المحسوبة هي **{formatted}**. نتجت من محاكاة "
            f"{question.get('experiment_name', 'هذه التجربة')} باستخدام **{equation}** "
            f"ومعلمات الإدخال الحالية ({parameter_text}). سُمح بهامش 1٪ للتقريب."
        )
    prefix = "Correct." if is_correct else "Incorrect."
    parameter_text = ", ".join(f"{key} = {value}" for key, value in params.items())
    return (
        f"{prefix} The calculated value is **{formatted}**. It comes from simulating "
        f"{question.get('experiment_name', 'this experiment')} with **{equation}** and "
        f"the current inputs ({parameter_text}). A 1% tolerance allows for rounding."
    )


def grade_questions(questions, answers, language="en"):
    results = []
    for question in questions:
        correct = check_answer(question, answers.get(question["id"]))
        results.append({
            "correct": correct,
            "explanation": explain_answer(question, correct, language),
        })
    return sum(item["correct"] for item in results), results
