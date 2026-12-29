import numpy as np


def compare_experiment(experiment, parameters, parameter_key, modified_value):
    parameter = next(
        (item for item in experiment.parameters if item.key == parameter_key),
        None,
    )
    if parameter is None:
        raise ValueError("Choose a parameter belonging to this experiment.")
    if parameter.minimum is None or parameter.maximum is None:
        raise ValueError("This parameter does not have a supported comparison range.")
    try:
        value = float(modified_value)
    except (TypeError, ValueError):
        raise ValueError("Enter a numeric comparison value.") from None
    if not np.isfinite(value):
        raise ValueError("Comparison values must be finite.")
    if not parameter.minimum <= value <= parameter.maximum:
        raise ValueError(
            f"Choose a value from {parameter.minimum} to {parameter.maximum}."
        )
    original_parameters = dict(parameters)
    if parameter_key not in original_parameters:
        raise ValueError("The original parameter value is missing.")
    if float(original_parameters[parameter_key]) == value:
        raise ValueError("Choose a value different from the original parameter.")

    modified_parameters = dict(original_parameters)
    modified_parameters[parameter_key] = value
    original_result = experiment.simulate(original_parameters)
    modified_result = experiment.simulate(modified_parameters)
    return {
        "parameter_key": parameter_key,
        "original_value": original_parameters[parameter_key],
        "modified_value": value,
        "original_parameters": original_parameters,
        "modified_parameters": modified_parameters,
        "original_result": original_result,
        "modified_result": modified_result,
    }


def explain_comparison(comparison, parameter_label, language="en"):
    original = np.asarray(comparison["original_result"].y, dtype=float)
    modified = np.asarray(comparison["modified_result"].y, dtype=float)
    original = original[np.isfinite(original)]
    modified = modified[np.isfinite(modified)]
    if not original.size or not modified.size:
        raise ValueError("Both simulations need finite values to compare.")
    original_final = float(original[-1])
    modified_final = float(modified[-1])
    difference = modified_final - original_final
    equation = comparison["original_result"].equation or "not specified"
    if language == "fr":
        return (
            f"Seul **{parameter_label}** change : "
            f"{comparison['original_value']} → {comparison['modified_value']}. "
            f"La valeur finale passe de **{original_final:.5g}** à "
            f"**{modified_final:.5g}** (variation **{difference:+.5g}**). "
            f"Le modèle **{equation}** relie les entrées aux grandeurs simulées; "
            "la comparaison des courbes montre la réponse du modèle à cette variation."
        )
    if language == "ar":
        return (
            f"تغيّرت المعلمة **{parameter_label}** وحدها: "
            f"{comparison['original_value']} ← {comparison['modified_value']}. "
            f"انتقلت القيمة النهائية من **{original_final:.5g}** إلى "
            f"**{modified_final:.5g}** (التغير **{difference:+.5g}**). "
            f"يربط النموذج **{equation}** المدخلات بالكميات المحاكاة؛ "
            "وتوضح مقارنة المنحنيين استجابة النموذج لهذا التغيير."
        )
    return (
        f"Only **{parameter_label}** changed: "
        f"{comparison['original_value']} → {comparison['modified_value']}. "
        f"The final value changes from **{original_final:.5g}** to "
        f"**{modified_final:.5g}** (change **{difference:+.5g}**). "
        f"The model **{equation}** relates the inputs to the simulated quantities; "
        "the two curves show the model's response to this one change."
    )
