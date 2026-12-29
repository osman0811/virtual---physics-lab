import numpy as np


def analyze_result(result, lang="en"):
    """Build a compact, data-derived scientific interpretation of a simulation."""
    x = np.asarray(result.x, dtype=float)
    y = np.asarray(result.y, dtype=float)
    finite = np.isfinite(x) & np.isfinite(y)
    x, y = x[finite], y[finite]
    if not y.size:
        raise ValueError("Simulation has no finite samples to analyze.")

    peak_index = int(np.argmax(np.abs(y)))
    changes = np.diff(y)
    tolerance = max(float(np.ptp(y)) * 1e-5, 1e-12)
    positive = np.count_nonzero(changes > tolerance)
    negative = np.count_nonzero(changes < -tolerance)
    turns = np.count_nonzero(
        (changes[1:] > tolerance) != (changes[:-1] > tolerance)
    ) if changes.size > 1 else 0
    oscillatory = turns >= 3

    if lang == "ar":
        if oscillatory:
            behavior = "تتغير الكمية المرسومة بصورة اهتزازية خلال فترة المحاكاة."
        elif positive and not negative:
            behavior = "تزداد الكمية خلال فترة المحاكاة."
        elif negative and not positive:
            behavior = "تتناقص الكمية خلال فترة المحاكاة."
        elif not positive and not negative:
            behavior = "تبقى الكمية ثابتة خلال فترة المحاكاة."
        else:
            behavior = "تتغير الكمية بصورة غير رتيبة."
        lines = [
            f"**السلوك:** {behavior}",
            f"**معادلة النموذج:** {result.equation or 'غير محددة'}",
            (f"**النتائج العددية:** القيمة الصغرى {np.min(y):.5g}، العظمى "
             f"{np.max(y):.5g}، المتوسط {np.mean(y):.5g}؛ والقيمة النهائية {y[-1]:.5g}."),
            (f"**قراءة الرسم:** أكبر قيمة مطلقة هي {abs(y[peak_index]):.5g} "
             f"عند {result.x_label} = {x[peak_index]:.5g}."),
        ]
        related = []
        for name, values in result.series.items():
            values = np.asarray(values, dtype=float)
            values = values[np.isfinite(values)]
            if values.size and values.size == np.asarray(result.x).size:
                related.append(
                    f"{name}: من {np.min(values):.5g} إلى {np.max(values):.5g}"
                )
        if related:
            lines.append("**الكميات المرتبطة:** " + "؛ ".join(related))
        lines.append(
            "**الخلاصة العلمية:** تتوافق النتائج نوعياً مع النموذج؛ "
            "وتحدد قيم المعلمات مقدار النتائج وشكل المنحنيات."
        )
        return "\n\n".join(lines)

    if lang == "fr":
        if oscillatory:
            behavior = "La grandeur varie de façon oscillatoire sur l'intervalle simulé."
        elif positive and not negative:
            behavior = "La grandeur augmente sur l'intervalle simulé."
        elif negative and not positive:
            behavior = "La grandeur diminue sur l'intervalle simulé."
        elif not positive and not negative:
            behavior = "La grandeur reste constante sur l'intervalle simulé."
        else:
            behavior = "La grandeur évolue de manière non monotone."
        lines = [
            f"**Comportement :** {behavior}",
            f"**Équation du modèle :** {result.equation or 'non spécifiée'}",
            (f"**Résultats numériques :** minimum {np.min(y):.5g}, maximum "
             f"{np.max(y):.5g}, moyenne {np.mean(y):.5g}; valeur finale {y[-1]:.5g}."),
            (f"**Lecture du graphique :** l'amplitude maximale en valeur absolue "
             f"est {abs(y[peak_index]):.5g} pour x = {x[peak_index]:.5g}."),
        ]
        if result.series:
            related = []
            for name, values in result.series.items():
                values = np.asarray(values, dtype=float)
                values = values[np.isfinite(values)]
                if values.size and values.size == np.asarray(result.x).size:
                    related.append(
                        f"{name}: {np.min(values):.5g} à {np.max(values):.5g}"
                    )
            if related:
                lines.append("**Grandeurs complémentaires :** " + "; ".join(related))
        conclusion = (
            "Les résultats suivent qualitativement le modèle affiché; les valeurs "
            "et la forme des courbes dépendent des paramètres choisis."
        )
        lines.append(f"**Conclusion scientifique :** {conclusion}")
        return "\n\n".join(lines)

    if oscillatory:
        behavior = "The plotted quantity varies periodically or oscillates over the simulated interval."
    elif positive and not negative:
        behavior = "The plotted quantity increases over the simulated interval."
    elif negative and not positive:
        behavior = "The plotted quantity decreases over the simulated interval."
    elif not positive and not negative:
        behavior = "The plotted quantity remains constant over the simulated interval."
    else:
        behavior = "The plotted quantity changes non-monotonically."
    lines = [
        f"**Behavior:** {behavior}",
        f"**Model equation:** {result.equation or 'not specified'}",
        (f"**Numerical results:** minimum {np.min(y):.5g}, maximum "
         f"{np.max(y):.5g}, mean {np.mean(y):.5g}; final value {y[-1]:.5g}."),
        (f"**Graph interpretation:** the largest absolute plotted value is "
         f"{abs(y[peak_index]):.5g} at x = {x[peak_index]:.5g}."),
    ]
    complementary = []
    for name, values in result.series.items():
        values = np.asarray(values, dtype=float)
        values = values[np.isfinite(values)]
        if values.size and values.size == np.asarray(result.x).size:
            complementary.append(f"{name}: {np.min(values):.5g} to {np.max(values):.5g}")
    if complementary:
        lines.append("**Related quantities:** " + "; ".join(complementary))
    lines.append(
        "**Scientific conclusion:** The results are qualitatively consistent with "
        "the displayed model; parameter choices determine the numerical values and curve shapes."
    )
    return "\n\n".join(lines)
