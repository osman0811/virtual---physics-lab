import numpy as np

from experiments.registry import EXPERIMENTS, REGISTRY
from utils.safe_expression import evaluate_expression


def test_registry_contains_all_experiments():
    assert len(EXPERIMENTS) == 27
    assert len(REGISTRY) == 27


def test_free_fall_changes_with_gravity():
    exp = REGISTRY["free_fall"]
    low = exp.simulate({"g": 1.62, "height": 20, "velocity": 0, "duration": 3})
    earth = exp.simulate({"g": 9.81, "height": 20, "velocity": 0, "duration": 3})
    assert np.nanmax(low.y) >= np.nanmax(earth.y)


def test_pendulum_produces_finite_result():
    exp = REGISTRY["pendulum"]
    result = exp.simulate({
        "duration": 5, "g": 9.81, "length": 1, "mass": 1,
        "angle": 20, "omega": 0,
    })
    assert np.all(np.isfinite(result.y))


def test_custom_expression_parser_allows_safe_functions():
    x = np.linspace(-2, 2, 20)
    y = evaluate_expression("exp(-0.2*x)*cos(3*x)", x)
    assert y.shape == x.shape
    assert np.all(np.isfinite(y))


def test_custom_expression_rejects_unknown_names():
    import pytest
    with pytest.raises(ValueError):
        evaluate_expression("__import__('os')", np.array([1.0]))


def test_new_experiments_return_finite_simulations():
    for key in (
        "atwood", "coupled_oscillators", "interference", "refraction",
        "coulomb", "magnetic_particle", "ideal_gas",
    ):
        params = {
            parameter.key: parameter.default
            for parameter in REGISTRY[key].parameters
        }
        result = REGISTRY[key].simulate(params)
        assert result.x.size == result.y.size
        assert np.all(np.isfinite(result.x))
        assert np.all(np.isfinite(result.y))


def test_refraction_reports_total_internal_reflection():
    import pytest

    with pytest.raises(ValueError, match="Total internal reflection"):
        REGISTRY["refraction"].simulate({"n1": 1.5, "n2": 1, "angle": 60})


def test_thin_lens_rejects_object_at_focal_plane_without_division_by_zero():
    import pytest

    with pytest.raises(ValueError, match="image is at infinity"):
        REGISTRY["lenses"].simulate({
            "focal": 0.3, "object": 0.3, "height": 0.1,
        })


def test_ideal_gas_isothermal_curve_has_constant_pv():
    result = REGISTRY["ideal_gas"].simulate({
        "moles": 1, "temperature": 300, "volume_min": 0.1, "volume_max": 2,
    })
    assert np.allclose(result.series["Produit PV (J)"], 8.314462618 * 300)


def test_scientific_analysis_includes_equation_and_numeric_conclusion():
    from utils.analysis import analyze_result

    result = REGISTRY["free_fall"].simulate({
        "g": 9.81, "height": 20, "velocity": 0, "duration": 3,
    })
    report = analyze_result(result)
    assert "Model equation" in report
    assert "Numerical results" in report
    assert "Scientific conclusion" in report


def test_local_assistant_gives_parameter_guidance_without_api_key():
    from utils.physics_assistant import local_answer

    answer = local_answer(
        "How should I configure it?",
        "Free fall",
        "y(t) = h0 + v0 t - 0.5 g t²",
        {"g": 9.81},
    )
    assert "one parameter at a time" in answer
    assert "9.81" in answer


def test_local_assistant_interprets_current_simulation_results():
    from utils.physics_assistant import local_answer

    experiment = REGISTRY["ideal_gas"]
    params = {
        "moles": 1, "temperature": 300, "volume_min": 0.1, "volume_max": 2,
    }
    result = experiment.simulate(params)
    answer = local_answer(
        "Interpret the Results",
        experiment.name_en,
        result.equation,
        params,
        result=result,
        response_type="results",
    )
    assert "2494.3" in answer
    assert "temperature = 300" in answer

    model = local_answer(
        "Explain the Model",
        experiment.name_en,
        result.equation,
        params,
        result=result,
        response_type="model",
    )
    assert "Boyle's law" in model


def test_local_assistant_recognizes_explanation_requests_in_english_and_arabic():
    from utils.physics_assistant import is_explanation_request

    for phrase in (
        "explain", "describe", "overview", "summary", "summarize",
        "ملخص", "اشرح", "لخص",
    ):
        assert is_explanation_request(phrase)
    assert not is_explanation_request("explainable")
