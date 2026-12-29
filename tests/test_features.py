import numpy as np
import pytest

from experiments.registry import REGISTRY
from utils.education import (
    grade_questions,
    make_challenge,
    make_experiment_questions,
)
from utils.comparison import compare_experiment, explain_comparison
from utils.pdf_report import create_pdf_report
from utils.localization import (
    AXIS_LABELS,
    ARABIC_EXPERIMENTS,
    ARABIC_PARAMETERS,
    SERIES_LABELS,
    localize_result,
    localized_error,
)
from utils.physics_assistant import local_answer
from utils.storage import (
    initialize_storage,
    list_experiment_runs,
    list_quiz_scores,
    profile_progress,
    result_from_record,
    save_experiment_run,
    save_quiz_score,
)


def test_local_sqlite_persists_experiment_results_and_quiz_scores(tmp_path):
    database = tmp_path / "progress.sqlite3"
    initialize_storage(database)
    experiment = REGISTRY["free_fall"]
    parameters = {
        "g": 9.81, "height": 20, "velocity": 0, "duration": 3,
    }
    result = experiment.simulate(parameters)

    run_id = save_experiment_run(
        "Student A", experiment.key, parameters, result, "en", database
    )
    saved = list_experiment_runs("student a", db_path=database)
    restored = result_from_record(saved[0])

    assert saved[0]["id"] == run_id
    assert saved[0]["parameters"] == parameters
    assert np.array_equal(restored.y, result.y)
    assert restored.equation == result.equation

    save_quiz_score("Student A", experiment.key, "easy", 4, 5, database)
    scores = list_quiz_scores("Student A", db_path=database)
    assert scores[0]["score"] == 4
    assert scores[0]["total"] == 5
    progress = profile_progress("Student A", db_path=database)
    assert progress == {"run_count": 1, "quiz_count": 1, "best_percent": 80.0}


def test_progress_storage_requires_a_nonempty_profile_name(tmp_path):
    database = tmp_path / "progress.sqlite3"
    initialize_storage(database)
    with pytest.raises(ValueError, match="profile name"):
        list_experiment_runs("  ", db_path=database)


def test_experiment_questions_use_calculated_values_and_grade_in_arabic():
    experiment = REGISTRY["ideal_gas"]
    parameters = {
        "moles": 1, "temperature": 300, "volume_min": 0.1, "volume_max": 2,
    }
    result = experiment.simulate(parameters)
    questions = make_experiment_questions(
        experiment, result, "ar", "easy", parameters
    )
    answers = {
        questions[0]["id"]: questions[0]["expected"],
        questions[1]["id"]: questions[1]["expected"],
    }
    score, feedback = grade_questions(questions, answers, "ar")

    assert score == 2
    assert "PV = nRT" in feedback[0]["explanation"]
    assert f"{questions[1]['expected']:.6g}" in feedback[1]["explanation"]


def test_challenge_contains_multiple_experiment_topics():
    questions = make_challenge(list(REGISTRY.values()), "easy", "en")
    experiment_keys = {question["experiment_key"] for question in questions}

    assert len(questions) == 6
    assert len(experiment_keys) == 3
    assert all(question["kind"] in {"multiple_choice", "numeric"} for question in questions)


def test_comparison_changes_exactly_one_parameter_and_explains_results():
    experiment = REGISTRY["pendulum"]
    parameters = {
        parameter.key: parameter.default for parameter in experiment.parameters
    }
    original_parameters = dict(parameters)
    comparison = compare_experiment(experiment, parameters, "length", 2.0)

    assert parameters == original_parameters
    assert comparison["modified_parameters"]["length"] == 2.0
    assert all(
        comparison["original_parameters"][key]
        == comparison["modified_parameters"][key]
        for key in parameters
        if key != "length"
    )
    explanation = explain_comparison(comparison, "Length L", "en")
    assert "**Length L** changed" in explanation
    assert "→ 2.0" in explanation


def test_comparison_rejects_out_of_range_or_unchanged_values():
    import pytest

    experiment = REGISTRY["pendulum"]
    parameters = {
        parameter.key: parameter.default for parameter in experiment.parameters
    }
    with pytest.raises(ValueError, match="different"):
        compare_experiment(experiment, parameters, "length", parameters["length"])
    with pytest.raises(ValueError, match="from"):
        compare_experiment(experiment, parameters, "length", 100)


def test_pdf_report_generates_two_page_reports_in_both_supported_languages():
    experiment = REGISTRY["ideal_gas"]
    parameters = {
        "moles": 1, "temperature": 300, "volume_min": 0.1, "volume_max": 2,
    }
    result = experiment.simulate(parameters)
    reports = [
        create_pdf_report(experiment, parameters, result, language)
        for language in ("fr", "en")
    ]

    for report in reports:
        assert report.startswith(b"%PDF")
        assert (
            report.count(b"/Type /Page") - report.count(b"/Type /Pages") == 2
        )
    assert reports[0] != reports[1]


def test_pdf_report_rejects_unsupported_language():
    import pytest

    experiment = REGISTRY["free_fall"]
    parameters = {
        parameter.key: parameter.default for parameter in experiment.parameters
    }
    result = experiment.simulate(parameters)
    with pytest.raises(ValueError, match="French or English"):
        create_pdf_report(experiment, parameters, result, "ar")


def test_all_registered_experiments_have_arabic_labels_and_localized_axes():
    for experiment in REGISTRY.values():
        parameters = {
            parameter.key: parameter.default
            for parameter in experiment.parameters
        }
        if experiment.key == "custom":
            parameters["formula"] = "exp(-0.2*x)*cos(3*x)"
        result = experiment.simulate(parameters)

        assert result.x.size == result.y.size
        assert np.all(np.isfinite(result.x))
        assert np.all(np.isfinite(result.y))
        assert experiment.key in ARABIC_EXPERIMENTS
        assert experiment.key in AXIS_LABELS
        assert all(
            parameter.key in ARABIC_PARAMETERS
            for parameter in experiment.parameters
        )
        assert all(name in SERIES_LABELS for name in result.series)
        for language in ("fr", "en", "ar"):
            displayed = localize_result(result, experiment, language)
            assert displayed.equation == result.equation
            assert np.array_equal(displayed.x, result.x)
            assert np.array_equal(displayed.y, result.y)


def test_local_assistant_and_validation_messages_support_arabic():
    experiment = REGISTRY["ideal_gas"]
    parameters = {
        "moles": 1, "temperature": 300, "volume_min": 0.1, "volume_max": 2,
    }
    result = experiment.simulate(parameters)
    answer = local_answer(
        "اشرح النموذج",
        "الغاز المثالي",
        result.equation,
        parameters,
        "ar",
        "دراسة الغاز المثالي.",
        result,
        "model",
    )

    assert "قانون بويل" in answer
    assert "PV = nRT" in answer
    assert "يجب أن يكون الحجم الأقصى" in localized_error(
        "Maximum volume must be greater than minimum volume.", "ar"
    )
