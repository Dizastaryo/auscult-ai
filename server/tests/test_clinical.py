"""The safety net under the assistant's plan: the least each situation needs, and that Claude can raise it but never lower it."""
from heartapi.clinical import merge, need


def plan(urgency="routine", specialist="therapist", tests=(), summary="."):
    return {"urgency": urgency, "specialist": specialist, "tests": [{"code": t, "why": "x"} for t in tests], "summary": summary}


def test_clean_sound_and_no_complaints_needs_nothing():
    n = need(False, {"verdict": "no_signs", "adult": {"pumping_function": "no_signs", "rhythm": "regular"}}, [], [])
    out = merge(plan(), n, child=False)
    assert out["urgency"] == "routine" and out["specialist"] == "therapist" and out["tests"] == []
    assert out["raised"] == {"urgency": False, "tests": []}


def test_clean_sound_does_not_cancel_complaints():
    """The case a recording cannot show: pain with effort and a normal sound still needs a cardiologist within days."""
    n = need(False, {"verdict": "no_signs", "adult": {"pumping_function": "no_signs", "rhythm": "regular"}}, ["chest_pain_on_exertion"], [])
    out = merge(plan(), n, child=False)
    assert out["urgency"] == "days" and out["specialist"] == "cardiologist"
    expected = {"ecg", "echo", "stress_test", "lipids", "glucose"}           # the stable angina protocol (МЗ РК, №18 от 30.11.2015)
    assert {t["code"] for t in out["tests"]} == expected
    assert out["raised"]["urgency"] and set(out["raised"]["tests"]) == expected


def test_findings_of_the_model():
    child = merge(plan("routine", "pediatrician"), need(True, {"verdict": "signs", "child": {"verdict": "signs"}}, [], []), child=True)
    assert (child["urgency"], child["specialist"]) == ("weeks", "pediatric_cardiologist")
    assert {t["code"] for t in child["tests"]} == {"echo", "ecg"}
    pump = need(False, {"verdict": "signs", "adult": {"pumping_function": "signs", "rhythm": "irregular"}}, [], [])
    adult = merge(plan(), pump, child=False)
    assert adult["urgency"] == "days" and {"echo", "ecg", "nt_probnp", "holter"} <= {t["code"] for t in adult["tests"]}


def test_claude_may_ask_for_more_and_sooner():
    n = need(False, None, ["fatigue"], [])
    out = merge(plan("days", "cardiologist", ["echo", "ecg", "echo"]), n, child=False)
    assert out["urgency"] == "days" and out["specialist"] == "cardiologist"
    assert [t["code"] for t in out["tests"]] == ["echo", "ecg", "blood_count", "thyroid"]      # its own first, duplicates dropped
    assert out["tests"][0]["why"] == "x" and out["tests"][2]["why"]


def test_the_right_door_for_the_age():
    assert merge(plan("weeks", "cardiologist"), need(True, None, [], []), child=True)["specialist"] == "pediatric_cardiologist"
    assert merge(plan("weeks", "pediatrician"), need(False, None, [], []), child=False)["specialist"] == "therapist"


def test_urgent_complaint_means_emergency_only():
    out = merge(plan("weeks", "cardiologist", ["ecg"]), need(False, None, ["fainting", "palpitations"], []), child=False)
    assert out == {**out, "urgency": "now", "specialist": "emergency", "tests": []}


def test_risk_factors_alone_make_a_routine_check():
    out = merge(plan(), need(False, None, [], ["smoking", "diabetes"]), child=False)
    assert out["urgency"] == "routine" and {t["code"] for t in out["tests"]} == {"ecg", "lipids", "glucose"}
    early = merge(plan(), need(False, None, [], ["family_sudden_death"]), child=False)
    assert early["urgency"] == "weeks" and early["specialist"] == "cardiologist"


def test_the_rules_follow_the_kazakhstan_protocols():
    """Irregular rhythm: echo and thyroid as the AF protocol requires; exertional chest pain: echo at rest (stable angina protocol);
    hypertension: 24-hour blood pressure (AH protocol). The plan names the protocols it rests on."""
    from heartapi.clinical import PROTOCOLS, Test, merge, need
    n = need(False, {"verdict": "signs", "adult": {"rhythm": "irregular", "pumping_function": "no_signs"}}, [], [])
    assert {Test.echo, Test.thyroid, Test.holter, Test.ecg} <= set(n.tests) and n.basis == ["af"]
    n = need(False, None, ["chest_pain_on_exertion"], ["hypertension"])
    assert Test.echo in n.tests and Test.bp_monitoring in n.tests and n.basis == ["angina", "ah"]
    plan = merge({"urgency": "days", "specialist": "cardiologist", "tests": [], "summary": ""}, n, child=False)
    assert [b["approved"] for b in plan["basis"]] == [PROTOCOLS["angina"]["approved"], PROTOCOLS["ah"]["approved"]]
    assert all(b["url"].startswith("https://diseases.medelement.com/") for b in plan["basis"])
    kid = need(True, {"verdict": "signs"}, [], [])
    assert kid.basis == ["vsd", "pda"] and Test.echo in kid.tests


def test_an_unclear_answer_is_repeated_before_the_doctor():
    """Screening practice (repeat an inconclusive test, then refer): the first unclear answer without complaints stays at the next
    planned visit while the recording is repeated; a second one, or any complaint or risk factor, means the doctor within weeks."""
    from heartapi.clinical import Urgency, need
    unclear = {"verdict": "unclear"}
    assert need(True, unclear, [], []).urgency == Urgency.routine
    assert need(True, unclear, [], [], repeated_unclear=True).urgency == Urgency.weeks
    assert need(True, unclear, ["fatigue"], []).urgency == Urgency.weeks
    assert need(True, unclear, [], ["prematurity"]).urgency == Urgency.weeks
    adult = {"verdict": "unclear", "adult": {"pumping_function": "unclear", "rhythm": "regular"}}
    assert need(False, adult, [], []).urgency == Urgency.routine and "ecg" not in need(False, adult, [], []).tests
    assert need(False, adult, [], [], repeated_unclear=True).urgency == Urgency.weeks
