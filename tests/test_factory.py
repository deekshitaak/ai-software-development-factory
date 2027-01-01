from factory import run


def test_fixture_distinguishes_candidate_from_base():
    result = run(plain=True)
    assert result["status"] == "ready_for_review"
    assert result["checks"] == {"base_passes": False, "candidate_passes": True}
    assert "validation.md" in result["guidelines"]
