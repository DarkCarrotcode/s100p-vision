from tools.render_roadwork_annotation_audit import role_for


def test_roadwork_action_role_mapping_is_fail_closed() -> None:
    assert role_for("Cone") == "static_obstacle"
    assert role_for("Worker") == "dynamic_obstacle"
    assert role_for("Bike Lane") == "ignored"
    try:
        role_for("Unknown Future Class")
    except ValueError as error:
        assert "unreviewed" in str(error)
    else:
        raise AssertionError("unknown source classes must fail closed")
