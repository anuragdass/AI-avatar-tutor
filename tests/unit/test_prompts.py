from app.rag import prompts
from app.services.chat import TurnPlan


def test_the_planner_is_told_about_every_field() -> None:
    """Otherwise a small model stops early, and fills the rest with blank lines for 20 seconds."""
    assert all(field in prompts.PLANNER_PROMPT for field in TurnPlan.model_fields)
