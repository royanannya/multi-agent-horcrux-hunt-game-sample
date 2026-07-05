"""Protocol definitions for the analytics persistence layer."""

from typing import Protocol

from analytics.models import GameSummary, InsightRecord, TurnDetail


class AnalyticsStoreProtocol(Protocol):
    """Interface for analytics persistence."""

    def write_game_summary(self, summary: GameSummary) -> None: ...

    def write_turn_detail(self, detail: TurnDetail) -> None: ...

    def write_insight(self, insight: InsightRecord) -> None: ...

    def list_game_summaries(self, limit: int = 100) -> list[GameSummary]: ...

    def get_turn_details(self, game_id: str) -> list[TurnDetail]: ...

    def get_insights(self, game_id: str) -> dict[str, InsightRecord]: ...
