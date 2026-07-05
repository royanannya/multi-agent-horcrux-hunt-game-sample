"""DynamoDB persistence layer for analytics data.

Implements the AnalyticsStoreProtocol for reading/writing analytics data
to the three Horcrux_GT_* DynamoDB tables.
"""

from __future__ import annotations

import logging
from typing import Any

import boto3

from analytics.models import GameSummary, InsightRecord, TurnDetail

logger = logging.getLogger(__name__)


class AnalyticsStore:
    """DynamoDB implementation of AnalyticsStoreProtocol.

    Provides read/write access to the three analytics tables:
    - Horcrux_GT_GameSummary
    - Horcrux_GT_TurnDetail
    - Horcrux_GT_GameInsights

    Parameters
    ----------
    summary_table_name:
        Name of the game summary DynamoDB table.
    turn_detail_table_name:
        Name of the turn detail DynamoDB table.
    insights_table_name:
        Name of the game insights DynamoDB table.
    dynamodb_resource:
        Optional pre-configured ``boto3.resource('dynamodb')`` instance.
        When *None* a default resource is created. Passing an explicit
        resource is useful for testing (e.g. with *moto*).
    """

    def __init__(
        self,
        summary_table_name: str = "Horcrux_GT_GameSummary",
        turn_detail_table_name: str = "Horcrux_GT_TurnDetail",
        insights_table_name: str = "Horcrux_GT_GameInsights",
        dynamodb_resource: Any = None,
    ) -> None:
        resource = dynamodb_resource or boto3.resource("dynamodb")
        self._summary_table = resource.Table(summary_table_name)
        self._turn_detail_table = resource.Table(turn_detail_table_name)
        self._insights_table = resource.Table(insights_table_name)

    # ------------------------------------------------------------------
    # Write methods
    # ------------------------------------------------------------------

    def write_game_summary(self, summary: GameSummary) -> None:
        """Write a GameSummary record to the Game Summary table.

        Uses put_item which overwrites any existing record with the same game_id.
        """
        item = summary.to_dynamo_item()
        self._summary_table.put_item(Item=item)

    def write_turn_detail(self, detail: TurnDetail) -> None:
        """Write a TurnDetail record to the Turn Detail table.

        Uses put_item which overwrites any existing record with the same
        game_id + turn_number composite key.
        """
        item = detail.to_dynamo_item()
        self._turn_detail_table.put_item(Item=item)

    def write_insight(self, insight: InsightRecord) -> None:
        """Write an InsightRecord to the Game Insights table.

        Uses put_item which overwrites any existing record with the same
        game_id + insight_type composite key.
        """
        item = insight.to_dynamo_item()
        self._insights_table.put_item(Item=item)

    # ------------------------------------------------------------------
    # Read methods
    # ------------------------------------------------------------------

    def list_game_summaries(self, limit: int = 100) -> list[GameSummary]:
        """List game summaries sorted by created_at descending.

        Uses Scan to retrieve all records, then sorts client-side by
        created_at in descending order and returns at most `limit` records.

        Raises
        ------
        ValueError
            If a record cannot be deserialized due to missing required
            attributes. The error message includes the record key and
            the missing attribute name.
        """
        items: list[dict] = []
        response = self._summary_table.scan()
        items.extend(response.get("Items", []))

        # Handle pagination
        while "LastEvaluatedKey" in response:
            response = self._summary_table.scan(
                ExclusiveStartKey=response["LastEvaluatedKey"]
            )
            items.extend(response.get("Items", []))

        # Deserialize all items
        summaries: list[GameSummary] = []
        for item in items:
            summaries.append(GameSummary.from_dynamo_item(item))

        # Sort by created_at descending
        summaries.sort(key=lambda s: s.created_at, reverse=True)

        # Return at most `limit` records
        return summaries[:limit]

    def get_turn_details(self, game_id: str) -> list[TurnDetail]:
        """Get all turn details for a game, sorted by turn_number ascending.

        Uses Query on the game_id partition key. DynamoDB returns items
        sorted by the sort key (turn_number) in ascending order by default.

        Raises
        ------
        ValueError
            If a record cannot be deserialized due to missing required
            attributes. The error message includes the record key and
            the missing attribute name.
        """
        items: list[dict] = []
        response = self._turn_detail_table.query(
            KeyConditionExpression=boto3.dynamodb.conditions.Key("game_id").eq(game_id),
            ScanIndexForward=True,  # ascending by sort key (turn_number)
        )
        items.extend(response.get("Items", []))

        # Handle pagination
        while "LastEvaluatedKey" in response:
            response = self._turn_detail_table.query(
                KeyConditionExpression=boto3.dynamodb.conditions.Key("game_id").eq(
                    game_id
                ),
                ScanIndexForward=True,
                ExclusiveStartKey=response["LastEvaluatedKey"],
            )
            items.extend(response.get("Items", []))

        # Deserialize all items
        details: list[TurnDetail] = []
        for item in items:
            details.append(TurnDetail.from_dynamo_item(item))

        return details

    def get_insights(self, game_id: str) -> dict[str, InsightRecord]:
        """Get all insights for a game, returned as a dict keyed by insight_type.

        Uses Query on the game_id partition key.

        Raises
        ------
        ValueError
            If a record cannot be deserialized due to missing required
            attributes. The error message includes the record key and
            the missing attribute name.
        """
        items: list[dict] = []
        response = self._insights_table.query(
            KeyConditionExpression=boto3.dynamodb.conditions.Key("game_id").eq(game_id),
        )
        items.extend(response.get("Items", []))

        # Handle pagination
        while "LastEvaluatedKey" in response:
            response = self._insights_table.query(
                KeyConditionExpression=boto3.dynamodb.conditions.Key("game_id").eq(
                    game_id
                ),
                ExclusiveStartKey=response["LastEvaluatedKey"],
            )
            items.extend(response.get("Items", []))

        # Deserialize and build dict keyed by insight_type
        insights: dict[str, InsightRecord] = {}
        for item in items:
            record = InsightRecord.from_dynamo_item(item)
            insights[record.insight_type] = record

        return insights
