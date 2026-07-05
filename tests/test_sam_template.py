"""SAM template validation tests.

Validates that the SAM template (template.yaml) defines the analytics
DynamoDB tables with correct schemas, billing, TTL, deletion policies,
GSI, and CRUD policies for the HarryAgentFunction.

Requirements: 13.1, 13.2, 13.3, 13.4, 13.5
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml


# ---------------------------------------------------------------------------
# Custom YAML loader that handles CloudFormation intrinsic functions
# ---------------------------------------------------------------------------


class _CfnLoader(yaml.SafeLoader):
    """YAML loader that handles CloudFormation/SAM intrinsic function tags."""


def _cfn_tag_constructor(loader: yaml.SafeLoader, tag_suffix: str, node):
    """Generic constructor for CloudFormation tags like !Ref, !GetAtt, !Sub."""
    if isinstance(node, yaml.ScalarNode):
        return {tag_suffix: loader.construct_scalar(node)}
    if isinstance(node, yaml.SequenceNode):
        return {tag_suffix: loader.construct_sequence(node, deep=True)}
    if isinstance(node, yaml.MappingNode):
        return {tag_suffix: loader.construct_mapping(node, deep=True)}
    return {tag_suffix: None}


# Register handlers for all CloudFormation intrinsic functions
_CFN_TAGS = [
    "Ref",
    "GetAtt",
    "Sub",
    "Join",
    "Select",
    "Split",
    "If",
    "Equals",
    "And",
    "Or",
    "Not",
    "FindInMap",
    "GetAZs",
    "ImportValue",
    "Condition",
    "Transform",
]

for _tag in _CFN_TAGS:
    _CfnLoader.add_multi_constructor(
        f"!{_tag}",
        lambda loader, suffix, node, t=_tag: _cfn_tag_constructor(loader, t, node),
    )

# Also handle the short-form !Ref which is just a scalar tag
_CfnLoader.add_constructor(
    "!Ref", lambda loader, node: {"Ref": loader.construct_scalar(node)}
)
_CfnLoader.add_constructor(
    "!GetAtt", lambda loader, node: {"Fn::GetAtt": loader.construct_scalar(node)}
)
_CfnLoader.add_constructor(
    "!Sub", lambda loader, node: {"Fn::Sub": loader.construct_scalar(node)}
)


@pytest.fixture(scope="module")
def template() -> dict:
    """Load and parse the SAM template using a CloudFormation-aware loader."""
    template_path = Path(__file__).resolve().parent.parent / "template.yaml"
    assert template_path.exists(), f"template.yaml not found at {template_path}"
    with open(template_path) as f:
        return yaml.load(f, Loader=_CfnLoader)


@pytest.fixture(scope="module")
def resources(template: dict) -> dict:
    """Extract the Resources section from the template."""
    return template["Resources"]


# ---------------------------------------------------------------------------
# GameSummaryTable tests (Requirement 13.1)
# ---------------------------------------------------------------------------


class TestGameSummaryTable:
    """Validate GameSummaryTable resource definition."""

    def test_table_exists(self, resources: dict) -> None:
        assert "GameSummaryTable" in resources

    def test_table_type(self, resources: dict) -> None:
        assert resources["GameSummaryTable"]["Type"] == "AWS::DynamoDB::Table"

    def test_table_name(self, resources: dict) -> None:
        props = resources["GameSummaryTable"]["Properties"]
        assert props["TableName"] == "Horcrux_GT_GameSummary"

    def test_partition_key(self, resources: dict) -> None:
        props = resources["GameSummaryTable"]["Properties"]
        key_schema = props["KeySchema"]
        pk = next(k for k in key_schema if k["KeyType"] == "HASH")
        assert pk["AttributeName"] == "game_id"

        attr_defs = props["AttributeDefinitions"]
        game_id_attr = next(a for a in attr_defs if a["AttributeName"] == "game_id")
        assert game_id_attr["AttributeType"] == "S"

    def test_billing_mode(self, resources: dict) -> None:
        props = resources["GameSummaryTable"]["Properties"]
        assert props["BillingMode"] == "PAY_PER_REQUEST"

    def test_ttl_enabled(self, resources: dict) -> None:
        props = resources["GameSummaryTable"]["Properties"]
        ttl_spec = props["TimeToLiveSpecification"]
        assert ttl_spec["AttributeName"] == "ttl"
        assert ttl_spec["Enabled"] is True

    def test_deletion_policy(self, resources: dict) -> None:
        assert resources["GameSummaryTable"]["DeletionPolicy"] == "Retain"

    def test_gsi_winner_index(self, resources: dict) -> None:
        props = resources["GameSummaryTable"]["Properties"]
        gsis = props.get("GlobalSecondaryIndexes", [])
        assert len(gsis) >= 1

        winner_gsi = next(
            (g for g in gsis if g["IndexName"] == "WinnerIndex"), None
        )
        assert winner_gsi is not None, "WinnerIndex GSI not found"

        # Validate GSI key schema
        gsi_key = winner_gsi["KeySchema"]
        gsi_pk = next(k for k in gsi_key if k["KeyType"] == "HASH")
        assert gsi_pk["AttributeName"] == "winner"

        # Validate winner attribute type is S
        attr_defs = props["AttributeDefinitions"]
        winner_attr = next(a for a in attr_defs if a["AttributeName"] == "winner")
        assert winner_attr["AttributeType"] == "S"

        # Validate projection type
        assert winner_gsi["Projection"]["ProjectionType"] == "ALL"


# ---------------------------------------------------------------------------
# TurnDetailTable tests (Requirement 13.2)
# ---------------------------------------------------------------------------


class TestTurnDetailTable:
    """Validate TurnDetailTable resource definition."""

    def test_table_exists(self, resources: dict) -> None:
        assert "TurnDetailTable" in resources

    def test_table_type(self, resources: dict) -> None:
        assert resources["TurnDetailTable"]["Type"] == "AWS::DynamoDB::Table"

    def test_table_name(self, resources: dict) -> None:
        props = resources["TurnDetailTable"]["Properties"]
        assert props["TableName"] == "Horcrux_GT_TurnDetail"

    def test_partition_key(self, resources: dict) -> None:
        props = resources["TurnDetailTable"]["Properties"]
        key_schema = props["KeySchema"]
        pk = next(k for k in key_schema if k["KeyType"] == "HASH")
        assert pk["AttributeName"] == "game_id"

        attr_defs = props["AttributeDefinitions"]
        game_id_attr = next(a for a in attr_defs if a["AttributeName"] == "game_id")
        assert game_id_attr["AttributeType"] == "S"

    def test_sort_key(self, resources: dict) -> None:
        props = resources["TurnDetailTable"]["Properties"]
        key_schema = props["KeySchema"]
        sk = next(k for k in key_schema if k["KeyType"] == "RANGE")
        assert sk["AttributeName"] == "turn_number"

        attr_defs = props["AttributeDefinitions"]
        turn_attr = next(a for a in attr_defs if a["AttributeName"] == "turn_number")
        assert turn_attr["AttributeType"] == "N"

    def test_billing_mode(self, resources: dict) -> None:
        props = resources["TurnDetailTable"]["Properties"]
        assert props["BillingMode"] == "PAY_PER_REQUEST"

    def test_ttl_enabled(self, resources: dict) -> None:
        props = resources["TurnDetailTable"]["Properties"]
        ttl_spec = props["TimeToLiveSpecification"]
        assert ttl_spec["AttributeName"] == "ttl"
        assert ttl_spec["Enabled"] is True

    def test_deletion_policy(self, resources: dict) -> None:
        assert resources["TurnDetailTable"]["DeletionPolicy"] == "Retain"


# ---------------------------------------------------------------------------
# GameInsightsTable tests (Requirement 13.3)
# ---------------------------------------------------------------------------


class TestGameInsightsTable:
    """Validate GameInsightsTable resource definition."""

    def test_table_exists(self, resources: dict) -> None:
        assert "GameInsightsTable" in resources

    def test_table_type(self, resources: dict) -> None:
        assert resources["GameInsightsTable"]["Type"] == "AWS::DynamoDB::Table"

    def test_table_name(self, resources: dict) -> None:
        props = resources["GameInsightsTable"]["Properties"]
        assert props["TableName"] == "Horcrux_GT_GameInsights"

    def test_partition_key(self, resources: dict) -> None:
        props = resources["GameInsightsTable"]["Properties"]
        key_schema = props["KeySchema"]
        pk = next(k for k in key_schema if k["KeyType"] == "HASH")
        assert pk["AttributeName"] == "game_id"

        attr_defs = props["AttributeDefinitions"]
        game_id_attr = next(a for a in attr_defs if a["AttributeName"] == "game_id")
        assert game_id_attr["AttributeType"] == "S"

    def test_sort_key(self, resources: dict) -> None:
        props = resources["GameInsightsTable"]["Properties"]
        key_schema = props["KeySchema"]
        sk = next(k for k in key_schema if k["KeyType"] == "RANGE")
        assert sk["AttributeName"] == "insight_type"

        attr_defs = props["AttributeDefinitions"]
        insight_attr = next(
            a for a in attr_defs if a["AttributeName"] == "insight_type"
        )
        assert insight_attr["AttributeType"] == "S"

    def test_billing_mode(self, resources: dict) -> None:
        props = resources["GameInsightsTable"]["Properties"]
        assert props["BillingMode"] == "PAY_PER_REQUEST"

    def test_ttl_enabled(self, resources: dict) -> None:
        props = resources["GameInsightsTable"]["Properties"]
        ttl_spec = props["TimeToLiveSpecification"]
        assert ttl_spec["AttributeName"] == "ttl"
        assert ttl_spec["Enabled"] is True

    def test_deletion_policy(self, resources: dict) -> None:
        assert resources["GameInsightsTable"]["DeletionPolicy"] == "Retain"


# ---------------------------------------------------------------------------
# HarryAgentFunction CRUD policies (Requirement 13.4)
# ---------------------------------------------------------------------------


class TestHarryAgentFunctionPolicies:
    """Validate CRUD policies granted to HarryAgentFunction."""

    def test_function_exists(self, resources: dict) -> None:
        assert "HarryAgentFunction" in resources

    def test_has_crud_policy_for_game_summary(self, resources: dict) -> None:
        policies = resources["HarryAgentFunction"]["Properties"]["Policies"]
        crud_tables = self._extract_crud_table_refs(policies)
        assert any(
            self._ref_matches(ref, "GameSummaryTable") for ref in crud_tables
        ), "DynamoDBCrudPolicy for GameSummaryTable not found"

    def test_has_crud_policy_for_turn_detail(self, resources: dict) -> None:
        policies = resources["HarryAgentFunction"]["Properties"]["Policies"]
        crud_tables = self._extract_crud_table_refs(policies)
        assert any(
            self._ref_matches(ref, "TurnDetailTable") for ref in crud_tables
        ), "DynamoDBCrudPolicy for TurnDetailTable not found"

    def test_has_crud_policy_for_game_insights(self, resources: dict) -> None:
        policies = resources["HarryAgentFunction"]["Properties"]["Policies"]
        crud_tables = self._extract_crud_table_refs(policies)
        assert any(
            self._ref_matches(ref, "GameInsightsTable") for ref in crud_tables
        ), "DynamoDBCrudPolicy for GameInsightsTable not found"

    @staticmethod
    def _extract_crud_table_refs(policies: list) -> list:
        """Extract all TableName values from DynamoDBCrudPolicy entries."""
        refs = []
        for policy in policies:
            if isinstance(policy, dict) and "DynamoDBCrudPolicy" in policy:
                table_ref = policy["DynamoDBCrudPolicy"]["TableName"]
                refs.append(table_ref)
        return refs

    @staticmethod
    def _ref_matches(ref, logical_name: str) -> bool:
        """Check if a CloudFormation reference matches a logical resource name.

        Handles both !Ref (parsed as {"Ref": "..."}) and plain strings.
        """
        if isinstance(ref, dict) and "Ref" in ref:
            return ref["Ref"] == logical_name
        if isinstance(ref, str):
            return ref == logical_name
        return False


# ---------------------------------------------------------------------------
# Cross-cutting: DeletionPolicy Retain on all analytics tables (Requirement 13.5)
# ---------------------------------------------------------------------------


class TestDeletionPolicyRetainAll:
    """Validate DeletionPolicy Retain is set on all three analytics tables."""

    @pytest.mark.parametrize(
        "table_name",
        ["GameSummaryTable", "TurnDetailTable", "GameInsightsTable"],
    )
    def test_deletion_policy_retain(self, resources: dict, table_name: str) -> None:
        assert resources[table_name].get("DeletionPolicy") == "Retain", (
            f"{table_name} does not have DeletionPolicy: Retain"
        )
