# coding: utf-8

"""Configuration validation with detailed error reporting."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import yaml
from loguru import logger

from .primitives import (
    GRAPH_FEATURE_FAMILIES,
    GRAPH_RELATIONSHIP_FAMILIES,
    SPATIAL_FEATURE_FAMILIES,
)

# `aggregations: all` selects every registered aggregation (issue #101).
ALL_PRIMITIVES = "all"


@dataclass
class ValidationError:
    """A single validation error with context."""

    message: str
    location: Optional[str] = None
    suggestion: Optional[str] = None
    line_number: Optional[int] = None

    def format(self) -> str:
        """Format error for display."""
        parts = []

        if self.location:
            parts.append(f"[{self.location}]")

        parts.append(self.message)

        if self.suggestion:
            parts.append(f"\n  → {self.suggestion}")

        return " ".join(parts)


@dataclass
class ValidationWarning:
    """A validation warning (non-fatal)."""

    message: str
    location: Optional[str] = None


@dataclass
class ValidationResult:
    """Result of configuration validation.

    ``n_columns`` is the number of feature columns the planner yields for a
    valid config, or ``None`` when the config was not planned (it has errors,
    planning it would need a database, or the planner raised).
    """

    errors: List[ValidationError] = field(default_factory=list)
    warnings: List[ValidationWarning] = field(default_factory=list)
    n_columns: Optional[int] = None

    @property
    def is_valid(self) -> bool:
        """Check if configuration is valid (no errors)."""
        return len(self.errors) == 0

    def format_errors(self) -> str:
        """Format all errors for display."""
        if not self.errors:
            return "Configuration is valid."

        lines = [f"Configuration has {len(self.errors)} error(s):\n"]

        for i, error in enumerate(self.errors, 1):
            lines.append(f"  {i}. {error.format()}")

        if self.warnings:
            lines.append(f"\n{len(self.warnings)} warning(s):")
            for warning in self.warnings:
                location = f"[{warning.location}] " if warning.location else ""
                lines.append(f"  ⚠ {location}{warning.message}")

        return "\n".join(lines)


class ConfigValidator:
    """Multi-stage configuration validator."""

    VALID_VARIABLE_TYPES = {
        "numeric",
        "categorical",
        "text",
        "boolean",
        "date",
        "timestamp",
        "index",
        "vector",
    }

    #: Optional per-variable ``role`` controlling direct-variable handling
    #: (see ``featurizer.primitives.abstractions.Variable``).
    VALID_VARIABLE_ROLES = {"identifier", "categorical", "numeric"}

    VALID_AS_OF_BOUNDARIES = {"inclusive", "exclusive"}

    #: Every key the loader reads at the top level. A config is a contract with
    #: the planner, so a key nobody reads is a silent no-op rather than the
    #: behaviour its author expected — the packaged example's own
    #: ``whitelist:``/``blacklist:`` blocks were exactly that (issue #7).
    VALID_TOP_LEVEL_KEYS = {
        "target",
        "max_depth",
        "intervals",
        "entities",
        "relationships",
        "aggregations",
        "transformations",
        "spatial_relationships",
        "graph_relationships",
        "as_of_boundary",
        "as_of_dates",
    }

    #: Keys of the optional ``as_of_dates:`` block (paired cohorts, issue #10).
    VALID_AS_OF_DATES_KEYS = {"id_column"}

    #: Relationship keys. The nested ``parent: {entity, key}`` form is the one
    #: the config takes; the flat ``parent_key:``/``child_key:`` spelling is
    #: what ``Relationship.__init__`` and the generated SQL use, which makes it
    #: an easy and previously silent mistake (issue #12).
    VALID_RELATIONSHIP_KEYS = {"parent", "child", "temporal", "name"}

    #: Variable keys. ``Entity.__init__`` cherry-picks these four rather than
    #: splatting the dict, so anything else was dropped without a word —
    #: including the documented-but-unimplemented per-variable ``intervals``
    #: (issue #12).
    VALID_VARIABLE_KEYS = {"type", "predicates", "role", "vocabulary"}

    ISO8601_DURATION_PATTERN = re.compile(
        r"^P(?:(?P<years>\d+)Y)?(?:(?P<months>\d+)M)?(?:(?P<weeks>\d+)W)?(?:(?P<days>\d+)D)?"
        r"(?:T(?:(?P<hours>\d+)H)?(?:(?P<minutes>\d+)M)?(?:(?P<seconds>\d+(?:\.\d+)?)S)?)?$"
    )

    def __init__(self, mode: str = "strict") -> None:
        """Initialize validator.

        Args:
            mode: Validation mode - "strict" (default) or "permissive"
        """
        self.mode = mode
        self.errors: List[ValidationError] = []
        self.warnings: List[ValidationWarning] = []

    def validate(self, config: Dict[str, Any]) -> ValidationResult:
        """Run all validation stages.

        Args:
            config: Configuration dictionary to validate

        Returns:
            ValidationResult with any errors and warnings
        """
        self.errors = []
        self.warnings = []

        # Stage 1: Structural validation
        self._validate_structure(config)
        if self.errors and self.mode == "strict":
            return ValidationResult(errors=self.errors, warnings=self.warnings)

        # Stage 2: Value validation
        self._validate_values(config)
        if self.errors and self.mode == "strict":
            return ValidationResult(errors=self.errors, warnings=self.warnings)

        # Stage 2b: Optional primitive selection
        self._validate_primitives(config)
        if self.errors and self.mode == "strict":
            return ValidationResult(errors=self.errors, warnings=self.warnings)

        # Stage 3: Semantic validation
        self._validate_semantics(config)

        # Stage 4: Best practices
        self._validate_best_practices(config)

        return ValidationResult(errors=self.errors, warnings=self.warnings)

    def _unknown_key_error(
        self, key: str, valid: Set[str], location: str, what: str
    ) -> None:
        """Report a key nothing reads, with the nearest legal spelling."""
        suggestion = self._suggest_similar(key, valid)
        self.errors.append(
            ValidationError(
                message=f"Unknown key '{key}' {what}. Nothing reads it, so it "
                "would be silently ignored.",
                location=location,
                suggestion=(f"Did you mean '{suggestion}'? " if suggestion else "")
                + f"Valid keys: {', '.join(sorted(valid))}",
            )
        )

    def _validate_structure(self, config: Dict[str, Any]) -> None:
        """Validate configuration structure (required keys, types)."""
        for key in config:
            if str(key) not in self.VALID_TOP_LEVEL_KEYS:
                self._unknown_key_error(
                    str(key),
                    self.VALID_TOP_LEVEL_KEYS,
                    str(key),
                    "at the top level",
                )

        required_keys = {"target", "max_depth", "intervals", "entities"}
        missing = [key for key in required_keys if key not in config]

        if missing:
            self.errors.append(
                ValidationError(
                    message=f"Missing required keys: {', '.join(missing)}",
                    suggestion="Required keys: target, max_depth, intervals, entities",
                )
            )
            return

        # Validate target
        if not isinstance(config["target"], str) or not config["target"].strip():
            self.errors.append(
                ValidationError(
                    message="'target' must be a non-empty string",
                    location="target",
                    suggestion="Specify the alias of the entity to generate features for",
                )
            )

        # Validate max_depth
        if not isinstance(config["max_depth"], int):
            self.errors.append(
                ValidationError(
                    message=f"'max_depth' must be an integer (got: {type(config['max_depth']).__name__})",
                    location="max_depth",
                    suggestion="Use an integer between 1 and 10 (recommended: 2-3)",
                )
            )
        elif config["max_depth"] < 1:
            self.errors.append(
                ValidationError(
                    message=f"'max_depth' must be positive (got: {config['max_depth']})",
                    location="max_depth",
                    suggestion="Use a value >= 1 (typical values: 2-3)",
                )
            )

        # Validate intervals
        if not isinstance(config["intervals"], list):
            self.errors.append(
                ValidationError(
                    message=f"'intervals' must be a list (got: {type(config['intervals']).__name__})",
                    location="intervals",
                    suggestion="Example: intervals: [P7D, P1M, P1Y]",
                )
            )

        # Validate entities
        if not isinstance(config["entities"], list):
            self.errors.append(
                ValidationError(
                    message=f"'entities' must be a list (got: {type(config['entities']).__name__})",
                    location="entities",
                )
            )
        elif not config["entities"]:
            self.errors.append(
                ValidationError(
                    message="'entities' list cannot be empty",
                    location="entities",
                    suggestion="Define at least one entity",
                )
            )

        # Validate relationships (if present)
        relationships = config.get("relationships")
        if relationships is not None and not isinstance(relationships, list):
            self.errors.append(
                ValidationError(
                    message=f"'relationships' must be a list (got: {type(relationships).__name__})",
                    location="relationships",
                )
            )

        # Validate spatial_relationships (if present)
        spatial = config.get("spatial_relationships")
        if spatial is not None and not isinstance(spatial, list):
            self.errors.append(
                ValidationError(
                    message="'spatial_relationships' must be a list "
                    f"(got: {type(spatial).__name__})",
                    location="spatial_relationships",
                )
            )

        # Validate graph_relationships (if present)
        graph_rels = config.get("graph_relationships")
        if graph_rels is not None and not isinstance(graph_rels, list):
            self.errors.append(
                ValidationError(
                    message="'graph_relationships' must be a list "
                    f"(got: {type(graph_rels).__name__})",
                    location="graph_relationships",
                )
            )

        # Validate as_of_boundary (if present): the point-in-time cut mode.
        boundary = config.get("as_of_boundary")
        if boundary is not None and boundary not in self.VALID_AS_OF_BOUNDARIES:
            suggestion = self._suggest_similar(
                str(boundary), self.VALID_AS_OF_BOUNDARIES
            )
            self.errors.append(
                ValidationError(
                    message=f"Invalid as_of_boundary: '{boundary}'",
                    location="as_of_boundary",
                    suggestion=f"Valid values: {', '.join(sorted(self.VALID_AS_OF_BOUNDARIES))}"
                    + (f"\n  Did you mean '{suggestion}'?" if suggestion else ""),
                )
            )

        self._validate_as_of_dates(config)

    def _validate_as_of_dates(self, config: Dict[str, Any]) -> None:
        """Shape-check the optional ``as_of_dates:`` block (issue #10).

        ``id_column`` names a column of the caller's ``as_of_dates`` table. That
        table exists only in the database and validation has no connection, so
        the name cannot be checked here: a wrong one surfaces as a PostgreSQL
        ``column does not exist`` error when the query runs.
        """
        if "as_of_dates" not in config:
            return
        block = config["as_of_dates"]
        if not isinstance(block, dict):
            self.errors.append(
                ValidationError(
                    message="'as_of_dates' must be a mapping "
                    f"(got: {type(block).__name__})",
                    location="as_of_dates",
                    suggestion="as_of_dates: {id_column: <column of your "
                    "as_of_dates table holding the target id>}",
                )
            )
            return
        for key in block:
            if str(key) not in self.VALID_AS_OF_DATES_KEYS:
                self._unknown_key_error(
                    str(key),
                    self.VALID_AS_OF_DATES_KEYS,
                    f"as_of_dates.{key}",
                    "in the as_of_dates block",
                )
        id_column = block.get("id_column")
        if not isinstance(id_column, str) or not id_column.strip():
            self.errors.append(
                ValidationError(
                    message="'as_of_dates.id_column' must be a non-empty string "
                    f"(got: {id_column!r})",
                    location="as_of_dates.id_column",
                    suggestion="Name the column of your as_of_dates table that "
                    "holds the target entity's id.",
                )
            )
            return
        target = config.get("target")
        entities = config.get("entities")
        if isinstance(target, str) and isinstance(entities, list):
            for entity in entities:
                if (
                    isinstance(entity, dict)
                    and entity.get("alias") == target
                    and "id" in entity
                    and entity["id"] is None
                ):
                    self.errors.append(
                        ValidationError(
                            message="'as_of_dates.id_column' pairs each as-of "
                            f"date with target ids, but target '{target}' "
                            "declares no id",
                            location="as_of_dates.id_column",
                            suggestion=f"Give entity '{target}' an 'id', or "
                            "remove the as_of_dates block.",
                        )
                    )

    def _validate_values(self, config: Dict[str, Any]) -> None:
        """Validate individual values (formats, ranges)."""
        # Validate intervals format
        if isinstance(config.get("intervals"), list):
            for i, interval in enumerate(config["intervals"]):
                if not isinstance(interval, str):
                    self.errors.append(
                        ValidationError(
                            message=f"Interval must be a string (got: {type(interval).__name__})",
                            location=f"intervals[{i}]",
                        )
                    )
                    continue

                if not self._is_valid_iso8601_duration(interval):
                    self.errors.append(
                        ValidationError(
                            message=f"Invalid ISO 8601 duration format: '{interval}'",
                            location=f"intervals[{i}]",
                            suggestion="Use format like P7D (7 days), P1W (1 week), P1M (1 month)",
                        )
                    )

        # Validate entities structure
        if isinstance(config.get("entities"), list):
            entity_aliases = set()
            edge_node_refs: list[tuple[int, Any]] = []
            for i, entity in enumerate(config["entities"]):
                if not isinstance(entity, dict):
                    self.errors.append(
                        ValidationError(
                            message=f"Entity must be a dictionary (got: {type(entity).__name__})",
                            location=f"entities[{i}]",
                        )
                    )
                    continue

                # Check required entity fields
                if "alias" not in entity:
                    self.errors.append(
                        ValidationError(
                            message="Entity missing required 'alias' field",
                            location=f"entities[{i}]",
                        )
                    )
                else:
                    alias = entity["alias"]
                    if alias in entity_aliases:
                        self.errors.append(
                            ValidationError(
                                message=f"Duplicate entity alias: '{alias}'",
                                location=f"entities[{i}].alias",
                                suggestion="Entity aliases must be unique",
                            )
                        )
                    entity_aliases.add(alias)

                if "table" not in entity:
                    self.errors.append(
                        ValidationError(
                            message="Entity missing required 'table' field",
                            location=f"entities[{i}]",
                        )
                    )

                # Validate variable types
                if "variables" in entity and isinstance(entity["variables"], dict):
                    for var_name, var_def in entity["variables"].items():
                        if not isinstance(var_def, dict) or "type" not in var_def:
                            self.errors.append(
                                ValidationError(
                                    message=f"Variable '{var_name}' missing 'type' field",
                                    location=f"entities[{i}].variables.{var_name}",
                                )
                            )
                            continue

                        for key in var_def:
                            if str(key) not in self.VALID_VARIABLE_KEYS:
                                self._unknown_key_error(
                                    str(key),
                                    self.VALID_VARIABLE_KEYS,
                                    f"entities[{i}].variables.{var_name}.{key}",
                                    f"in variable '{var_name}'",
                                )

                        var_type = var_def["type"]
                        if var_type not in self.VALID_VARIABLE_TYPES:
                            suggestion = self._suggest_similar(
                                var_type, self.VALID_VARIABLE_TYPES
                            )
                            self.errors.append(
                                ValidationError(
                                    message=f"Invalid variable type: '{var_type}'",
                                    location=f"entities[{i}].variables.{var_name}.type",
                                    suggestion=f"Valid types: {', '.join(sorted(self.VALID_VARIABLE_TYPES))}"
                                    + (
                                        f"\n  Did you mean '{suggestion}'?"
                                        if suggestion
                                        else ""
                                    ),
                                )
                            )

                        # Optional per-variable ``role`` (identifier/categorical/
                        # numeric) and, for categoricals, a declared ``vocabulary``.
                        role = var_def.get("role")
                        if role is not None and role not in self.VALID_VARIABLE_ROLES:
                            role_suggestion = self._suggest_similar(
                                role, self.VALID_VARIABLE_ROLES
                            )
                            self.errors.append(
                                ValidationError(
                                    message=f"Invalid variable role: '{role}'",
                                    location=f"entities[{i}].variables.{var_name}.role",
                                    suggestion=f"Valid roles: {', '.join(sorted(self.VALID_VARIABLE_ROLES))}"
                                    + (
                                        f"\n  Did you mean '{role_suggestion}'?"
                                        if role_suggestion
                                        else ""
                                    ),
                                )
                            )

                        vocabulary = var_def.get("vocabulary")
                        if vocabulary is not None:
                            if role != "categorical":
                                self.errors.append(
                                    ValidationError(
                                        message="'vocabulary' is only valid on a "
                                        "variable with role: categorical",
                                        location=f"entities[{i}].variables.{var_name}.vocabulary",
                                        suggestion="Set role: categorical, or remove "
                                        "the vocabulary list.",
                                    )
                                )
                            elif not isinstance(vocabulary, list) or not vocabulary:
                                self.errors.append(
                                    ValidationError(
                                        message="'vocabulary' must be a non-empty list "
                                        f"of category values (got: {type(vocabulary).__name__})",
                                        location=f"entities[{i}].variables.{var_name}.vocabulary",
                                        suggestion="Example: vocabulary: "
                                        "[Restaurant, Grocery Store, School]",
                                    )
                                )
                            elif any(
                                not isinstance(v, (str, int, bool)) for v in vocabulary
                            ):
                                self.errors.append(
                                    ValidationError(
                                        message="'vocabulary' values must be scalars "
                                        "(string / int / bool)",
                                        location=f"entities[{i}].variables.{var_name}.vocabulary",
                                    )
                                )

                # Validate the optional edge-table block.
                edge = entity.get("edge")
                if edge is not None:
                    if not isinstance(edge, dict):
                        self.errors.append(
                            ValidationError(
                                message="Entity 'edge' must be a mapping "
                                f"(got: {type(edge).__name__})",
                                location=f"entities[{i}].edge",
                            )
                        )
                    else:
                        for required in ("node", "source", "target"):
                            value = edge.get(required)
                            if not isinstance(value, str) or not value:
                                self.errors.append(
                                    ValidationError(
                                        message=f"Edge block missing required "
                                        f"'{required}' (non-empty string)",
                                        location=f"entities[{i}].edge.{required}",
                                        suggestion="Example: edge: {node: users, "
                                        "source: src_id, target: dst_id}",
                                    )
                                )
                        node_ref = edge.get("node")
                        if isinstance(node_ref, str):
                            edge_node_refs.append((i, node_ref))
                        features = edge.get("features")
                        if features is not None:
                            if not isinstance(features, list) or not features:
                                self.errors.append(
                                    ValidationError(
                                        message="Edge 'features' must be a non-empty "
                                        f"list (got: {type(features).__name__})",
                                        location=f"entities[{i}].edge.features",
                                        suggestion="Example: features: [degree, "
                                        "jaccard, clustering]",
                                    )
                                )
                            else:
                                for family in features:
                                    if family in GRAPH_FEATURE_FAMILIES:
                                        continue
                                    suggestion = self._suggest_similar(
                                        str(family), set(GRAPH_FEATURE_FAMILIES)
                                    )
                                    self.errors.append(
                                        ValidationError(
                                            message="Unknown graph feature family: "
                                            f"'{family}'",
                                            location=f"entities[{i}].edge.features",
                                            suggestion=(
                                                f"Did you mean '{suggestion}'?"
                                                if suggestion
                                                else "Valid families: "
                                                + ", ".join(GRAPH_FEATURE_FAMILIES)
                                            ),
                                        )
                                    )

            # Edge `node` must resolve to a declared entity (checked after the
            # loop so forward references to later entities are allowed).
            for i, node_ref in edge_node_refs:
                if node_ref not in entity_aliases:
                    suggestion = self._suggest_similar(node_ref, entity_aliases)
                    self.errors.append(
                        ValidationError(
                            message=f"Edge references unknown node entity: '{node_ref}'",
                            location=f"entities[{i}].edge.node",
                            suggestion=(
                                f"Did you mean '{suggestion}'?"
                                if suggestion
                                else "node must match an entity alias"
                            ),
                        )
                    )

            # Validate the optional peer-group block(s) on each entity.
            for i, entity in enumerate(config["entities"]):
                if isinstance(entity, dict):
                    self._validate_peer_groups_block(entity, i)

    def _validate_peer_groups_block(self, entity: Dict[str, Any], i: int) -> None:
        """Structural validation for the optional ``peer_group(s)`` block(s).

        ``peer_group`` (a mapping) is sugar for a one-element ``peer_groups``
        list. Each spec needs a non-empty string ``by`` and an optional list of
        ``measures`` column names. Semantic checks (columns exist / are the
        right type) happen in ``_validate_semantics``.
        """
        specs: List[tuple[str, Any]] = []
        if "peer_group" in entity:
            specs.append((f"entities[{i}].peer_group", entity["peer_group"]))
        groups = entity.get("peer_groups")
        if groups is not None:
            if not isinstance(groups, list) or not groups:
                self.errors.append(
                    ValidationError(
                        message="'peer_groups' must be a non-empty list "
                        f"(got: {type(groups).__name__})",
                        location=f"entities[{i}].peer_groups",
                        suggestion="Example: peer_groups: [{by: facility_type}]",
                    )
                )
            else:
                specs.extend(
                    (f"entities[{i}].peer_groups[{j}]", spec)
                    for j, spec in enumerate(groups)
                )
        for location, spec in specs:
            if not isinstance(spec, dict):
                self.errors.append(
                    ValidationError(
                        message="Peer-group spec must be a mapping "
                        f"(got: {type(spec).__name__})",
                        location=location,
                        suggestion="Example: {by: facility_type, measures: [risk]}",
                    )
                )
                continue
            by = spec.get("by")
            if not isinstance(by, str) or not by:
                self.errors.append(
                    ValidationError(
                        message="Peer-group spec missing required 'by' "
                        "(non-empty string)",
                        location=f"{location}.by",
                        suggestion="'by' names a categorical column to group peers on",
                    )
                )
            measures = spec.get("measures")
            if measures is not None and (
                not isinstance(measures, list)
                or any(not isinstance(m, str) for m in measures)
            ):
                self.errors.append(
                    ValidationError(
                        message="Peer-group 'measures' must be a list of column names",
                        location=f"{location}.measures",
                        suggestion="Example: measures: [risk_score, amount]",
                    )
                )

    def _validate_primitives(self, config: Dict[str, Any]) -> None:
        """Validate the optional `aggregations` / `transformations` selection.

        Either key may be omitted or null (the module defaults apply). An
        explicit empty list is valid and suppresses that layer:
        `aggregations: []` builds zero aggregation features, and
        `transformations: []` passes features through unchanged (identical
        output to `transformations: [identity]`). When present the value must
        be a list of registered primitive names; unknown names get a
        "Did you mean?" suggestion from the registry. `aggregations: all`
        (the string) selects every registered aggregation (issue #101);
        `transformations` has no such spelling.
        """
        from .primitives.utils import list_aggregations, list_transformations

        checks = [
            ("aggregations", set(list_aggregations())),
            ("transformations", set(list_transformations())),
        ]
        for key, available in checks:
            value = config.get(key)
            if value is None:
                continue
            if value == ALL_PRIMITIVES:
                if key == "aggregations":
                    continue
                self.errors.append(
                    ValidationError(
                        message="'all' is accepted for 'aggregations' only: "
                        "every transformer is applied to every variable and "
                        "every aggregate, and some need an argument",
                        location=key,
                        suggestion=f"List the transformers: {key}: [identity, lag_1]",
                    )
                )
                continue
            if not isinstance(value, list):
                example = f"Example: {key}: [sum, mean]"
                if key == "aggregations":
                    example += ", or aggregations: all for every one"
                self.errors.append(
                    ValidationError(
                        message=f"'{key}' must be a list of primitive names "
                        f"(got: {type(value).__name__})",
                        location=key,
                        suggestion=example,
                    )
                )
                continue
            singular = key[:-1]  # "aggregation" / "transformation"
            for i, name in enumerate(value):
                if not isinstance(name, str):
                    self.errors.append(
                        ValidationError(
                            message=f"Primitive name must be a string "
                            f"(got: {type(name).__name__})",
                            location=f"{key}[{i}]",
                        )
                    )
                    continue
                if name not in available:
                    suggestion = self._suggest_similar(name, available)
                    self.errors.append(
                        ValidationError(
                            message=f"Unknown {singular} primitive: '{name}'",
                            location=f"{key}[{i}]",
                            suggestion=(
                                f"Did you mean '{suggestion}'?"
                                if suggestion
                                else "See: python -m featurizer list-primitives"
                            ),
                        )
                    )

    def _warn_inert_temporal_blocks(
        self,
        relationships: List[Any],
        target: Any,
    ) -> None:
        """Flag ``temporal:`` blocks the planner will silently discard (issue #9).

        ``temporal_mode`` is read in exactly one place — ``_build_direct``, the
        forward transfer that carries a parent's value onto its child. The
        aggregation path never looks at it, so a ``temporal:`` block on a
        relationship whose child is rolled up onto its parent has no effect at
        all, and validation used to return ``is_valid=True`` with nothing said.

        Nothing is leaking: the aggregation path bounds the child stream with
        ``causal_predicate`` regardless, so the result is point-in-time correct
        either way. What is lost is ``grace``, which *widens* the window — so
        the rendered query is stricter than the config asks for, not looser.

        Direction is decided by hop distance from the target over the undirected
        relationship graph: the planner descends from the target, so whichever
        endpoint it reaches first is the side it traverses from. Only the
        unambiguous case (parent strictly nearer) is reported, which keeps the
        working orientation — lookup table as ``parent``, timestamped entity as
        ``child`` — silent.
        """
        if not isinstance(target, str):
            return

        edges: Dict[str, Set[str]] = {}
        for rel in relationships:
            if not isinstance(rel, dict):
                continue
            p = rel.get("parent", {})
            c = rel.get("child", {})
            if not (isinstance(p, dict) and isinstance(c, dict)):
                continue
            pe, ce = p.get("entity"), c.get("entity")
            if not (isinstance(pe, str) and isinstance(ce, str)):
                continue
            edges.setdefault(pe, set()).add(ce)
            edges.setdefault(ce, set()).add(pe)

        distance: Dict[str, int] = {target: 0}
        frontier = [target]
        while frontier:
            nxt: List[str] = []
            for node in frontier:
                for peer in edges.get(node, ()):
                    if peer not in distance:
                        distance[peer] = distance[node] + 1
                        nxt.append(peer)
            frontier = nxt

        for i, rel in enumerate(relationships):
            if not isinstance(rel, dict) or not isinstance(rel.get("temporal"), dict):
                continue
            p = rel.get("parent", {})
            c = rel.get("child", {})
            if not (isinstance(p, dict) and isinstance(c, dict)):
                continue
            pe, ce = p.get("entity"), c.get("entity")
            if pe not in distance or ce not in distance:
                continue
            if distance[pe] >= distance[ce]:
                continue  # forward transfer, or ambiguous — the block is read

            name = rel.get("name") or f"{pe} -> {ce}"
            self.warnings.append(
                ValidationWarning(
                    message=(
                        f"The 'temporal' block on relationship '{name}' has no "
                        f"effect. '{pe}' is nearer the target than '{ce}', so "
                        f"'{ce}' is aggregated onto '{pe}', and the block is "
                        f"read only on a forward (parent -> child) transfer. "
                        f"The child stream is still bounded by as_of_date, so "
                        f"no data after the as-of date is read — but 'grace' is "
                        f"not applied. For an as-of join, declare the "
                        f"timestamped lookup entity as 'parent' and the entity "
                        f"that receives its value as 'child'; otherwise delete "
                        f"the block."
                    ),
                    location=f"relationships[{i}].temporal",
                )
            )

    def _validate_semantics(self, config: Dict[str, Any]) -> None:
        """Validate semantic relationships between config parts."""
        entities = config.get("entities", [])
        relationships = config.get("relationships", [])
        target = config.get("target")

        if not isinstance(entities, list):
            return

        # Build entity lookup
        entity_aliases: set[str] = {
            str(e["alias"]) for e in entities if isinstance(e, dict) and "alias" in e
        }
        entity_map = {
            e["alias"]: e for e in entities if isinstance(e, dict) and "alias" in e
        }

        # Validate target exists
        if target and target not in entity_aliases:
            suggestion = self._suggest_similar(target, entity_aliases)
            self.errors.append(
                ValidationError(
                    message=f"Target entity '{target}' not found in entities",
                    location="target",
                    suggestion=f"Available entities: {', '.join(sorted(entity_aliases))}"
                    + (f"\n  Did you mean '{suggestion}'?" if suggestion else ""),
                )
            )

        # Validate relationships reference valid entities
        if isinstance(relationships, list):
            self._check_relationship_names(relationships, entity_aliases)
            self._warn_inert_temporal_blocks(relationships, target)
            for i, rel in enumerate(relationships):
                if not isinstance(rel, dict):
                    continue

                for key in rel:
                    if str(key) not in self.VALID_RELATIONSHIP_KEYS:
                        self._unknown_key_error(
                            str(key),
                            self.VALID_RELATIONSHIP_KEYS,
                            f"relationships[{i}].{key}",
                            f"in relationship {i}",
                        )

                parent = rel.get("parent", {})
                child = rel.get("child", {})

                if isinstance(parent, dict) and "entity" in parent:
                    parent_entity = parent["entity"]
                    if parent_entity not in entity_aliases:
                        suggestion = self._suggest_similar(
                            parent_entity, entity_aliases
                        )
                        self.errors.append(
                            ValidationError(
                                message=f"Relationship references unknown entity '{parent_entity}'",
                                location=f"relationships[{i}].parent.entity",
                                suggestion=f"Available entities: {', '.join(sorted(entity_aliases))}"
                                + (
                                    f"\n  Did you mean '{suggestion}'?"
                                    if suggestion
                                    else ""
                                ),
                            )
                        )

                if isinstance(child, dict) and "entity" in child:
                    child_entity = child["entity"]
                    if child_entity not in entity_aliases:
                        suggestion = self._suggest_similar(child_entity, entity_aliases)
                        self.errors.append(
                            ValidationError(
                                message=f"Relationship references unknown entity '{child_entity}'",
                                location=f"relationships[{i}].child.entity",
                                suggestion=f"Available entities: {', '.join(sorted(entity_aliases))}"
                                + (
                                    f"\n  Did you mean '{suggestion}'?"
                                    if suggestion
                                    else ""
                                ),
                            )
                        )

                # Validate temporal join requirements
                if "temporal" in rel and isinstance(rel["temporal"], dict):
                    # The parser only reads mode/grace/child_timestamp; any
                    # other key is silently ignored, so a misspelled key means
                    # a silently wrong join.
                    valid_temporal_keys = {"mode", "grace", "child_timestamp"}
                    for key in rel["temporal"]:
                        if key in valid_temporal_keys:
                            continue
                        suggestion = self._suggest_similar(
                            str(key), valid_temporal_keys
                        ) or next(
                            (
                                k
                                for k in sorted(valid_temporal_keys)
                                if k.startswith(str(key)) or str(key).startswith(k)
                            ),
                            None,
                        )
                        self.warnings.append(
                            ValidationWarning(
                                message=f"Unknown key '{key}' in temporal block is ignored. "
                                f"Valid keys: {', '.join(sorted(valid_temporal_keys))}"
                                + (
                                    f". Did you mean '{suggestion}'?"
                                    if suggestion
                                    else ""
                                ),
                                location=f"relationships[{i}].temporal.{key}",
                            )
                        )

                    temporal_mode = rel["temporal"].get("mode")
                    if temporal_mode == "as_of":
                        parent_entity = (
                            parent.get("entity") if isinstance(parent, dict) else None
                        )
                        child_entity = (
                            child.get("entity") if isinstance(child, dict) else None
                        )

                        missing_temporal = []
                        if parent_entity and parent_entity in entity_map:
                            if not entity_map[parent_entity].get("temporal_ix"):
                                missing_temporal.append(parent_entity)

                        if child_entity and child_entity in entity_map:
                            if not entity_map[child_entity].get("temporal_ix"):
                                missing_temporal.append(child_entity)

                        if missing_temporal:
                            self.warnings.append(
                                ValidationWarning(
                                    message=f"Temporal join (mode: as_of) requires temporal_ix on both entities. "
                                    f"Missing on: {', '.join(missing_temporal)}",
                                    location=f"relationships[{i}].temporal",
                                )
                            )

        # Validate peer-group columns reference declared columns on the entity.
        for ei, e in enumerate(entities):
            if not isinstance(e, dict):
                continue
            specs = []
            if isinstance(e.get("peer_group"), dict):
                specs.append(e["peer_group"])
            if isinstance(e.get("peer_groups"), list):
                specs.extend(s for s in e["peer_groups"] if isinstance(s, dict))
            if not specs:
                continue
            variables = e.get("variables")
            variables = variables if isinstance(variables, dict) else {}
            var_names = set(variables)
            index_cols = {
                c for c in (e.get("id"), e.get("temporal_ix")) if isinstance(c, str)
            }
            known = var_names | index_cols
            numeric_vars = {
                name
                for name, d in variables.items()
                if isinstance(d, dict) and d.get("type") == "numeric"
            }
            loc = f"entities[{ei}].peer_group"
            for spec in specs:
                by = spec.get("by")
                if isinstance(by, str) and by and by not in known:
                    suggestion = self._suggest_similar(by, known)
                    self.errors.append(
                        ValidationError(
                            message=f"Peer-group 'by' column '{by}' is not a declared "
                            f"variable on entity '{e.get('alias')}'",
                            location=f"{loc}.by",
                            suggestion=(
                                f"Did you mean '{suggestion}'?"
                                if suggestion
                                else f"Declared columns: {', '.join(sorted(known))}"
                            ),
                        )
                    )
                elif isinstance(by, str) and by in var_names:
                    vtype = variables[by].get("type")
                    if vtype not in ("categorical", "boolean", "text"):
                        self.warnings.append(
                            ValidationWarning(
                                message=f"Peer-group 'by' column '{by}' has type "
                                f"'{vtype}'; peers group best on a categorical column",
                                location=f"{loc}.by",
                            )
                        )
                for m in spec.get("measures") or []:
                    if not isinstance(m, str):
                        continue
                    if m not in known:
                        self.errors.append(
                            ValidationError(
                                message=f"Peer-group measure '{m}' is not a declared "
                                f"variable on entity '{e.get('alias')}'",
                                location=f"{loc}.measures",
                            )
                        )
                    elif m not in numeric_vars:
                        self.warnings.append(
                            ValidationWarning(
                                message=f"Peer-group measure '{m}' is not numeric; "
                                "mean / z-score / percentile assume a numeric column",
                                location=f"{loc}.measures",
                            )
                        )

        # Validate spatial relationships reference entities with a lat/lon spatial_ix.
        spatial = config.get("spatial_relationships")
        if isinstance(spatial, list):
            for si, srel in enumerate(spatial):
                if not isinstance(srel, dict):
                    self.errors.append(
                        ValidationError(
                            message="Spatial relationship must be a mapping "
                            f"(got: {type(srel).__name__})",
                            location=f"spatial_relationships[{si}]",
                        )
                    )
                    continue
                for required in ("name", "left", "right", "within_m"):
                    if srel.get(required) in (None, ""):
                        self.errors.append(
                            ValidationError(
                                message=f"Spatial relationship missing required "
                                f"'{required}'",
                                location=f"spatial_relationships[{si}].{required}",
                                suggestion="Example: {name: near, left: a, right: b, "
                                "within_m: 1000}",
                            )
                        )
                for side in ("left", "right"):
                    ref = srel.get(side)
                    if not isinstance(ref, str):
                        continue
                    if ref not in entity_aliases:
                        suggestion = self._suggest_similar(ref, entity_aliases)
                        self.errors.append(
                            ValidationError(
                                message=f"Spatial relationship '{side}' references "
                                f"unknown entity '{ref}'",
                                location=f"spatial_relationships[{si}].{side}",
                                suggestion=(
                                    f"Did you mean '{suggestion}'?"
                                    if suggestion
                                    else f"Available: {', '.join(sorted(entity_aliases))}"
                                ),
                            )
                        )
                        continue
                    spatial_ix = entity_map[ref].get("spatial_ix")
                    if not (
                        isinstance(spatial_ix, dict)
                        and spatial_ix.get("lat")
                        and spatial_ix.get("lon")
                    ):
                        self.errors.append(
                            ValidationError(
                                message=f"Spatial relationship '{side}' entity '{ref}' "
                                "needs a {lat, lon} spatial_ix",
                                location=f"spatial_relationships[{si}].{side}",
                                suggestion="Declare spatial_ix: {lat: <col>, lon: <col>}",
                            )
                        )
                for family in srel.get("features") or []:
                    if family not in SPATIAL_FEATURE_FAMILIES:
                        suggestion = self._suggest_similar(
                            str(family), set(SPATIAL_FEATURE_FAMILIES)
                        )
                        self.errors.append(
                            ValidationError(
                                message=f"Unknown spatial feature family: '{family}'",
                                location=f"spatial_relationships[{si}].features",
                                suggestion=(
                                    f"Did you mean '{suggestion}'?"
                                    if suggestion
                                    else "Valid: " + ", ".join(SPATIAL_FEATURE_FAMILIES)
                                ),
                            )
                        )

        # Validate graph_relationships: edge columns, entity refs, families.
        graph_rels = config.get("graph_relationships")
        if isinstance(graph_rels, list):
            for gi, grel in enumerate(graph_rels):
                if not isinstance(grel, dict):
                    self.errors.append(
                        ValidationError(
                            message="Graph relationship must be a mapping "
                            f"(got: {type(grel).__name__})",
                            location=f"graph_relationships[{gi}]",
                        )
                    )
                    continue
                for required in ("name", "left", "edges"):
                    if grel.get(required) in (None, ""):
                        self.errors.append(
                            ValidationError(
                                message="Graph relationship missing required "
                                f"'{required}'",
                                location=f"graph_relationships[{gi}].{required}",
                                suggestion="Example: {name: contacts, left: a, "
                                "edges: {table: t, source: src, target: dst, "
                                "timestamp: ts}}",
                            )
                        )
                edges = grel.get("edges")
                if edges is not None and not isinstance(edges, dict):
                    self.errors.append(
                        ValidationError(
                            message="Graph relationship 'edges' must be a mapping "
                            f"(got: {type(edges).__name__})",
                            location=f"graph_relationships[{gi}].edges",
                        )
                    )
                elif isinstance(edges, dict):
                    for required in ("table", "source", "target", "timestamp"):
                        if edges.get(required) in (None, ""):
                            hint = (
                                "The pass is as-of by construction: a static "
                                "edge table cannot be causally bounded"
                                if required == "timestamp"
                                else "Example: edges: {table: t, source: src, "
                                "target: dst, timestamp: ts}"
                            )
                            self.errors.append(
                                ValidationError(
                                    message="Graph relationship edges missing "
                                    f"required '{required}'",
                                    location=f"graph_relationships[{gi}]"
                                    f".edges.{required}",
                                    suggestion=hint,
                                )
                            )
                for side in ("left", "right"):
                    ref = grel.get(side)
                    if not isinstance(ref, str):
                        continue
                    if ref not in entity_aliases:
                        suggestion = self._suggest_similar(ref, entity_aliases)
                        self.errors.append(
                            ValidationError(
                                message=f"Graph relationship '{side}' references "
                                f"unknown entity '{ref}'",
                                location=f"graph_relationships[{gi}].{side}",
                                suggestion=(
                                    f"Did you mean '{suggestion}'?"
                                    if suggestion
                                    else f"Available: {', '.join(sorted(entity_aliases))}"
                                ),
                            )
                        )
                for family in grel.get("features") or []:
                    if family not in GRAPH_RELATIONSHIP_FAMILIES:
                        suggestion = self._suggest_similar(
                            str(family), set(GRAPH_RELATIONSHIP_FAMILIES)
                        )
                        self.errors.append(
                            ValidationError(
                                message="Unknown graph relationship feature "
                                f"family: '{family}' (the pass is 1-hop only — "
                                "2-hop aggregates leak neighbours' future "
                                "labels and are deliberately not offered)",
                                location=f"graph_relationships[{gi}].features",
                                suggestion=(
                                    f"Did you mean '{suggestion}'?"
                                    if suggestion
                                    else "Valid: "
                                    + ", ".join(GRAPH_RELATIONSHIP_FAMILIES)
                                ),
                            )
                        )
                right_alias = grel.get("right") or grel.get("left")
                right_vars = (
                    (entity_map.get(right_alias) or {}).get("variables") or {}
                    if isinstance(right_alias, str)
                    else {}
                )
                for kind, expected in (("measures", "numeric"), ("shares", "boolean")):
                    cols = grel.get(kind)
                    if cols is None:
                        continue
                    if not isinstance(cols, list):
                        self.errors.append(
                            ValidationError(
                                message=f"Graph relationship '{kind}' must be a "
                                f"list (got: {type(cols).__name__})",
                                location=f"graph_relationships[{gi}].{kind}",
                            )
                        )
                        continue
                    for col in cols:
                        declared = (
                            right_vars.get(col, {}).get("type")
                            if isinstance(right_vars.get(col), dict)
                            else None
                        )
                        if right_vars and col not in right_vars:
                            suggestion = self._suggest_similar(
                                str(col), set(right_vars)
                            )
                            self.errors.append(
                                ValidationError(
                                    message=f"Graph relationship {kind} column "
                                    f"'{col}' is not a variable of "
                                    f"'{right_alias}'",
                                    location=f"graph_relationships[{gi}].{kind}",
                                    suggestion=(
                                        f"Did you mean '{suggestion}'?"
                                        if suggestion
                                        else None
                                    ),
                                )
                            )
                        elif declared is not None and declared != expected:
                            self.warnings.append(
                                ValidationWarning(
                                    message=f"Graph relationship {kind} column "
                                    f"'{col}' is declared '{declared}'; "
                                    f"{'neighbour_mean assumes a numeric column' if expected == 'numeric' else 'neighbour_share assumes a boolean column'}",
                                    location=f"graph_relationships[{gi}].{kind}",
                                )
                            )

        # Detect circular relationships
        if isinstance(relationships, list) and len(relationships) > 1:
            cycles = self._detect_cycles(relationships, entity_aliases)
            for cycle in cycles:
                self.warnings.append(
                    ValidationWarning(
                        message=f"Circular relationship detected: {' -> '.join(cycle)}. "
                        f"This may cause deep traversal with high max_depth.",
                        location="relationships",
                    )
                )

    def _validate_best_practices(self, config: Dict[str, Any]) -> None:
        """Check for best practices and common issues."""
        # Warn about very high max_depth
        max_depth = config.get("max_depth")
        if isinstance(max_depth, int) and max_depth > 5:
            self.warnings.append(
                ValidationWarning(
                    message=f"max_depth={max_depth} is very high and may cause performance issues",
                    location="max_depth",
                )
            )

        # Warn about many intervals
        intervals = config.get("intervals", [])
        if isinstance(intervals, list) and len(intervals) > 10:
            self.warnings.append(
                ValidationWarning(
                    message=f"{len(intervals)} intervals will generate many features",
                    location="intervals",
                )
            )

    @staticmethod
    def _is_valid_iso8601_duration(duration: str) -> bool:
        """Check if string is valid ISO 8601 duration."""
        if not duration or duration == "P":
            return False
        return ConfigValidator.ISO8601_DURATION_PATTERN.match(duration) is not None

    def _check_relationship_names(
        self, relationships: List[Any], entity_aliases: Set[str]
    ) -> None:
        """Relationship ``name`` rules and the parallel-relationship guard.

        The planner names aggregation CTEs and features by the relationship's
        naming alias (``name`` or the child alias). Two relationships between
        the same (parent, child) entity pair therefore collide unless each
        carries a distinct ``name:`` — and before v0.5.0 that collision was a
        *silent* collapse (the second relationship's features vanished). Make
        it loud: ambiguous pairs without distinct names are an ERROR.
        """
        seen_names: Dict[str, int] = {}
        pair_indexes: Dict[tuple[str, str], List[int]] = {}

        for i, rel in enumerate(relationships):
            if not isinstance(rel, dict):
                continue
            name = rel.get("name")
            if name is not None:
                if not isinstance(name, str) or not name:
                    self.errors.append(
                        ValidationError(
                            message="Relationship 'name' must be a non-empty string",
                            location=f"relationships[{i}].name",
                        )
                    )
                    continue
                if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", name):
                    self.errors.append(
                        ValidationError(
                            message=f"Relationship name '{name}' is not a valid "
                            "identifier (letters, digits, underscores; must not "
                            "start with a digit) — it becomes part of CTE and "
                            "feature names",
                            location=f"relationships[{i}].name",
                        )
                    )
                if name in entity_aliases:
                    self.errors.append(
                        ValidationError(
                            message=f"Relationship name '{name}' collides with an "
                            "entity alias; CTE names derived from it would be "
                            "ambiguous",
                            location=f"relationships[{i}].name",
                            suggestion="Pick a name distinct from every entity alias",
                        )
                    )
                if name in seen_names:
                    self.errors.append(
                        ValidationError(
                            message=f"Duplicate relationship name '{name}' "
                            f"(first used by relationships[{seen_names[name]}])",
                            location=f"relationships[{i}].name",
                        )
                    )
                else:
                    seen_names[name] = i

            parent = rel.get("parent", {})
            child = rel.get("child", {})
            parent_entity = parent.get("entity") if isinstance(parent, dict) else None
            child_entity = child.get("entity") if isinstance(child, dict) else None
            if parent_entity and child_entity:
                pair_indexes.setdefault((parent_entity, child_entity), []).append(i)

        for (parent_entity, child_entity), indexes in pair_indexes.items():
            if len(indexes) < 2:
                continue
            unnamed = [
                idx
                for idx in indexes
                if not isinstance(relationships[idx], dict)
                or not relationships[idx].get("name")
            ]
            if unnamed:
                self.errors.append(
                    ValidationError(
                        message=(
                            f"{len(indexes)} relationships between "
                            f"'{parent_entity}' and '{child_entity}' "
                            f"(relationships[{', '.join(str(x) for x in indexes)}]) "
                            "— parallel relationships between one entity pair "
                            "must each declare a distinct 'name:' or their "
                            "features would silently collide"
                        ),
                        location=(
                            f"relationships[{unnamed[0]}] "
                            f"({parent_entity} -> {child_entity})"
                        ),
                        suggestion=(
                            "Add a name to each, e.g.\n"
                            f"  - name: {child_entity}_as_role_a\n"
                            f"    parent: {{entity: {parent_entity}, ...}}\n"
                            f"    child:  {{entity: {child_entity}, ...}}"
                        ),
                    )
                )

    @staticmethod
    def _suggest_similar(
        value: str, candidates: Set[str], max_distance: int = 2
    ) -> Optional[str]:
        """Suggest similar string from candidates using Levenshtein distance."""
        if not candidates:
            return None

        def levenshtein_distance(s1: str, s2: str) -> int:
            """Calculate Levenshtein distance between two strings."""
            if len(s1) < len(s2):
                return levenshtein_distance(s2, s1)

            if len(s2) == 0:
                return len(s1)

            previous_row = range(len(s2) + 1)
            for i, c1 in enumerate(s1):
                current_row = [i + 1]
                for j, c2 in enumerate(s2):
                    insertions = previous_row[j + 1] + 1
                    deletions = current_row[j] + 1
                    substitutions = previous_row[j] + (c1 != c2)
                    current_row.append(min(insertions, deletions, substitutions))
                previous_row = current_row

            return previous_row[-1]

        best_match = None
        best_distance = max_distance + 1

        for candidate in candidates:
            distance = levenshtein_distance(value.lower(), candidate.lower())
            if distance < best_distance:
                best_distance = distance
                best_match = candidate

        return best_match if best_distance <= max_distance else None

    @staticmethod
    def _detect_cycles(
        relationships: List[Any], entity_aliases: Set[str]
    ) -> List[List[str]]:
        """Detect circular relationships using DFS.

        ``relationships`` arrives straight from parsed config, so individual
        entries are not guaranteed to be dicts; the ``isinstance`` guard below
        is a real runtime check, hence the deliberately loose ``List[Any]``.
        """
        # Build adjacency list
        graph: Dict[str, List[str]] = {alias: [] for alias in entity_aliases}

        for rel in relationships:
            if not isinstance(rel, dict):
                continue

            parent = rel.get("parent", {})
            child = rel.get("child", {})

            if isinstance(parent, dict) and isinstance(child, dict):
                parent_entity = parent.get("entity")
                child_entity = child.get("entity")

                if parent_entity and child_entity:
                    if parent_entity in graph and child_entity in graph:
                        graph[parent_entity].append(child_entity)

        # DFS to detect cycles
        def dfs(node: str, visited: Set[str], path: List[str]) -> Optional[List[str]]:
            if node in path:
                cycle_start = path.index(node)
                return path[cycle_start:] + [node]

            if node in visited:
                return None

            visited.add(node)
            path.append(node)

            for neighbor in graph.get(node, []):
                cycle = dfs(neighbor, visited, path)
                if cycle:
                    return cycle

            path.pop()
            return None

        cycles = []
        visited: Set[str] = set()

        for entity in entity_aliases:
            if entity not in visited:
                cycle = dfs(entity, visited, [])
                if cycle:
                    cycles.append(cycle)

        return cycles


def validate_config(config_path: str, mode: str = "strict") -> ValidationResult:
    """Validate a configuration file.

    Args:
        config_path: Path to YAML configuration file
        mode: Validation mode - "strict" or "permissive"

    Returns:
        ValidationResult with any errors and warnings

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML is malformed
    """
    with open(config_path) as f:
        config = yaml.safe_load(f) or {}

    validator = ConfigValidator(mode=mode)
    result = validator.validate(config)
    if result.is_valid:
        result.n_columns, warning = _plan_check(config_path, config)
        if warning is not None:
            result.warnings.append(warning)
    return result


def _needs_database_to_plan(config: Dict[str, Any]) -> bool:
    """True when planning this config could open a database connection.

    A ``role: categorical`` variable without a declared ``vocabulary`` is
    resolved from its PostgreSQL ``ENUM`` labels, which needs a connection.
    Validation never connects, so such a config is not planned here.
    """
    for entity in config.get("entities") or []:
        if not isinstance(entity, dict):
            continue
        variables = entity.get("variables")
        if not isinstance(variables, dict):
            continue
        for var_def in variables.values():
            if (
                isinstance(var_def, dict)
                and var_def.get("role") == "categorical"
                and not var_def.get("vocabulary")
            ):
                return True
    return False


def _plan_check(
    config_path: str, config: Dict[str, Any]
) -> Tuple[Optional[int], Optional[ValidationWarning]]:
    """Plan the config DB-free: count its columns, warn when there are none.

    The planner decides which columns a config yields; this asks it rather
    than restating its rules. The planning pass never connects to a database
    (a config that would need one is skipped) and never raises: a config the
    planner rejects is already covered by the validation errors, or by the
    error ``Featurizer`` itself raises.

    Args:
        config_path: Path to the YAML configuration file.
        config: The parsed configuration, already validated without errors.

    Returns:
        The number of planned feature columns (``None`` when the config was not
        planned), and a warning naming the cause when that number is zero.
    """
    if _needs_database_to_plan(config):
        return None, None

    from .featurizer import Featurizer

    try:
        featurizer = Featurizer(config_path, validate=False)
        n_columns = len(featurizer.feature_manifest)
        if n_columns:
            return n_columns, None
        target = featurizer.target
        skipped = (
            _timeline_skipped_transformers(
                target,
                featurizer.features.get(target.alias, ()),
                featurizer.transformations,
            )
            if target.temporal_ix is None
            else []
        )
    except Exception:  # noqa: BLE001 - planning is advisory here
        # The validation errors (or Featurizer's own) already cover a config the
        # planner rejects; log the traceback so a planner bug stays visible.
        logger.opt(exception=True).debug(
            "empty-matrix check skipped: planning {} raised", config_path
        )
        return None, None

    if skipped:
        message = (
            f"The planned feature matrix has zero feature columns. Entity "
            f"'{target.alias}' (the target) declares no temporal_ix, so the "
            f"transformers that need a timeline were skipped: "
            f"{', '.join(skipped)}. Add 'identity' to 'transformations' to pass "
            f"the target's variables and aggregates through, or declare "
            f"'temporal_ix' on '{target.alias}'."
        )
    else:
        message = (
            f"The planned feature matrix has zero feature columns: the query "
            f"selects only the identifiers of '{target.alias}'. Check "
            f"'transformations', 'aggregations' and the relationships."
        )
    return 0, ValidationWarning(message=message, location="transformations")


def _timeline_skipped_transformers(
    target: Any, features: Iterable[Any], transformations: Dict[str, Any]
) -> List[str]:
    """Names of the selected transformers that need a timeline ``target`` lacks.

    Each transformer is asked directly: it yields nothing on one of the
    target's planned features (its variables, and the aggregates its children
    bring), and something once the same entity is given a temporal index. That
    is the primitives' own rule, not a copy of it.

    Args:
        target: The undated target entity.
        features: The target's planned features, before its transformers.
        transformations: The selected transformers, by name.

    Returns:
        The transformer names, in selection order.
    """
    import copy

    from .primitives.abstractions import Id

    dated = copy.copy(target)
    dated.temporal_ix = Id(name="__featurizer_probe_timeline__", entity=dated)
    inputs = sorted(
        (f for f in features if getattr(f, "type", None) != "index"),
        key=lambda f: str(f.name),
    )
    skipped: List[str] = []
    for name, transformer in transformations.items():
        for feature in inputs:
            if not transformer(target, feature) and transformer(dated, feature):
                skipped.append(name)
                break
    return skipped
