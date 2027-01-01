# coding: utf-8

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Optional, Set, Tuple

if TYPE_CHECKING:  # pragma: no cover - typing only
    from collections import OrderedDict

    from .manifest import ManifestEntry
    from .sharding import ColumnGroupSharder, FeatureGroupTable, GroupedQueries

import pandas as pd
import yaml
from icecream import ic
from loguru import logger

from .boundary import DEFAULT_BOUNDARY, AsOfBoundary
from .categoricals import ROLE_CATEGORICAL, resolve_vocabulary
from .executor import (
    QueryExecutor,
    analyze_as_of_dates,
    apply_planner_tuning,
    jit_disabled,
)
from .planner import FeaturePlanner, PlannerResult
from .primitives import Entity, ERGraph, Feature, Variable
from .primitives.utils import (
    AggregationRegistry,
    TransformationRegistry,
    get_aggregations,
    get_transformers,
)
from .sql import SQLRenderer
from .validation import ALL_PRIMITIVES, ConfigValidator

DEFAULT_AGGREGATIONS = (
    "count",
    "mean",
    "sum",
    "stddev",
    "min",
    "max",
    "median",
    "nunique",
    "recency",
    "tenure",
)
DEFAULT_TRANSFORMATIONS = (
    "identity",
    "abs",
    "cum_sum",
    "day",
    "dow",
    "month",
    "lag_1",
    "lag_3",
    "lag_7",
    "rolling_mean_3",
    "rolling_std_7",
    "rolling_median_7",
    "rolling_iqr_7",
    "ema_7",
    "holt_winters_level_7",
    "holt_winters_trend_7",
    "pct_change_1",
)


class Featurizer:
    """
    PostgreSQL implementation of the DFS algorithm (adapted for temporal data sets).

    Coordinates configuration loading, feature planning, SQL rendering, and optional
    database execution.
    """

    def __init__(
        self,
        config_file: str,
        *,
        debug: bool = False,
        validate: bool = True,
        materialize_threshold: int | None = None,
        connection: Any = None,
    ) -> None:
        """Initialize Featurizer from a YAML configuration file.

        Args:
            config_file: Path to YAML configuration file
            debug: Enable debug logging with icecream. Can also be set via FEATURIZER_DEBUG env var.
            validate: Run enhanced validation checks (default: True)
            materialize_threshold: Column width above which an oversized
                non-target child CTE is materialized into TEMP-table shards
                (issue #7). Defaults to PostgreSQL's hard 1664-entry limit; lower
                it to materialize earlier (advanced / testing).
            connection: Optional psycopg connection used only to resolve a
                ``role: categorical`` direct variable's vocabulary from its
                PostgreSQL ``ENUM`` labels when no ``vocabulary`` is declared in
                the config. When omitted, one is opened from ``DATABASE_URL`` /
                ``PG*`` if any categorical actually needs it; a declared
                vocabulary needs no database (``query`` / ``--show-sql`` stay
                DB-free). The connection is never used to scan data.

        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config is missing required keys or has invalid values,
                or a ``role: categorical`` variable has neither a declared
                ``vocabulary`` nor an introspectable PostgreSQL ``ENUM``.
        """
        config = self._load_config(config_file, validate=validate)
        self._materialize_threshold = materialize_threshold

        self._debug_enabled: bool = debug or self._env_debug_enabled()
        if self._debug_enabled:
            ic.configureOutput(prefix="[Featurizer] ", includeContext=True)

        self.max_depth: int = config["max_depth"]
        self.intervals: List[str] = config["intervals"]
        # Point-in-time boundary mode: ``inclusive`` (default, ``<=``) keeps an
        # event dated exactly on the as_of_date knowable; ``exclusive`` (``<``)
        # treats it as not-yet-knowable. Validated in ConfigValidator.
        self.as_of_boundary: AsOfBoundary = config.get(
            "as_of_boundary", DEFAULT_BOUNDARY
        )

        # Paired cohort (issue #10): the column of the caller's as_of_dates
        # table that holds the target id. Absent -> the dense cohort, every
        # target row under every as-of date, rendered exactly as before.
        self.cohort_id_column: Optional[str] = (config.get("as_of_dates") or {}).get(
            "id_column"
        )

        self.graph: ERGraph = ERGraph(
            config["entities"],
            config["relationships"],
            config.get("spatial_relationships"),
            config.get("graph_relationships"),
        )
        self.target: Entity = self._get_entity(config["target"])

        # Resolve fixed vocabularies for the target's role: categorical direct
        # variables (declared list, else introspected ENUM) before planning so
        # the planner stays DB-free. Fails loud if a categorical can be neither.
        self._resolve_categorical_vocabularies(connection)

        # Primitive selection: config may override the active set; an absent or
        # null key applies the curated module defaults. An explicit empty list
        # suppresses that layer instead: `aggregations: []` builds zero
        # aggregation features, and `transformations: []` passes features
        # through unchanged — spelled as identity because the transform CTE
        # also feeds child aggregations, so a truly empty transformer set
        # would drop every feature column. `aggregations: all` (the string)
        # is the whole registry, custom aggregations included (issue #101).
        # Unknown names raise in get_* (and are caught earlier with
        # suggestions by the validator when validate=True).
        agg_names = config.get("aggregations")
        if agg_names is None:
            agg_names = DEFAULT_AGGREGATIONS
        elif agg_names == ALL_PRIMITIVES:
            agg_names = tuple(get_aggregations())
        tx_names = config.get("transformations")
        if tx_names is None:
            tx_names = DEFAULT_TRANSFORMATIONS
        elif not tx_names:
            tx_names = ("identity",)
        self.aggregations: AggregationRegistry = get_aggregations(agg_names)
        self.transformations: TransformationRegistry = get_transformers(tx_names)

        planner = FeaturePlanner(
            graph=self.graph,
            target_alias=self.target.alias,
            max_depth=self.max_depth,
            intervals=self.intervals,
            aggregations=self.aggregations,
            transformations=self.transformations,
            boundary=self.as_of_boundary,
            debug=self._debug_enabled,
            cohort_id_column=self.cohort_id_column,
            vocabulary_resolver=self._parent_vocabulary_resolver(connection),
        )
        try:
            self._plan: PlannerResult = planner.plan()
        finally:
            self._close_parent_vocabulary_connection()

        self.features: Dict[str, Set[Feature]] = {
            alias: set(features) for alias, features in self._plan.features.items()
        }
        self.ctes: List[str] = list(self._plan.ctes)
        self.joins: Dict[str, List[str]] = {
            alias: list(joins) for alias, joins in self._plan.joins.items()
        }

        self._renderer: SQLRenderer = SQLRenderer()
        self._executor: QueryExecutor = QueryExecutor()

    def _resolve_categorical_vocabularies(self, connection: Any) -> None:
        """Bake a fixed vocabulary onto each target ``role: categorical`` variable.

        Declared vocabularies need no database. If any categorical lacks one, a
        connection is required to read its PostgreSQL ``ENUM`` labels: the passed
        ``connection`` is used, else one is opened from ``DATABASE_URL`` / ``PG*``;
        if neither resolves, :func:`resolve_vocabulary` raises a loud, actionable
        error. The data is never scanned for distinct values (split-blind).
        """
        pending = [
            feature
            for feature in self.target.features
            if isinstance(feature, Variable) and feature.role == ROLE_CATEGORICAL
        ]
        if not pending:
            return

        needs_db = any(not var.vocabulary for var in pending)
        conn = connection
        own_connection: Any = None
        if needs_db and conn is None:
            own_connection = conn = self._maybe_env_connection()
        try:
            for var in pending:
                var.vocabulary = resolve_vocabulary(var, self.target, conn)
        finally:
            if own_connection is not None:
                own_connection.close()

    def _parent_vocabulary_resolver(self, connection: Any) -> Any:
        """The planner's resolver for a parent's transferred ``role: categorical``.

        Same priority as the target's (:func:`resolve_vocabulary`): the declared
        list, else the ENUM of the parent's own table. A connection is opened
        from the environment only when such a variable has no declared list,
        and closed once planning ends (ADR-0019).
        """
        self._own_vocabulary_connection: Any = None

        def resolve(variable: Variable) -> List[str]:
            entity = variable.entity
            if entity is None:
                raise ValueError(
                    f"Cannot resolve the vocabulary of role: categorical variable "
                    f"'{variable.name}': it is not attached to an entity."
                )
            conn = connection
            if conn is None and not variable.vocabulary:
                if self._own_vocabulary_connection is None:
                    self._own_vocabulary_connection = self._maybe_env_connection()
                conn = self._own_vocabulary_connection
            return resolve_vocabulary(variable, entity, conn)

        return resolve

    def _close_parent_vocabulary_connection(self) -> None:
        if self._own_vocabulary_connection is not None:
            self._own_vocabulary_connection.close()
            self._own_vocabulary_connection = None

    @staticmethod
    def _maybe_env_connection() -> Any:
        """A psycopg connection from the environment, or ``None`` if unconfigured.

        Mirrors the connection sourcing used by the Arrow/Parquet output paths
        (``DATABASE_URL`` / ``PG*``). Returns ``None`` rather than raising when no
        database is configured, so the caller can produce the precise
        declare-vocabulary-or-ENUM error instead of a generic connection error.
        """
        from .arrow import default_connection

        try:
            return default_connection()
        except RuntimeError:
            return None

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    @property
    def entities(self) -> Iterable[Entity]:
        """Return all entities in the graph."""
        return self.graph.entities.values()

    @property
    def relationships(self) -> List[Any]:
        """Return all relationships in the graph."""
        return self.graph.relationships

    @property
    def feature_manifest(self) -> "List[ManifestEntry]":
        """Map every output column to its full, untruncated intended name.

        One row per output feature column (in output order), each carrying the
        rendered ``column`` name, the human-readable ``label`` (recovered even
        when the 63-byte identifier cap truncated the column name), a
        ``truncated`` flag, the ``kind`` (``one_hot`` | ``variable`` |
        ``derived``), the owning ``entity``, and — for one-hot columns — the
        ``source_column`` and ``value`` they encode. Useful for human/partner
        labels, plot legends, and joining readable names back onto the matrix.
        """
        from .manifest import build_feature_manifest

        return build_feature_manifest(self._plan.target_output_features)

    def manifest_dataframe(self) -> "pd.DataFrame":
        """The feature manifest as a pandas DataFrame (table / plots / joins)."""
        from .manifest import manifest_dataframe

        return manifest_dataframe(self.feature_manifest)

    def manifest_matching(
        self, pattern: str, *, allow_empty: bool = False
    ) -> "List[ManifestEntry]":
        """Manifest entries whose full ``label`` matches a shell-style glob.

        Match against the **label**, never the physical column name: names
        longer than PostgreSQL's 63-byte identifier limit are hash-truncated
        from the tail, so a pattern targeting an inner fragment
        (``*(inspections.kw_*``) misses every truncated column. The label is
        the only lossless surface — ``definition`` inherits the parent's
        truncation and drops the interval, so windowed variants share one.

        Args:
            pattern: Glob matched against ``label``. Case-sensitive. ``_`` is a
                literal here (unlike SQL ``LIKE`` — see
                :func:`~featurizer.manifest.glob_to_like` if you are querying
                the persisted manifest table by hand).
            allow_empty: Return ``[]`` instead of raising when nothing matches.

        Returns:
            Matching entries in output order.

        Raises:
            LookupError: When nothing matches and ``allow_empty`` is False —
                a silently empty selection is the failure this helper exists to
                prevent. The message suggests near-miss labels.

        Example:
            >>> f.manifest_matching("*kw_rodent*")[0].column
            'CUM_SUM(facilities.MEAN(inspections.ABS(inspections.kw_rod~978dcf98'
        """
        from .manifest import filter_manifest

        return filter_manifest(self.feature_manifest, pattern, allow_empty=allow_empty)

    def columns_matching(self, pattern: str, *, allow_empty: bool = False) -> List[str]:
        """Physical column names whose full ``label`` matches a glob, in output order.

        The projection of :meth:`manifest_matching` onto the rendered column
        name — what you put in a ``select`` list, a feature-group definition, or
        a DataFrame projection.

        Building a triage ``feature_groups.definitions`` entry from physical
        names directly will abort the run on every truncated column ("matches no
        feature_groups.definitions glob"); resolve it here first::

            definitions = {"cardiac": f.columns_matching("*frecuencia_cardiaca*")}

        Args:
            pattern: Glob matched against ``label``. Case-sensitive.
            allow_empty: Return ``[]`` instead of raising when nothing matches.

        Returns:
            The rendered (possibly truncated) column names, in output order.

        Raises:
            LookupError: When nothing matches and ``allow_empty`` is False.
        """
        return [
            entry.column
            for entry in self.manifest_matching(pattern, allow_empty=allow_empty)
        ]

    @property
    def query(self) -> str:
        """Generate the single SQL query for this featurizer configuration.

        Raises:
            ValueError: If the configuration is too wide to render as one valid
                query — the ``<target>_transform`` CTE (or an intermediate CTE)
                would exceed PostgreSQL's 1664-entry target-list limit. Use
                :attr:`query_groups` / :meth:`to_parquet` / :meth:`to_arrow`
                (column-group sharding, issue #7) instead. The matrix is never
                silently truncated.
        """
        sharder = self._sharder()
        if not sharder.fits_single_group:
            n_groups = sharder.n_groups
            raise ValueError(
                f"Feature matrix for target '{self.target.alias}' is too wide for a "
                "single query: it exceeds PostgreSQL's 1664-entry target-list limit "
                f"and partitions into {n_groups} column groups. Use "
                "`.query_groups` (group_id -> SQL), `.to_parquet(dir)` (one Parquet "
                "per group), or `.to_arrow()` (list of tables); all groups re-join "
                "on (as_of_date, id). `.to_arrow`/`.to_parquet`/`.to_dataframe` also "
                "materialize any oversized child CTE automatically (issue #7). See "
                "docs/adr/0005-column-group-sharding.md."
            )
        return self._renderer.render(self._plan)

    def _sharder(
        self, *, max_columns_per_group: int | None = None
    ) -> "ColumnGroupSharder":
        """A ColumnGroupSharder for this plan honouring ``materialize_threshold``.

        ``max_columns_per_group`` overrides the default per-group column cap —
        used by :meth:`to_tables` to downshift the partition when the default
        cap would produce a heap row over PostgreSQL's ~8160-byte page limit.
        """
        from .sharding import (
            DEFAULT_MAX_COLUMNS_PER_GROUP,
            PG_MAX_TARGET_LIST,
            ColumnGroupSharder,
        )

        threshold = (
            self._materialize_threshold
            if self._materialize_threshold is not None
            else PG_MAX_TARGET_LIST
        )
        return ColumnGroupSharder(
            self._plan,
            max_columns_per_group=(
                max_columns_per_group
                if max_columns_per_group is not None
                else DEFAULT_MAX_COLUMNS_PER_GROUP
            ),
            materialize_threshold=threshold,
        )

    def _grouped(self) -> "GroupedQueries":
        """The grouped queries + any temp-table materialization preamble.

        A config that fits one valid query short-circuits to a single
        ``group_000`` equal to :attr:`query` (no preamble). A wide or
        oversized-child config returns the partitioned/rewritten group queries
        and, when a child CTE had to be materialized, the preamble on
        ``GroupedQueries.materialization`` (issue #7).
        """
        from collections import OrderedDict

        from .sharding import GroupedQueries

        sharder = self._sharder()
        sharder.warn_oversized()
        sharder.warn_plan_size()  # pre-flight PG planner-blowup prediction
        if sharder.fits_single_group:
            return GroupedQueries(
                queries=OrderedDict([("group_000", self._renderer.render(self._plan))]),
                key_columns=sharder.key_columns,
                fits_single=True,
                materialization=None,
            )
        return sharder.build()

    def _grouped_for_tables(
        self,
    ) -> "Tuple[GroupedQueries, OrderedDict[str, List[str]]]":
        """Grouped queries for :meth:`to_tables` + the matching column→group map.

        The CTAS path differs from the SELECT/fetch paths in one way: each
        group becomes a heap *table*, and a heap tuple must fit one 8 KiB page
        (~8160 bytes). A group that is a perfectly valid query (≤1664 output
        columns) can still fail ``create table … as`` with ``row is too big``
        once ~1000+ mostly fixed-width feature columns land on a page.
        Pre-flight: estimate every group's row width
        (:func:`~featurizer.sharding.estimate_heap_row_width` — 8 bytes per
        column + header + null bitmap); when any group exceeds
        :data:`~featurizer.sharding.HEAP_ROW_BUDGET_BYTES`, re-partition with a
        per-group cap sized to the budget instead of letting PostgreSQL fail.

        The returned mapping is the exact partition the queries were rendered
        from, so the manifest's ``feature_group`` tags always name a
        really-persisted table (see :meth:`_write_manifest_table`).
        """
        from collections import OrderedDict

        from .sharding import (
            HEAP_ROW_BUDGET_BYTES,
            GroupedQueries,
            estimate_heap_row_width,
            max_heap_safe_columns,
        )

        sharder = self._sharder()
        sharder.warn_oversized()
        sharder.warn_plan_size()
        n_keys = len(sharder.key_columns)
        groups = sharder.column_groups()
        oversized = {
            gid: estimate_heap_row_width(len(cols) + n_keys)
            for gid, cols in groups.items()
            if estimate_heap_row_width(len(cols) + n_keys) > HEAP_ROW_BUDGET_BYTES
        }
        if oversized:
            cap = max_heap_safe_columns(n_keys)
            worst_gid, worst_width = max(oversized.items(), key=lambda kv: kv[1])
            logger.warning(
                "to_tables heap-row pre-flight: {} of {} column group(s) "
                "estimate over the {}-byte page budget (worst: {} ≈ {} bytes; "
                "PostgreSQL rejects heap rows over ~8160 bytes with 'row is "
                "too big'). Re-partitioning with max {} feature columns per "
                "group — more, narrower tables; SELECT/fetch paths are "
                "unaffected.",
                len(oversized),
                len(groups),
                HEAP_ROW_BUDGET_BYTES,
                worst_gid,
                worst_width,
                cap,
            )
            sharder = self._sharder(max_columns_per_group=cap)
            groups = sharder.column_groups()

        if sharder.fits_single_group and len(groups) == 1:
            # Same short-circuit as _grouped(): one group, the plain query.
            grouped = GroupedQueries(
                queries=OrderedDict([("group_000", self._renderer.render(self._plan))]),
                key_columns=sharder.key_columns,
                fits_single=True,
                materialization=None,
            )
        else:
            # NOTE: also taken when the config fits a single *query* but
            # partitions into >1 groups (e.g. >cap output columns under 1664,
            # or the heap downshift above) — the persisted tables must follow
            # the partition or the manifest's feature_group tags would name
            # tables that were never written.
            grouped = sharder.build()
        return grouped, groups

    @property
    def query_groups(self) -> "OrderedDict[str, str]":
        """SQL for each column group: ``group_<NNN>`` -> self-contained query.

        Partitions the (possibly very wide) feature matrix into ordered column
        groups, each a valid query whose every CTE tuple is under PostgreSQL's
        1664-entry limit (issue #7). A config that fits in one query returns a
        single ``group_000`` entry equal to :attr:`query`. Every group leads
        with ``(as_of_date, <target id>)`` so the groups re-join into the full
        matrix.

        When an oversized non-target child CTE had to be materialized, these
        queries reference TEMP-table shards and **presuppose**
        :attr:`materialization_ddl` was executed first on the same session;
        :meth:`to_arrow` / :meth:`to_parquet` do that automatically.
        """
        return self._grouped().queries

    @property
    def materialization_ddl(self) -> List[str]:
        """The ``CREATE TEMP TABLE`` preamble (issue #7) that :attr:`query_groups`
        presupposes, or ``[]`` when no oversized child CTE needs materializing.

        Run these statements on the same connection/session before executing the
        grouped queries. :meth:`to_arrow` / :meth:`to_parquet` / :meth:`to_dataframe`
        run them for you.
        """
        mplan = self._grouped().materialization
        return list(mplan.ddl) if mplan is not None else []

    def to_dataframe(
        self, *, connection: Any = None, impute: bool = False, **impute_kwargs: Any
    ) -> pd.DataFrame:
        """Execute the query and return results as a DataFrame.

        Args:
            connection: An open psycopg connection to run on (required when the
                query references session ``TEMP`` tables — the integration
                harness). When ``None``, the fast single-query path uses
                ``records`` and the grouped/materialized path builds its own
                connection from the environment and closes it afterwards.
            impute: When True, run the opt-in imputation pass (count-like
                features → 0, measures left NULL unless ``measure_strategy`` is
                given, with ``<feature>__missing`` indicator columns). The
                default keeps the raw NULLs, since missingness is signal.
            **impute_kwargs: Forwarded to
                :func:`featurizer.imputation.impute_features`.

        A config that fits one valid query uses the fast (single-query) path; a
        wide or oversized-child config (issue #7) runs the column-group queries —
        and any TEMP-table materialization preamble — on one connection and
        re-joins them on ``(as_of_date, target_id)`` into the same indexed frame.
        Passing ``connection`` forces the one-connection path (so it can see
        session TEMP tables) regardless of width.

        Returns:
            DataFrame indexed by ['as_of_date', target_id]

        Raises:
            ValueError: If target entity doesn't define a primary ID
        """
        if self.target.id is None:
            raise ValueError(
                f"Target entity '{self.target.alias}' does not define a primary id."
            )
        grouped = self._grouped()
        if grouped.fits_single and connection is None:
            df = self._executor.to_dataframe(self.query, self.target.id.name)
        else:
            df = self._executor.to_dataframe_materialized(
                preamble_ddl=(
                    grouped.materialization.ddl
                    if grouped.materialization is not None
                    else []
                ),
                group_queries=grouped.queries,
                target_id=self.target.id.name,
                connection=connection,
                key_columns=grouped.key_columns,
            )
        if impute:
            from .imputation import guard_full_matrix_fit, impute_features

            # Engine path: this fits over the whole returned matrix, so gate the
            # leaky measure strategies (ADR-0001). The pure impute_features helper
            # stays ungated for callers that pre-split their own data.
            guard_full_matrix_fit(
                impute_kwargs.get("measure_strategy", "none"),
                allow_full_matrix_fit=bool(
                    impute_kwargs.pop("allow_full_matrix_fit", False)
                ),
                caller="to_dataframe",
            )
            df = impute_features(df, **impute_kwargs)
        return df

    def to_arrow(
        self,
        *,
        connection: Any = None,
        numeric_as_float: bool = True,
        impute: bool = False,
        **impute_kwargs: Any,
    ) -> "Any":
        """Execute the query and return Arrow output, no pandas hop.

        Streams the result out of PostgreSQL with binary ``COPY`` and decodes it
        into Arrow in bounded batches, so SQL NULLs are preserved as Arrow nulls
        (never coerced to ``NaN``), the full result set never materializes as
        Python objects or a pandas frame, and peak memory is the Arrow table
        plus one batch (#95). ``as_of_date`` and the target id are ordinary
        leading columns (no index), unlike :meth:`to_dataframe`.

        Sharding (issue #7): when the matrix fits in one query a single
        :class:`pyarrow.Table` is returned. When it is too wide for a single
        valid query (over PostgreSQL's 1664-entry target-list limit), an
        ``OrderedDict[str, pyarrow.Table]`` of column groups is returned instead
        — ``group_<NNN>`` -> table. Every group table leads with
        ``(as_of_date, <target id>)`` and the groups re-join on those keys to
        reconstruct the full matrix.

        Args:
            connection: An open psycopg connection to run ``COPY`` on. Required
                when the rendered query references session ``TEMP`` tables (the
                integration harness). When ``None``, a connection is built from
                ``DATABASE_URL`` / ``PG*`` and closed afterwards. A single
                connection is reused across all groups.
            numeric_as_float: Cast PostgreSQL ``numeric`` aggregate columns to
                ``float64`` (ML-ready, ``to_dataframe``-comparable). Set ``False``
                to keep exact ``decimal128``. NULLs are preserved either way.
            impute: When True, apply the Arrow-native imputation pass
                (:func:`featurizer.imputation.impute_arrow`) to each group:
                count-like features → 0, measures left null unless
                ``measure_strategy`` is given, with stable ``<feature>__missing``
                indicator columns. ``as_of_date`` and the target id are passed as
                ``key_columns`` and left untouched.
            **impute_kwargs: Forwarded to ``impute_arrow``. ``measure_strategy`` in
                ``{"mean","median"}`` additionally requires
                ``allow_full_matrix_fit=True`` (ADR-0001 leakage gate).

        Returns:
            A ``pyarrow.Table`` for a single-group config, otherwise an
            ``OrderedDict[str, pyarrow.Table]`` keyed by group id.

        Raises:
            ImportError: If pyarrow (the ``[parquet]`` extra) is not installed.
            ValueError: If the target entity does not define a primary id, or a
                leaky measure strategy is requested without the opt-in.
        """
        if self.target.id is None:
            raise ValueError(
                f"Target entity '{self.target.alias}' does not define a primary id."
            )
        groups = self._arrow_groups(
            connection=connection,
            numeric_as_float=numeric_as_float,
            impute=impute,
            **impute_kwargs,
        )
        if len(groups) == 1:
            # Single-group config: preserve the original single-Table contract.
            return next(iter(groups.values()))
        return groups

    def to_parquet(
        self,
        path: str,
        *,
        connection: Any = None,
        numeric_as_float: bool = True,
        impute: bool = False,
        **impute_kwargs: Any,
    ) -> None:
        """Execute the query and write the result to Parquet.

        All arguments (including the imputation contract and its ADR-0001
        leakage gate) behave exactly as in :meth:`to_arrow`. NULLs are written as
        Parquet nulls. Without ``impute``, each group is streamed to disk batch by
        batch and never held in memory. With ``impute``, each group is decoded
        into an Arrow table, imputed and written before the next group runs:
        the ``__missing`` indicators exist only for features with a NULL
        somewhere in the matrix, so the file's columns are unknown until its
        last row is read (#95).

        Sharding (issue #7): when the matrix fits in one query, a single Parquet
        file is written at ``path``. When it is too wide for one valid query,
        ``path`` is treated as a **directory** and one Parquet file per column
        group is written under it as ``group_<NNN>.parquet``. All group files
        re-join on ``(as_of_date, <target id>)`` to reconstruct the full matrix.

        Args:
            path: Destination ``.parquet`` file (single group) or output
                directory (multiple groups; created if absent).
            connection: See :meth:`to_arrow`.
            numeric_as_float: See :meth:`to_arrow`.
            impute: See :meth:`to_arrow`.
            **impute_kwargs: See :meth:`to_arrow`.

        Raises:
            ImportError: If pyarrow (the ``[parquet]`` extra) is not installed.
        """
        import pyarrow.parquet as pq  # pyright: ignore[reportMissingImports]

        if impute:
            self._guard_arrow_impute(impute_kwargs)
        grouped = self._grouped()
        sharded = len(grouped.queries) > 1
        if sharded:
            os.makedirs(path, exist_ok=True)

        def write(exporter: Any, conn: Any, gid: str, sql: str) -> None:
            out = os.path.join(path, f"{gid}.parquet") if sharded else path
            if impute:
                table = exporter.to_arrow(
                    sql, connection=conn, numeric_as_float=numeric_as_float
                )
                pq.write_table(self._impute_group(table, **impute_kwargs), out)
            else:
                exporter.write_parquet(
                    sql, out, connection=conn, numeric_as_float=numeric_as_float
                )

        self._export_groups(grouped, connection, write)
        if sharded:
            logger.info(
                "Wrote {} column-group Parquet files to {} (re-join on {}).",
                len(grouped.queries),
                path,
                ("as_of_date", self.target.id.name)
                if self.target.id
                else "(as_of_date,)",
            )

    def to_tables(
        self,
        schema: str,
        *,
        connection: Any = None,
        table_prefix: str | None = None,
        create_schema: bool = True,
    ) -> List["FeatureGroupTable"]:
        """Persist the feature matrix as triage-style feature-group tables.

        Writes each column group as a persistent table
        ``"<schema>"."<stem>_group_<NNN>"`` keyed on ``(as_of_date, <target id>)``,
        the feature-group contract triage-pg consumes (issue #7). A config that
        fits one query writes a single ``<stem>_group_000``; a wide or
        oversized-child config writes one table per column group, all re-joinable
        on the keys. The issue-#7 intermediate shards stay ephemeral ``TEMP``
        tables — only the final groups are persisted.

        Idempotent: each target table is ``DROP TABLE IF EXISTS`` + ``CREATE TABLE
        … AS`` so a re-run replaces it cleanly.

        Alongside the group tables, the feature manifest is persisted as
        ``"<schema>"."<stem>_manifest"`` — one row per output column (label,
        lineage, generated description, and the ``feature_group`` it landed
        in), joinable to the group tables by column name. The returned list
        contains the feature-group tables only, as before.

        Args:
            schema: Destination schema (created if absent unless
                ``create_schema=False``).
            connection: An open psycopg connection to write on. When supplied the
                caller owns the transaction (nothing is committed here — the
                integration harness verifies within its rolled-back transaction);
                when ``None`` a connection is built from the environment, committed
                so the tables persist, and closed.
            table_prefix: Table-name stem; defaults to the target alias
                (``stores`` -> ``stores_group_000``).
            create_schema: Run ``CREATE SCHEMA IF NOT EXISTS`` first.

        Returns:
            The ordered manifest of created :class:`FeatureGroupTable`s.

        Raises:
            ValueError: If the target entity does not define a primary id.
        """
        if self.target.id is None:
            raise ValueError(
                f"Target entity '{self.target.alias}' does not define a primary id."
            )
        from .arrow import default_connection
        from .sharding import FeatureGroupTable

        grouped, column_groups = self._grouped_for_tables()
        preamble = (
            grouped.materialization.ddl if grouped.materialization is not None else []
        )
        stem = table_prefix or self.target.alias
        keys = list(grouped.key_columns)

        own_connection = connection is None
        conn = connection if connection is not None else default_connection()
        tables: List["FeatureGroupTable"] = []
        try:
            # jit off from the preamble on (issue #53); a caller's value is put
            # back before their transaction goes on.
            with jit_disabled(conn):
                with conn.cursor() as cur:
                    if create_schema:
                        cur.execute(f'create schema if not exists "{schema}"')
                    for ddl in preamble:
                        cur.execute(ddl)
                analyze_as_of_dates(conn)  # planner-stats optimization (see executor)
                if own_connection:  # PLANNER_TUNING never reaches a caller's
                    apply_planner_tuning(conn)
                with conn.cursor() as cur:
                    for gid, sql in grouped.queries.items():
                        name = f'"{schema}"."{stem}_{gid}"'
                        cur.execute(f"drop table if exists {name}")
                        cur.execute(f"create table {name} as\n{sql}")
                        tables.append(
                            FeatureGroupTable(
                                name=name, group=gid, key_columns=list(keys)
                            )
                        )
                    self._write_manifest_table(cur, schema, stem, column_groups)
            if own_connection:
                conn.commit()
        finally:
            if own_connection:
                conn.close()
        logger.info(
            "Persisted {} feature-group table(s) + manifest to schema {!r} "
            "(re-join on {}).",
            len(tables),
            schema,
            tuple(keys),
        )
        return tables

    def _write_manifest_table(
        self,
        cur: Any,
        schema: str,
        stem: str,
        column_groups: "OrderedDict[str, List[str]]",
    ) -> None:
        """Persist the feature manifest as ``"<schema>"."<stem>_manifest"``.

        One row per output feature column, including which feature-group table
        the column landed in (``feature_group``, joinable back to the
        ``<stem>_group_<NNN>`` tables by column name). Same contracts as the
        group tables: idempotent DROP+CREATE, and the caller owns the
        transaction. Values are inserted parameterized — labels and definitions
        contain quotes and arbitrary SQL text.

        ``column_groups`` is the exact partition the group tables were written
        from (:meth:`_grouped_for_tables`) — never a freshly computed one, so
        the ``feature_group`` tags cannot drift from the persisted tables. A
        manifest column absent from the partition raises rather than being
        silently mis-tagged: triage consumes this table for lineage, and a
        wrong ``feature_group`` corrupts it downstream.
        """
        column_to_group: Dict[str, str] = {}
        for gid, names in column_groups.items():
            for column_name in names:
                column_to_group[column_name.replace('"', "")] = gid

        orphaned = [
            entry.column
            for entry in self.feature_manifest
            if entry.column not in column_to_group
        ]
        if orphaned:
            raise RuntimeError(
                f"Feature manifest column(s) map to no column group: "
                f"{orphaned[:5]!r}{' …' if len(orphaned) > 5 else ''} "
                f"(available groups: {', '.join(column_groups) or '(none)'}). "
                "Persisting would mis-tag feature_group in "
                f'"{schema}"."{stem}_manifest" and corrupt lineage for '
                "downstream consumers (triage joins on it). This is a "
                "featurizer bug — the manifest and the column partition must "
                "describe the same plan; please report it with your config."
            )

        name = f'"{schema}"."{stem}_manifest"'
        cur.execute(f"drop table if exists {name}")
        cur.execute(f"""
            create table {name} (
                "column_name"   text not null,
                "label"         text not null,
                "truncated"     boolean not null,
                "kind"          text not null,
                "entity"        text,
                "source_alias"  text,
                "depth"         integer not null,
                "parents"       text[] not null,
                "interval"      text,
                "source_column" text,
                "value"         text,
                "description"   text not null,
                "definition"    text,
                "feature_group" text not null
            )
            """)
        rows = [
            (
                entry.column,
                entry.label,
                entry.truncated,
                entry.kind,
                entry.entity,
                entry.source_alias,
                entry.depth,
                entry.parents,
                entry.interval,
                entry.source_column,
                entry.value,
                entry.description,
                entry.definition,
                column_to_group[entry.column],
            )
            for entry in self.feature_manifest
        ]
        if rows:
            cur.executemany(
                f"insert into {name} values "
                "(%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
                rows,
            )

    def _arrow_groups(
        self,
        *,
        connection: Any = None,
        numeric_as_float: bool = True,
        impute: bool = False,
        **impute_kwargs: Any,
    ) -> "OrderedDict[str, Any]":
        """Run every column group through the Arrow exporter on one connection.

        Always returns an ``OrderedDict`` (a single-group config yields one
        entry). Imputation, when requested, runs per group with the same
        ADR-0001 leakage gate as the single-query path; the gate is checked once
        up front so a leaky strategy is refused before any query runs.
        """
        from collections import OrderedDict as _OrderedDict

        if impute:
            self._guard_arrow_impute(impute_kwargs)
        tables: "OrderedDict[str, Any]" = _OrderedDict()

        def collect(exporter: Any, conn: Any, gid: str, sql: str) -> None:
            table = exporter.to_arrow(
                sql, connection=conn, numeric_as_float=numeric_as_float
            )
            if impute:
                table = self._impute_group(table, **impute_kwargs)
            tables[gid] = table

        self._export_groups(self._grouped(), connection, collect)
        return tables

    @staticmethod
    def _guard_arrow_impute(impute_kwargs: Dict[str, Any]) -> None:
        """Refuse a leaky measure strategy before any query runs (ADR-0001)."""
        from .imputation import guard_full_matrix_fit

        guard_full_matrix_fit(
            impute_kwargs.get("measure_strategy", "none"),
            allow_full_matrix_fit=bool(impute_kwargs.get("allow_full_matrix_fit")),
            caller="to_arrow",
        )

    def _export_groups(
        self,
        grouped: "GroupedQueries",
        connection: Any,
        export: Any,
    ) -> None:
        """Call ``export(exporter, conn, gid, sql)`` for every group, on one connection.

        Each group is exported before the next one runs, so a caller that writes
        a group out and drops it holds one group at a time.
        """
        from .arrow import ArrowExporter

        # Grouped queries + any TEMP-table materialization preamble (issue #7).
        # The single-group short-circuit + oversized warning live in _grouped().
        preamble = (
            grouped.materialization.ddl if grouped.materialization is not None else []
        )

        exporter = ArrowExporter()
        own_connection = connection is None
        conn = connection if connection is not None else exporter.open_connection()
        try:
            # Run the CREATE TEMP TABLE preamble first, on the *same* connection,
            # so the group queries' shard references resolve. The connection is
            # non-autocommit (default_connection / the harness), so ON COMMIT DROP
            # shards live for the whole transaction and drop when it closes.
            # jit off from the preamble on (issue #53); a caller's value is put
            # back before their transaction goes on.
            with jit_disabled(conn):
                if preamble:
                    with conn.cursor() as cur:
                        for ddl in preamble:
                            cur.execute(ddl)
                analyze_as_of_dates(conn)  # planner-stats optimization (see executor)
                if own_connection:  # PLANNER_TUNING never reaches a caller's
                    apply_planner_tuning(conn)

                for gid, sql in grouped.queries.items():
                    export(exporter, conn, gid, sql)
        finally:
            if own_connection:
                conn.close()

    def _impute_group(self, table: Any, **impute_kwargs: Any) -> Any:
        """Apply the Arrow imputation pass to one group's table.

        The leakage gate is already checked by :meth:`_guard_arrow_impute`; strip the
        consumed ``allow_full_matrix_fit`` flag so ``impute_arrow`` does not see
        an unexpected keyword.
        """
        from .imputation import impute_arrow

        kwargs = dict(impute_kwargs)
        kwargs.pop("allow_full_matrix_fit", None)
        assert self.target.id is not None  # guarded by callers
        return impute_arrow(
            table,
            key_columns=("as_of_date", self.target.id.name),
            **kwargs,
        )

    # ------------------------------------------------------------------ #
    # Internal helpers
    # ------------------------------------------------------------------ #

    def _get_entity(self, alias: str) -> Entity:
        """Get an entity by alias from the graph.

        Args:
            alias: Entity alias to look up

        Returns:
            Entity with the given alias

        Raises:
            ValueError: If entity with alias doesn't exist
        """
        entity = self.graph.entities.get(alias)
        if entity is None:
            raise ValueError(f"Unknown target entity alias '{alias}'.")
        return entity

    @staticmethod
    def _env_debug_enabled() -> bool:
        """Check if debug mode is enabled via environment variable."""
        value = os.getenv("FEATURIZER_DEBUG", "")
        return value.lower() in {"1", "true", "yes", "on"}

    @staticmethod
    def _load_config(config_file: str, validate: bool = True) -> Dict[str, Any]:
        """Load and validate configuration from YAML file.

        Args:
            config_file: Path to YAML configuration file
            validate: Run enhanced validation checks

        Returns:
            Validated configuration dictionary

        Raises:
            FileNotFoundError: If config file doesn't exist
            ValueError: If config is invalid or missing required keys
        """
        try:
            with open(config_file) as f:
                config = yaml.safe_load(f) or {}
        except FileNotFoundError as exc:
            raise FileNotFoundError(f"Config file not found: {config_file}") from exc
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in config file {config_file}") from exc

        # Run enhanced validation if enabled
        if validate:
            validator = ConfigValidator(mode="strict")
            result = validator.validate(config)

            if not result.is_valid:
                raise ValueError(
                    f"Configuration validation failed:\n{result.format_errors()}"
                )

            # Log warnings
            for warning in result.warnings:
                location = f"[{warning.location}] " if warning.location else ""
                logger.warning(f"{location}{warning.message}")

        # Backwards compatibility: Basic validation
        required_keys = {"target", "max_depth", "intervals", "entities"}
        missing = [key for key in required_keys if key not in config]
        if missing:
            raise ValueError(f"Config missing required keys: {', '.join(missing)}")

        if not isinstance(config["target"], str) or not config["target"].strip():
            raise ValueError("'target' must be a non-empty string.")

        if not isinstance(config["max_depth"], int) or config["max_depth"] < 1:
            raise ValueError("'max_depth' must be a positive integer.")

        if not isinstance(config["entities"], list) or not config["entities"]:
            raise ValueError("Config must declare at least one entity in 'entities'.")

        if not isinstance(config["intervals"], list):
            raise ValueError("'intervals' must be a list of interval strings.")

        relationships = config.get("relationships")
        if relationships is None:
            logger.debug(
                "No relationships defined in config; defaulting to empty list."
            )
            config["relationships"] = []
        elif not isinstance(relationships, list):
            raise ValueError("'relationships' must be a list when provided.")

        return config
