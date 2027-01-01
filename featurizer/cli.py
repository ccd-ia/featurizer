# coding: utf-8

"""Command-line interface for Featurizer.

Provides commands for discovering primitives, validating configs, and more.

Usage:
    python -m featurizer list-primitives [--type agg|transform|all] [--show-sql]
    python -m featurizer validate <config.yaml>
    python -m featurizer render --config <config.yaml> [--group group_000]
    python -m featurizer materialize --config <config.yaml> --schema <schema>
    python -m featurizer tui --config <config.yaml>          # featurizer[tui]
    python -m featurizer status --config <config.yaml> [--json]
    python -m featurizer runs list|show [--json]
    python -m featurizer query "<sql>" [--json]
    python -m featurizer actions list|run [--json]
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List, Optional

from .primitives.utils import (
    list_aggregations,
    list_transformations,
)
from .validation import validate_config

# Primitive metadata for documentation
AGGREGATION_DOCS: Dict[str, Dict[str, Any]] = {
    "sum": {
        "description": "Sum of all values",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "SUM(amount)",
        "temporal": True,
    },
    "min": {
        "description": "Minimum value",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "MIN(amount)",
        "temporal": True,
    },
    "max": {
        "description": "Maximum value",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "MAX(amount)",
        "temporal": True,
    },
    "mean": {
        "description": "Arithmetic mean (average)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG(amount)",
        "temporal": True,
    },
    "stddev": {
        "description": "Standard deviation",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "STDDEV(amount)",
        "temporal": True,
    },
    "variance": {
        "description": "Statistical variance",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "VARIANCE(amount)",
        "temporal": True,
    },
    "count": {
        "description": "Count of non-null values",
        "input_types": ["categorical", "index"],
        "output_type": "numeric",
        "sql_example": "COUNT(status)",
        "temporal": True,
    },
    "nunique": {
        "description": "Count of distinct values",
        "input_types": ["categorical", "index"],
        "output_type": "numeric",
        "sql_example": "COUNT(DISTINCT status)",
        "temporal": True,
    },
    "all": {
        "description": "True if all values are true (boolean AND)",
        "input_types": ["boolean"],
        "output_type": "boolean",
        "sql_example": "BOOL_AND(is_active)",
        "temporal": True,
    },
    "any": {
        "description": "True if any value is true (boolean OR)",
        "input_types": ["boolean"],
        "output_type": "boolean",
        "sql_example": "BOOL_OR(is_active)",
        "temporal": True,
    },
    "median": {
        "description": "Median value (50th percentile)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY amount)",
        "temporal": False,
    },
    "mode": {
        "description": "Most frequent value",
        "input_types": ["categorical"],
        "output_type": "categorical",
        "sql_example": "MODE() WITHIN GROUP (ORDER BY status)",
        "temporal": False,
    },
    "mean_deviation": {
        "description": "Average absolute deviation from the mean (two-pass subquery)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG(ABS(value - (SELECT AVG(value) ...)))",
        "temporal": False,
    },
    "skewness": {
        "description": "Measure of distribution asymmetry",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "((value - AVG(value)) / STDDEV(value))^3",
        "temporal": False,
    },
    "kurtosis": {
        "description": "Measure of distribution tailedness",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "((value - AVG(value)) / STDDEV(value))^4",
        "temporal": False,
    },
    "harmonic_mean": {
        "description": "Harmonic mean (for rates and ratios)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "COUNT(value) / SUM(1.0/value)",
        "temporal": False,
    },
    "geometric_mean": {
        "description": "Geometric mean (for growth rates)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "EXP(AVG(LOG(value)))",
        "temporal": False,
    },
    # Percentile aggregations
    "p10": {
        "description": "10th percentile",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.10) WITHIN GROUP (ORDER BY amount)",
        "temporal": False,
    },
    "p25": {
        "description": "25th percentile (first quartile)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY amount)",
        "temporal": False,
    },
    "p75": {
        "description": "75th percentile (third quartile)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY amount)",
        "temporal": False,
    },
    "p90": {
        "description": "90th percentile",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.90) WITHIN GROUP (ORDER BY amount)",
        "temporal": False,
    },
    "p95": {
        "description": "95th percentile",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY amount)",
        "temporal": False,
    },
    "p99": {
        "description": "99th percentile",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.99) WITHIN GROUP (ORDER BY amount)",
        "temporal": False,
    },
    # Distribution metrics
    "iqr": {
        "description": "Interquartile range (P75 - P25)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.75) WITHIN GROUP (ORDER BY amount) - PERCENTILE_CONT(0.25) WITHIN GROUP (ORDER BY amount)",
        "temporal": False,
    },
    "cv": {
        "description": "Coefficient of variation (STDDEV / MEAN)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "STDDEV(amount) / NULLIF(AVG(amount), 0)",
        "temporal": False,
    },
    "range": {
        "description": "Range (MAX - MIN)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "MAX(amount) - MIN(amount)",
        "temporal": True,
    },
    # Temporal metrics
    "event_rate": {
        "description": "Events per unit time",
        "input_types": ["categorical", "index"],
        "output_type": "numeric",
        "sql_example": "COUNT(*) / EXTRACT(EPOCH FROM MAX(ts) - MIN(ts))",
        "temporal": True,
    },
    "time_span": {
        "description": "Time span between first and last event",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "numeric",
        "sql_example": "EXTRACT(EPOCH FROM MAX(ts) - MIN(ts))",
        "temporal": True,
    },
    # Inter-event gap statistics
    "gap_mean": {
        "description": "Mean inter-event gap duration",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "numeric",
        "sql_example": "AVG(ts - LAG(ts) OVER (ORDER BY ts))",
        "temporal": True,
    },
    "gap_stddev": {
        "description": "Standard deviation of inter-event gaps",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "numeric",
        "sql_example": "STDDEV(ts - LAG(ts) OVER (ORDER BY ts))",
        "temporal": True,
    },
    "gap_min": {
        "description": "Minimum inter-event gap duration",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "numeric",
        "sql_example": "MIN(ts - LAG(ts) OVER (ORDER BY ts))",
        "temporal": True,
    },
    "gap_max": {
        "description": "Maximum inter-event gap duration",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "numeric",
        "sql_example": "MAX(ts - LAG(ts) OVER (ORDER BY ts))",
        "temporal": True,
    },
    "gap_cv": {
        "description": "Coefficient of variation of inter-event gaps",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "numeric",
        "sql_example": "STDDEV(gap) / NULLIF(AVG(gap), 0)",
        "temporal": True,
    },
    # Temporal patterns
    "burstiness": {
        "description": "Goh-Barabasi burstiness index (-1 to 1)",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "numeric",
        "sql_example": "(STDDEV(gap) - AVG(gap)) / NULLIF(STDDEV(gap) + AVG(gap), 0)",
        "temporal": True,
    },
    # Categorical distribution
    "entropy": {
        "description": "Shannon entropy of categorical distribution",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "-SUM(p * LN(p)) where p = COUNT(val) / SUM(COUNT(val))",
        "temporal": False,
    },
    "hhi": {
        "description": "Herfindahl-Hirschman Index (concentration measure)",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "SUM(p^2) where p = COUNT(val) / SUM(COUNT(val))",
        "temporal": False,
    },
    # Inequality
    "gini": {
        "description": "Gini coefficient (inequality measure, 0-1)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "2 * SUM(rank * val) / (n * SUM(val)) - (n+1)/n",
        "temporal": False,
    },
    # Sequence features
    "ngram_2_freq": {
        "description": "Bigram frequency distribution of categorical sequences; NULL counts as a state",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "COUNT(DISTINCT val || '->' || LEAD(val)) / COUNT(*)",
        "temporal": True,
    },
    "ngram_3_freq": {
        "description": "Trigram frequency distribution of categorical sequences; NULL counts as a state",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "COUNT(DISTINCT val || '->' || LEAD(val,1) || '->' || LEAD(val,2)) / COUNT(*)",
        "temporal": True,
    },
    "sequence_entropy": {
        "description": "Transition entropy of categorical sequences; NULL counts as a state",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "-SUM(p_ij * LN(p_ij)) over transition matrix",
        "temporal": True,
    },
    "longest_streak": {
        "description": "Longest consecutive streak of same value; NULL counts as a state",
        "input_types": ["categorical", "boolean"],
        "output_type": "numeric",
        "sql_example": "MAX(streak_length) using gaps-and-islands",
        "temporal": True,
    },
    "last_known": {
        "description": (
            "Last non-NULL value before the as-of date, on the child's timeline "
            "(opt-in: not in the default set)"
        ),
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": (
            "value of the row with row_number() over "
            "(partition by key order by event_ts desc, <tiebreak> desc) = 1"
        ),
        "temporal": True,
    },
    # As-of state
    "recency": {
        "description": "Days since the most recent event (aod - max event ts)",
        "input_types": ["index"],
        "output_type": "numeric",
        "sql_example": "aod.as_of_date - max(event_ts)",
        "temporal": True,
    },
    "tenure": {
        "description": "Days since the first observed event (age in system)",
        "input_types": ["index"],
        "output_type": "numeric",
        "sql_example": "aod.as_of_date - min(event_ts)",
        "temporal": True,
    },
    "age_in_system": {
        "description": "Alias of tenure: days since the first observed event",
        "input_types": ["index"],
        "output_type": "numeric",
        "sql_example": "aod.as_of_date - min(event_ts)",
        "temporal": True,
    },
    "inter_event_hazard_proxy": {
        "description": "Events per day over the observed lifespan (count / tenure)",
        "input_types": ["index"],
        "output_type": "numeric",
        "sql_example": "count(*) / (aod.as_of_date - min(event_ts))",
        "temporal": True,
    },
    # Distributional reductions
    "theil": {
        "description": "Theil-T inequality index over positive values",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG((x/mean) * LN(x/mean))",
        "temporal": True,
    },
    "trimmed_mean_10": {
        "description": "Mean of values within the 10th-90th percentile range",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG(x) WHERE x BETWEEN p10 AND p90",
        "temporal": True,
    },
    "median_absolute_deviation": {
        "description": "Robust spread: median(|x - median(x)|)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "percentile_cont(0.5) WITHIN GROUP (ORDER BY abs(x - median))",
        "temporal": True,
    },
    # Sequence / process-mining reductions
    "state_volatility": {
        "description": "Count of categorical value changes over time; NULL counts as a state",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "count(*) WHERE prev IS DISTINCT FROM curr",
        "temporal": True,
    },
    "transition_matrix_summary": {
        "description": "Number of distinct observed (prev -> curr) transitions; NULL counts as a state",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "count(DISTINCT (prev, curr))",
        "temporal": True,
    },
    "rework_count": {
        "description": "Count of consecutive repeats (self-loops, prev == curr); NULL counts as a state",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "count(*) WHERE prev = curr",
        "temporal": True,
    },
    "time_in_current_state": {
        "description": "Days since the most recent change of a categorical attribute; NULL counts as a state",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "aod.as_of_date - max(ts WHERE value changed)",
        "temporal": True,
    },
    "recurrence_interval": {
        "description": "Mean days between consecutive occurrences of the same state; NULL counts as a state",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "AVG(ts - LAG(ts) OVER (PARTITION BY value ORDER BY ts))",
        "temporal": True,
    },
    "markov_conditional_entropy": {
        "description": "First-order Markov entropy rate H(X_t | X_{t-1}) in nats; NULL counts as a state",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "-SUM(p(i,j) * LN(p(j|i))) over the transition matrix",
        "temporal": True,
    },
    "max_transition_prob": {
        "description": "Predictability: largest conditional transition probability; NULL counts as a state",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "MAX(freq / row_total) over the transition matrix",
        "temporal": True,
    },
    # Numeric-stream reductions
    "acf_1": {
        "description": "Lag-1 autocorrelation: corr(x_t, x_{t-1})",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "corr(x, LAG(x,1) OVER (ORDER BY ts))",
        "temporal": True,
    },
    "variance_ratio": {
        "description": "Variance ratio: var(value) / var(first difference)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "var_samp(x) / NULLIF(var_samp(x - LAG(x)), 0)",
        "temporal": True,
    },
    "cosinor_amplitude_weekly": {
        "description": "Weekly cosinor amplitude (sin/cos regression approximation)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "sqrt(regr_slope(x,sin)^2 + regr_slope(x,cos)^2)",
        "temporal": True,
    },
    # Two-window distributional drift (interval-only)
    "kl_drift": {
        "description": "KL divergence: recent vs prior-window category distribution",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "SUM(p_recent * LN(p_recent / p_baseline)) over shared support",
        "temporal": True,
    },
    "wasserstein_drift": {
        "description": "Quantile L1 drift: recent vs prior-window numeric distribution",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "|q10_r - q10_b| + |q50_r - q50_b| + |q90_r - q90_b|",
        "temporal": True,
    },
    # Predicate-driven (needs `predicates` on the variable config)
    "right_censoring_indicator": {
        "description": "1 if the terminal event has not occurred by t0 (censored)",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "(count(*) FILTER (WHERE col = 'terminal') = 0)::int",
        "temporal": True,
    },
    "cross_type_latency": {
        "description": "Mean seconds from an A-typed event to the next B-typed event",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "AVG(MIN(b.ts) - a.ts) for a=A-rows, b=next B-rows",
        "temporal": True,
    },
    "first_passage_time": {
        "description": "Days from the first event to the first 'target' state (else NULL)",
        "input_types": ["categorical"],
        "output_type": "numeric",
        "sql_example": "MIN(ts) FILTER (WHERE col = 'target') - MIN(ts)",
        "temporal": True,
    },
    # Spatial (needs spatial_ix {lat, lon} on the entity)
    "distance_travelled": {
        "description": "Total great-circle distance over consecutive events (m)",
        "input_types": ["index"],
        "output_type": "numeric",
        "sql_example": "SUM(haversine(lag(lat,lon), (lat,lon)))",
        "temporal": True,
    },
    "radius_of_gyration": {
        "description": "RMS great-circle distance of events from their centroid (m)",
        "input_types": ["index"],
        "output_type": "numeric",
        "sql_example": "sqrt(AVG(haversine(centroid, point)^2))",
        "temporal": True,
    },
    "spatial_std": {
        "description": "Degree-space dispersion: sqrt(var(lat) + var(lon))",
        "input_types": ["index"],
        "output_type": "numeric",
        "sql_example": "sqrt(var_samp(lat) + var_samp(lon))",
        "temporal": True,
    },
    "bbox_area": {
        "description": "Approximate latitude-corrected bounding-box area (m^2)",
        "input_types": ["index"],
        "output_type": "numeric",
        "sql_example": "(max(lat)-min(lat))*(max(lon)-min(lon))*cos(avg(lat))*111320^2",
        "temporal": True,
    },
}

# Category taxonomy for the aggregation registry. Transformers carry their
# "category" inline in TRANSFORMATION_DOCS; aggregations keep it in this separate
# map so the big AGGREGATION_DOCS dict stays focused on per-primitive SQL
# metadata. It drives the grouped primitives reference and the explorer's facet.
# Extend it when a new aggregation lands — tests/test_site_gen.py asserts full
# coverage, so an uncategorized aggregation fails loudly rather than silently
# falling back to "general".
AGGREGATION_CATEGORIES: Dict[str, str] = {
    # Basic reductions
    "sum": "basic",
    "min": "basic",
    "max": "basic",
    "mean": "basic",
    "stddev": "basic",
    "variance": "basic",
    "count": "basic",
    "nunique": "basic",
    # Boolean reductions
    "all": "boolean",
    "any": "boolean",
    # Ordered-set (percentiles / mode)
    "median": "ordered_set",
    "mode": "ordered_set",
    "p10": "ordered_set",
    "p25": "ordered_set",
    "p75": "ordered_set",
    "p90": "ordered_set",
    "p95": "ordered_set",
    "p99": "ordered_set",
    # Mean variants
    "harmonic_mean": "mean_variant",
    "geometric_mean": "mean_variant",
    "trimmed_mean_10": "mean_variant",
    # Statistical spread / shape
    "skewness": "statistical",
    "kurtosis": "statistical",
    "iqr": "statistical",
    "cv": "statistical",
    "range": "statistical",
    "mean_deviation": "statistical",
    "median_absolute_deviation": "statistical",
    "variance_ratio": "statistical",
    # Inequality / concentration / diversity indices
    "gini": "inequality",
    "theil": "inequality",
    "hhi": "inequality",
    "entropy": "inequality",
    # Distribution drift (recent vs prior window)
    "kl_drift": "drift",
    "wasserstein_drift": "drift",
    # Inter-event gap statistics
    "gap_mean": "gap",
    "gap_stddev": "gap",
    "gap_min": "gap",
    "gap_max": "gap",
    "gap_cv": "gap",
    # Temporal rates & spans
    "event_rate": "temporal",
    "time_span": "temporal",
    "recency": "temporal",
    "tenure": "temporal",
    "age_in_system": "temporal",
    "inter_event_hazard_proxy": "temporal",
    "last_known": "temporal",
    # Temporal patterns (burst / seasonality / autocorrelation)
    "burstiness": "temporal_pattern",
    "acf_1": "temporal_pattern",
    "cosinor_amplitude_weekly": "temporal_pattern",
    # Survival / time-to-event / censoring
    "first_passage_time": "survival",
    "right_censoring_indicator": "survival",
    "cross_type_latency": "survival",
    # Categorical sequence structure (n-gram / streak / entropy)
    "ngram_2_freq": "sequence",
    "ngram_3_freq": "sequence",
    "sequence_entropy": "sequence",
    "longest_streak": "sequence",
    # Categorical state dynamics (transitions / volatility / dwell time)
    "markov_conditional_entropy": "state_dynamics",
    "max_transition_prob": "state_dynamics",
    "transition_matrix_summary": "state_dynamics",
    "rework_count": "state_dynamics",
    "state_volatility": "state_dynamics",
    "recurrence_interval": "state_dynamics",
    "time_in_current_state": "state_dynamics",
    # Spatial (geospatial dispersion / movement)
    "bbox_area": "spatial",
    "distance_travelled": "spatial",
    "radius_of_gyration": "spatial",
    "spatial_std": "spatial",
}

# Fold the category into each doc entry so downstream readers (the CLI's
# list-primitives, the site's primitives reference, the explorer) see a uniform
# schema — matching the inline "category" transformers already carry.
for _agg_name, _agg_doc in AGGREGATION_DOCS.items():
    _agg_doc["category"] = AGGREGATION_CATEGORIES.get(_agg_name, "general")

TRANSFORMATION_DOCS: Dict[str, Dict[str, Any]] = {
    # Basic transformers
    "identity": {
        "description": "Pass-through (no transformation)",
        "input_types": ["numeric", "categorical", "text"],
        "output_type": "same",
        "sql_example": "column_name",
        "category": "basic",
    },
    "abs": {
        "description": "Absolute value",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "ABS(value)",
        "category": "math",
    },
    "exp": {
        "description": "Exponential (e^x)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "EXP(value)",
        "category": "math",
    },
    "ln": {
        "description": "Natural logarithm",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "LN(value)",
        "category": "math",
    },
    "log": {
        "description": "Base-10 logarithm",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "LOG(value)",
        "category": "math",
    },
    "sqrt": {
        "description": "Square root",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "SQRT(value)",
        "category": "math",
    },
    "cbrt": {
        "description": "Cube root",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "CBRT(value)",
        "category": "math",
    },
    "sign": {
        "description": "Sign of value (-1, 0, or 1)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "SIGN(value)",
        "category": "math",
    },
    "ceil": {
        "description": "Round up to nearest integer",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "CEIL(value)",
        "category": "math",
    },
    "floor": {
        "description": "Round down to nearest integer",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "FLOOR(value)",
        "category": "math",
    },
    "trunc": {
        "description": "Truncate decimal portion",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "TRUNC(value)",
        "category": "math",
    },
    "num_chars": {
        "description": "Character count in text",
        "input_types": ["text"],
        "output_type": "numeric",
        "sql_example": "CHAR_LENGTH(text)",
        "category": "text",
    },
    "num_words": {
        "description": "Whitespace-delimited word count",
        "input_types": ["text"],
        "output_type": "numeric",
        "sql_example": "(SELECT count(*) FROM regexp_split_to_table(text, '\\s+') t(w) WHERE w <> '')",
        "category": "text",
    },
    "num_sentences": {
        "description": "Sentence-terminator count (. ! ?)",
        "input_types": ["text"],
        "output_type": "numeric",
        "sql_example": "length(text) - length(regexp_replace(text, '[.!?]', '', 'g'))",
        "category": "text",
    },
    "avg_word_length": {
        "description": "Mean characters per word",
        "input_types": ["text"],
        "output_type": "numeric",
        "sql_example": "non_space_chars::numeric / nullif(num_words, 0)",
        "category": "text",
    },
    "caps_ratio": {
        "description": "Uppercase letters / all letters",
        "input_types": ["text"],
        "output_type": "numeric",
        "sql_example": "upper_letters::numeric / nullif(all_letters, 0)",
        "category": "text",
    },
    "digit_ratio": {
        "description": "Digits / all characters",
        "input_types": ["text"],
        "output_type": "numeric",
        "sql_example": "digit_chars::numeric / nullif(length(text), 0)",
        "category": "text",
    },
    "punct_ratio": {
        "description": "Punctuation / all characters",
        "input_types": ["text"],
        "output_type": "numeric",
        "sql_example": "punct_chars::numeric / nullif(length(text), 0)",
        "category": "text",
    },
    "exclamation_count": {
        "description": "Count of '!' characters",
        "input_types": ["text"],
        "output_type": "numeric",
        "sql_example": "length(text) - length(replace(text, '!', ''))",
        "category": "text",
    },
    "question_count": {
        "description": "Count of '?' characters",
        "input_types": ["text"],
        "output_type": "numeric",
        "sql_example": "length(text) - length(replace(text, '?', ''))",
        "category": "text",
    },
    "unique_word_ratio": {
        "description": "Distinct words / total words (type-token ratio)",
        "input_types": ["text"],
        "output_type": "numeric",
        "sql_example": "distinct_words::numeric / nullif(num_words, 0)",
        "category": "text",
    },
    # Date transformers
    "day": {
        "description": "Day of month (1-31)",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'DD')",
        "category": "date",
    },
    "dow": {
        "description": "ISO day of week (1=Monday to 7=Sunday)",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'ID')",
        "category": "date",
    },
    "dom": {
        "description": "Day of month (DD format)",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'DD')",
        "category": "date",
    },
    "doy": {
        "description": "Day of year (1-366)",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'DDD')",
        "category": "date",
    },
    "year": {
        "description": "Four-digit year",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'YYYY')",
        "category": "date",
    },
    "month": {
        "description": "Month number (1-12)",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'MM')",
        "category": "date",
    },
    "hour": {
        "description": "Hour (0-23)",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'HH24')",
        "category": "date",
    },
    "quarter": {
        "description": "Quarter of year (1-4)",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'Q')",
        "category": "date",
    },
    "week": {
        "description": "Week of month",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'W')",
        "category": "date",
    },
    "week_of_year": {
        "description": "Week of year (1-53)",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'WW')",
        "category": "date",
    },
    "century": {
        "description": "Century number",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'CC')",
        "category": "date",
    },
    "tz": {
        "description": "Time zone abbreviation",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'TZ')",
        "category": "date",
    },
    "tz_offset": {
        "description": "Time zone offset",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "categorical",
        "sql_example": "TO_CHAR(date, 'OF')",
        "category": "date",
    },
    # Binning transformers
    "hourly_bin": {
        "description": "Bin hours into time-of-day categories",
        "input_types": ["date", "timestamp"],
        "output_type": "categorical",
        "sql_example": "CASE WHEN hour < 5 THEN 'night' ... END",
        "category": "binning",
    },
    "daily_bin": {
        "description": "Bin days into weekday/weekend",
        "input_types": ["date", "timestamp"],
        "output_type": "categorical",
        "sql_example": "CASE WHEN dow < 6 THEN 'weekday' ELSE 'weekend' END",
        "category": "binning",
    },
    # Cyclical transformers
    "cyclic_hour": {
        "description": "Hour as sin/cos pair for cyclical encoding",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "numeric",
        "sql_example": "SIN(hour * 2*PI/24), COS(hour * 2*PI/24)",
        "category": "cyclical",
    },
    "cyclic_month": {
        "description": "Month as sin/cos pair for cyclical encoding",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "numeric",
        "sql_example": "SIN((month-1) * 2*PI/12), COS((month-1) * 2*PI/12)",
        "category": "cyclical",
    },
    "cyclic_day": {
        "description": "Day of week as sin/cos pair for cyclical encoding",
        "input_types": ["date", "timestamp", "index"],
        "output_type": "numeric",
        "sql_example": "SIN(dow * 2*PI/7), COS(dow * 2*PI/7)",
        "category": "cyclical",
    },
    # Cumulative window functions
    "cum_sum": {
        "description": "Cumulative sum over time",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "SUM(value) OVER (PARTITION BY id ORDER BY date)",
        "category": "cumulative",
        "requires_temporal": True,
    },
    "cum_mean": {
        "description": "Cumulative mean over time",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG(value) OVER (PARTITION BY id ORDER BY date)",
        "category": "cumulative",
        "requires_temporal": True,
    },
    "cum_max": {
        "description": "Cumulative maximum over time",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "MAX(value) OVER (PARTITION BY id ORDER BY date)",
        "category": "cumulative",
        "requires_temporal": True,
    },
    "cum_min": {
        "description": "Cumulative minimum over time",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "MIN(value) OVER (PARTITION BY id ORDER BY date)",
        "category": "cumulative",
        "requires_temporal": True,
    },
    "cum_count": {
        "description": "Cumulative count over time",
        "input_types": ["categorical", "index"],
        "output_type": "numeric",
        "sql_example": "COUNT(value) OVER (PARTITION BY id ORDER BY date)",
        "category": "cumulative",
        "requires_temporal": True,
    },
    # Value access
    "first": {
        "description": "First value in partition",
        "input_types": ["categorical", "index", "numeric", "date"],
        "output_type": "same",
        "sql_example": "FIRST_VALUE(value) OVER (PARTITION BY id ORDER BY date)",
        "category": "window",
        "requires_temporal": True,
    },
    "last": {
        "description": "Last value in partition",
        "input_types": ["categorical", "index", "numeric"],
        "output_type": "same",
        "sql_example": "LAST_VALUE(value) OVER (PARTITION BY id ORDER BY date)",
        "category": "window",
        "requires_temporal": True,
    },
    "previous": {
        "description": "Previous row's value",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "LAG(value) OVER (PARTITION BY id ORDER BY date)",
        "category": "window",
        "requires_temporal": True,
    },
    "diff": {
        "description": "Difference from previous value",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "value - LAG(value) OVER (...)",
        "category": "window",
        "requires_temporal": True,
    },
    "time_since_previous": {
        "description": "Time elapsed since previous record",
        "input_types": ["date", "timestamp"],
        "output_type": "date",
        "sql_example": "date - LAG(date) OVER (...)",
        "category": "window",
        "requires_temporal": True,
    },
    # Distribution functions
    "cdf": {
        "description": "Cumulative distribution function value",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "CUME_DIST() OVER (PARTITION BY id ORDER BY value)",
        "category": "distribution",
        "requires_temporal": True,
    },
    "percent_rank": {
        "description": "Relative rank as percentage (0-1)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENT_RANK() OVER (PARTITION BY id ORDER BY value)",
        "category": "distribution",
        "requires_temporal": True,
    },
    "ntile": {
        "description": "Divide into N equal groups (default: 5)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "NTILE(5) OVER (PARTITION BY id ORDER BY value)",
        "category": "distribution",
        "requires_temporal": True,
    },
    # Lag transformers
    "lag_1": {
        "description": "Value from 1 period ago",
        "input_types": ["numeric", "categorical", "date", "timestamp", "index"],
        "output_type": "same",
        "sql_example": "LAG(value, 1) OVER (PARTITION BY id ORDER BY date)",
        "category": "lag",
        "requires_temporal": True,
    },
    "lag_3": {
        "description": "Value from 3 periods ago",
        "input_types": ["numeric", "categorical", "date", "timestamp", "index"],
        "output_type": "same",
        "sql_example": "LAG(value, 3) OVER (PARTITION BY id ORDER BY date)",
        "category": "lag",
        "requires_temporal": True,
    },
    "lag_7": {
        "description": "Value from 7 periods ago",
        "input_types": ["numeric", "categorical", "date", "timestamp", "index"],
        "output_type": "same",
        "sql_example": "LAG(value, 7) OVER (PARTITION BY id ORDER BY date)",
        "category": "lag",
        "requires_temporal": True,
    },
    # Rolling statistics
    "rolling_mean_3": {
        "description": "3-period rolling mean",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG(value) OVER (... ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)",
        "category": "rolling",
        "requires_temporal": True,
    },
    "rolling_mean_7": {
        "description": "7-period rolling mean",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG(value) OVER (... ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)",
        "category": "rolling",
        "requires_temporal": True,
    },
    "rolling_mean_14": {
        "description": "14-period rolling mean",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG(value) OVER (... ROWS BETWEEN 13 PRECEDING AND CURRENT ROW)",
        "category": "rolling",
        "requires_temporal": True,
    },
    "rolling_std_3": {
        "description": "3-period rolling standard deviation",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "STDDEV(value) OVER (... ROWS BETWEEN 2 PRECEDING AND CURRENT ROW)",
        "category": "rolling",
        "requires_temporal": True,
    },
    "rolling_std_7": {
        "description": "7-period rolling standard deviation",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "STDDEV(value) OVER (... ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)",
        "category": "rolling",
        "requires_temporal": True,
    },
    "rolling_std_14": {
        "description": "14-period rolling standard deviation",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "STDDEV(value) OVER (... ROWS BETWEEN 13 PRECEDING AND CURRENT ROW)",
        "category": "rolling",
        "requires_temporal": True,
    },
    "rolling_median_5": {
        "description": "5-period rolling median",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY value) OVER (...)",
        "category": "rolling",
        "requires_temporal": True,
    },
    "rolling_median_7": {
        "description": "7-period rolling median",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.5) WITHIN GROUP (ORDER BY value) OVER (...)",
        "category": "rolling",
        "requires_temporal": True,
    },
    "rolling_iqr_7": {
        "description": "7-period rolling interquartile range (P75 - P25)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.75) - PERCENTILE_CONT(0.25) OVER (...)",
        "category": "rolling",
        "requires_temporal": True,
    },
    "rolling_iqr_14": {
        "description": "14-period rolling interquartile range",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENTILE_CONT(0.75) - PERCENTILE_CONT(0.25) OVER (...)",
        "category": "rolling",
        "requires_temporal": True,
    },
    # Exponential moving average
    "ema_7": {
        "description": "7-period exponential moving average",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "SUM(value * EXP(decay * t)) / SUM(EXP(decay * t)) OVER (...)",
        "category": "ema",
        "requires_temporal": True,
    },
    "ema_14": {
        "description": "14-period exponential moving average",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "SUM(value * EXP(decay * t)) / SUM(EXP(decay * t)) OVER (...)",
        "category": "ema",
        "requires_temporal": True,
    },
    # Holt-Winters
    "holt_winters_level_7": {
        "description": "7-period Holt-Winters level (smoothed average)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG(value) OVER (... ROWS BETWEEN 6 PRECEDING AND CURRENT ROW)",
        "category": "holt_winters",
        "requires_temporal": True,
    },
    "holt_winters_level_14": {
        "description": "14-period Holt-Winters level",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG(value) OVER (... ROWS BETWEEN 13 PRECEDING AND CURRENT ROW)",
        "category": "holt_winters",
        "requires_temporal": True,
    },
    "holt_winters_trend_7": {
        "description": "7-period Holt-Winters trend (slope)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "REGR_SLOPE(value, time) OVER (...)",
        "category": "holt_winters",
        "requires_temporal": True,
    },
    "holt_winters_trend_14": {
        "description": "14-period Holt-Winters trend",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "REGR_SLOPE(value, time) OVER (...)",
        "category": "holt_winters",
        "requires_temporal": True,
    },
    # Percentage change
    "pct_change_1": {
        "description": "Percentage change from 1 period ago",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "(value - LAG(value, 1)) / LAG(value, 1)",
        "category": "pct_change",
        "requires_temporal": True,
    },
    "pct_change_3": {
        "description": "Percentage change from 3 periods ago",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "(value - LAG(value, 3)) / LAG(value, 3)",
        "category": "pct_change",
        "requires_temporal": True,
    },
    # Boolean checks
    "is_null": {
        "description": "Check if value is null",
        "input_types": ["numeric", "categorical", "date"],
        "output_type": "boolean",
        "sql_example": "(value IS NULL)",
        "category": "boolean",
    },
    "in_array": {
        "description": "Check if value is in array",
        "input_types": ["numeric", "categorical", "date"],
        "output_type": "boolean",
        "sql_example": "value = ANY(ARRAY[...])",
        "category": "boolean",
    },
    # Population window transformers
    "cross_entity_zscore": {
        "description": "Z-score normalized across all entities in the population",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "(value - AVG(value) OVER ()) / NULLIF(STDDEV(value) OVER (), 0)",
        "category": "population_window",
        "requires_temporal": False,
    },
    "cross_entity_percentile": {
        "description": "Percentile rank across all entities in the population",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "PERCENT_RANK() OVER (ORDER BY value)",
        "category": "population_window",
        "requires_temporal": False,
    },
    # Change-point detection
    "mean_shift_ratio_7": {
        "description": "Ratio of recent 7-period mean to overall mean (change-point detection)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG(value) OVER (... ROWS 6 PRECEDING) / NULLIF(AVG(value) OVER (), 0)",
        "category": "change_point",
        "requires_temporal": True,
    },
    "mean_shift_ratio_14": {
        "description": "Ratio of recent 14-period mean to overall mean (change-point detection)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "AVG(value) OVER (... ROWS 13 PRECEDING) / NULLIF(AVG(value) OVER (), 0)",
        "category": "change_point",
        "requires_temporal": True,
    },
    "cusum": {
        "description": "CUSUM: cumulative sum of deviations from target mean",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "SUM(value - target_mean) OVER (PARTITION BY id ORDER BY date)",
        "category": "change_point",
        "requires_temporal": True,
    },
    # Higher-order differences and running product
    "diff2": {
        "description": "Second difference (acceleration): x - 2*lag1 + lag2",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "value - 2*LAG(value,1) OVER w + LAG(value,2) OVER w",
        "category": "window",
        "requires_temporal": True,
    },
    "diff3": {
        "description": "Third difference (jerk): x - 3*lag1 + 3*lag2 - lag3",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "value - 3*LAG(value,1) + 3*LAG(value,2) - LAG(value,3) OVER w",
        "category": "window",
        "requires_temporal": True,
    },
    "cumprod": {
        "description": "Running product via log-sum-exp (positive series only)",
        "input_types": ["numeric"],
        "output_type": "numeric",
        "sql_example": "exp(sum(ln(value)) OVER (PARTITION BY id ORDER BY date))",
        "category": "cumulative",
        "requires_temporal": True,
    },
}


def list_primitives_command(args: argparse.Namespace) -> int:
    """List available primitives."""
    # Import for side effects: populates the aggregation/transformer registries.
    from . import primitives

    _ = primitives  # referenced so the import is not flagged as unused

    show_all = args.type == "all"
    show_agg = show_all or args.type == "agg"
    show_transform = show_all or args.type == "transform"

    if show_agg:
        aggs = list(list_aggregations())
        print(f"\n{'=' * 60}")
        print(f"AGGREGATION PRIMITIVES ({len(aggs)} available)")
        print(f"{'=' * 60}")

        if args.category:
            # Group by whether they support temporal intervals
            temporal = [
                a for a in aggs if AGGREGATION_DOCS.get(a, {}).get("temporal", False)
            ]
            non_temporal = [
                a
                for a in aggs
                if not AGGREGATION_DOCS.get(a, {}).get("temporal", False)
            ]

            if temporal:
                print("\n  Temporal (support interval windows):")
                for name in sorted(temporal):
                    _print_primitive(
                        name, AGGREGATION_DOCS.get(name, {}), args.show_sql
                    )
            if non_temporal:
                print("\n  Non-temporal:")
                for name in sorted(non_temporal):
                    _print_primitive(
                        name, AGGREGATION_DOCS.get(name, {}), args.show_sql
                    )
        else:
            for name in aggs:
                _print_primitive(name, AGGREGATION_DOCS.get(name, {}), args.show_sql)

    if show_transform:
        transforms = list(list_transformations())
        print(f"\n{'=' * 60}")
        print(f"TRANSFORMATION PRIMITIVES ({len(transforms)} available)")
        print(f"{'=' * 60}")

        if args.category:
            # Group by category
            categories: Dict[str, List[str]] = {}
            for name in transforms:
                cat = TRANSFORMATION_DOCS.get(name, {}).get("category", "other")
                categories.setdefault(cat, []).append(name)

            category_order = [
                "basic",
                "math",
                "text",
                "date",
                "binning",
                "cyclical",
                "cumulative",
                "window",
                "distribution",
                "lag",
                "rolling",
                "ema",
                "holt_winters",
                "pct_change",
                "boolean",
                "population_window",
                "change_point",
                "other",
            ]
            for cat in category_order:
                if cat in categories:
                    print(f"\n  {cat.upper().replace('_', ' ')}:")
                    for name in sorted(categories[cat]):
                        _print_primitive(
                            name, TRANSFORMATION_DOCS.get(name, {}), args.show_sql
                        )
        else:
            for name in transforms:
                _print_primitive(name, TRANSFORMATION_DOCS.get(name, {}), args.show_sql)

    print()
    return 0


def _print_primitive(name: str, doc: Dict[str, Any], show_sql: bool) -> None:
    """Print a single primitive's information."""
    desc = doc.get("description", "No description available")
    inputs = doc.get("input_types", ["unknown"])
    requires_temporal = doc.get("requires_temporal", False)

    temporal_marker = " [T]" if requires_temporal else ""
    input_str = ", ".join(inputs)

    print(f"    {name:<25} {desc}{temporal_marker}")
    print(f"      {'':25} inputs: {input_str}")

    if show_sql:
        sql = doc.get("sql_example", "N/A")
        print(f"      {'':25} SQL: {sql}")


def validate_command(args: argparse.Namespace) -> int:
    """Validate a configuration file."""
    try:
        result = validate_config(args.config)

        if result.is_valid:
            print(f"Configuration is valid: {args.config}")
            if result.n_columns is not None:
                print(f"Planned feature columns: {result.n_columns:,}")
            if result.warnings:
                print(f"\nWarnings ({len(result.warnings)}):")
                for w in result.warnings:
                    loc = f"[{w.location}] " if w.location else ""
                    print(f"  {loc}{w.message}")
            return 0
        else:
            print(result.format_errors())
            return 1
    except FileNotFoundError:
        print(f"Error: Config file not found: {args.config}")
        return 1
    except Exception as e:
        print(f"Error: {e}")
        return 1


def render_command(args: argparse.Namespace) -> int:
    """Print the generated SQL: the single query, or one column group."""
    from .featurizer import Featurizer

    featurizer = Featurizer(args.config)
    if args.group is None:
        try:
            print(featurizer.query)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            print(
                "  The matrix is too wide for one query; pick a group with "
                "--group (see `featurizer status` for the group count).",
                file=sys.stderr,
            )
            return 1
        return 0
    groups = featurizer.query_groups
    if args.group not in groups:
        print(
            f"Error: no column group {args.group!r}; this config has: "
            + ", ".join(groups),
            file=sys.stderr,
        )
        return 1
    print(groups[args.group])
    return 0


def materialize_command(args: argparse.Namespace) -> int:
    """Write the feature-group tables and the manifest into a schema."""
    from .featurizer import Featurizer

    featurizer = Featurizer(args.config)
    stem = args.table_prefix or featurizer.target.alias
    try:
        tables = featurizer.to_tables(args.schema, table_prefix=args.table_prefix)
    except RuntimeError as exc:  # no database configured (see arrow.default_connection)
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    for table in tables:
        print(table.name)
    print(f'"{args.schema}"."{stem}_manifest"')
    return 0


# ---------------------------------------------------------------- cockpit
#
# The five verbs below and ``tui`` are two renderings of one thing. The shell
# reads the adapters in :mod:`featurizer.tui.adapters`; these print what those
# same adapters return, as a table for a terminal or as JSON for an agent.
# ``lynkeus.commands`` are plain functions rather than a CLI framework's
# decorators precisely so an argparse project can wire them like this.
#
# ``featurizer.tui`` imports Textual and lynkeus, which the ``tui`` extra only
# installs on Python 3.12 or newer; ``import featurizer`` never touches it.


def _cockpit() -> Any:
    """The ``featurizer.tui`` package, or ``None`` after saying what to install."""
    try:
        from . import tui
    except ImportError as exc:
        print(
            "The cockpit is not installed: install featurizer[tui] on Python 3.12 "
            f"or newer ({exc})",
            file=sys.stderr,
        )
        return None
    return tui


def tui_command(args: argparse.Namespace) -> int:
    """Open the terminal cockpit on one config."""
    tui = _cockpit()
    if tui is None:
        return 2
    tui.build_app(
        args.config, schema=args.schema, poll_seconds=args.poll, parser=build_parser()
    ).run()
    return 0


def status_command(args: argparse.Namespace) -> int:
    """Print the config's facts and the database's answers."""
    tui = _cockpit()
    if tui is None:
        return 2
    from lynkeus import commands

    project = tui.Project(args.config, tui.source_for(), schema=args.schema)
    commands.status(tui.FeaturizerStatus(project), json_out=args.json)
    return 0


def runs_command(args: argparse.Namespace) -> int:
    """List or show the materializations found in the database."""
    tui = _cockpit()
    if tui is None:
        return 2
    from lynkeus import commands

    runs = tui.FeaturizerRuns(tui.source_for(), args.schema)
    if args.runs_command == "list":
        commands.runs_list(runs, args.limit, json_out=args.json)
        return 0
    try:
        commands.runs_show(runs, args.run, json_out=args.json)
    except KeyError as exc:
        print(f"Error: {exc.args[0]}", file=sys.stderr)
        return 1
    return 0


def query_command(args: argparse.Namespace) -> int:
    """Run one read-only statement and print its rows."""
    tui = _cockpit()
    if tui is None:
        return 2
    from lynkeus import commands

    result = commands.query(tui.source_for(), args.sql, json_out=args.json)
    # A failed statement is reported by the command function and must not look
    # like an empty result set to whatever called this.
    return 1 if result.error else 0


def actions_command(args: argparse.Namespace) -> int:
    """List the just recipes and featurizer verbs, or run one."""
    tui = _cockpit()
    if tui is None:
        return 2
    from lynkeus import commands

    actions = tui.FeaturizerActions(parser=build_parser())
    if args.actions_command == "list":
        commands.actions_list(actions, json_out=args.json)
        return 0
    return commands.actions_run(actions, args.name, args.args)


def build_parser() -> argparse.ArgumentParser:
    """The CLI's parser, built without parsing anything.

    Factored out of :func:`main` so the cockpit's Actions palette can enumerate
    the verbs (``lynkeus.actions.argparse_actions``) instead of keeping a
    second, hand-maintained list that drifts from this one.
    """
    parser = argparse.ArgumentParser(
        prog="featurizer",
        description="Featurizer - Deep Feature Synthesis for PostgreSQL",
    )
    subparsers = parser.add_subparsers(dest="command", help="Available commands")

    # list-primitives command
    list_parser = subparsers.add_parser(
        "list-primitives",
        aliases=["lp"],
        help="List available aggregation and transformation primitives",
    )
    list_parser.add_argument(
        "--type",
        "-t",
        choices=["agg", "transform", "all"],
        default="all",
        help="Type of primitives to list (default: all)",
    )
    list_parser.add_argument(
        "--show-sql",
        "-s",
        action="store_true",
        help="Show example SQL for each primitive",
    )
    list_parser.add_argument(
        "--category",
        "-c",
        action="store_true",
        help="Group primitives by category",
    )
    list_parser.set_defaults(func=list_primitives_command)

    # validate command
    validate_parser = subparsers.add_parser(
        "validate",
        help="Validate a configuration file",
    )
    validate_parser.add_argument(
        "config",
        help="Path to YAML configuration file",
    )
    validate_parser.set_defaults(func=validate_command)

    # render command
    render_parser = subparsers.add_parser(
        "render",
        help="Print the generated SQL (the single query, or one column group)",
    )
    render_parser.add_argument(
        "--config", required=True, help="Path to YAML configuration file"
    )
    render_parser.add_argument(
        "--group",
        help="Print one column group (group_000, …) instead of the single query",
    )
    render_parser.set_defaults(func=render_command)

    # materialize command
    materialize_parser = subparsers.add_parser(
        "materialize",
        help="Write the feature-group tables and manifest into SCHEMA "
        "(replaces existing ones)",
    )
    materialize_parser.add_argument(
        "--config", required=True, help="Path to YAML configuration file"
    )
    materialize_parser.add_argument(
        "--schema", required=True, help="Destination schema (created if absent)"
    )
    materialize_parser.add_argument(
        "--table-prefix",
        help="Table-name stem (default: the target alias)",
    )
    materialize_parser.set_defaults(func=materialize_command)

    # --- tui and its headless twins ---
    tui_parser = subparsers.add_parser(
        "tui",
        help="Open the terminal cockpit on a config (needs the tui extra)",
    )
    tui_parser.add_argument(
        "--config", required=True, help="Path to YAML configuration file"
    )
    tui_parser.add_argument(
        "--schema",
        help="Only look for materializations in this schema (default: every schema)",
    )
    tui_parser.add_argument(
        "--poll",
        type=float,
        default=5.0,
        help="Seconds between refreshes of the active screen (0 turns polling off)",
    )
    tui_parser.set_defaults(func=tui_command)

    status_parser = subparsers.add_parser(
        "status",
        help="The config's facts, source-table checks and materializations",
    )
    status_parser.add_argument(
        "--config", required=True, help="Path to YAML configuration file"
    )
    status_parser.add_argument(
        "--schema",
        help="Only look for materializations in this schema (default: every schema)",
    )
    status_parser.add_argument("--json", action="store_true", help="Emit JSON")
    status_parser.set_defaults(func=status_command)

    runs_parser = subparsers.add_parser(
        "runs",
        help="The materializations in the database, one per <stem>_manifest table",
    )
    runs_sub = runs_parser.add_subparsers(dest="runs_command", required=True)
    runs_list = runs_sub.add_parser("list", help="Every materialization")
    runs_list.add_argument("--limit", type=int, default=20)
    runs_list.add_argument("--schema", help="Only this schema")
    runs_list.add_argument("--json", action="store_true")
    runs_show = runs_sub.add_parser("show", help="One materialization and its groups")
    runs_show.add_argument("run", help="schema.stem, or a unique prefix of one")
    runs_show.add_argument("--schema", help="Only this schema")
    runs_show.add_argument("--json", action="store_true")
    runs_parser.set_defaults(func=runs_command)

    query_parser = subparsers.add_parser(
        "query",
        help="Run one read-only statement against the database",
    )
    query_parser.add_argument("sql", help="The statement. Read-only, rolled back")
    query_parser.add_argument("--json", action="store_true", help="Emit JSON records")
    query_parser.set_defaults(func=query_command)

    actions_parser = subparsers.add_parser(
        "actions",
        help="The just recipes and featurizer verbs the cockpit offers",
    )
    actions_sub = actions_parser.add_subparsers(dest="actions_command", required=True)
    actions_list = actions_sub.add_parser("list", help="Every action")
    actions_list.add_argument("--json", action="store_true")
    actions_run = actions_sub.add_parser("run", help="Run one, streaming its output")
    actions_run.add_argument("name", help='Action name, e.g. "just test-fast"')
    actions_run.add_argument("args", nargs="*", help="Arguments passed through")
    actions_parser.set_defaults(func=actions_command)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Main entry point for CLI."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 0

    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
