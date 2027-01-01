"""``aggregations: all`` selects every registered aggregation (issue #101)."""

from __future__ import annotations

import argparse
from pathlib import Path

import pytest

from featurizer import Featurizer
from featurizer.cli import validate_command
from featurizer.primitives.utils import get_aggregations, list_aggregations
from featurizer.validation import validate_config

CONFIG = """
target: customers
max_depth: 2
intervals: [P30D]
{selection}
transformations: [identity]
entities:
  - alias: customers
    id: customer_id
    table: shop.customers
    variables:
      age: {{type: numeric}}
  - alias: orders
    id: order_id
    table: shop.orders
    temporal_ix: ordered_at
    variables:
      amount: {{type: numeric}}
      status: {{type: categorical}}
relationships:
  - parent: {{entity: customers, key: customer_id}}
    child: {{entity: orders, key: customer_id}}
"""


def _write(tmp_path: Path, selection: str, name: str = "config.yaml") -> str:
    path = tmp_path / name
    path.write_text(CONFIG.format(selection=selection))
    return str(path)


def test_all_selects_the_whole_registry(tmp_path: Path) -> None:
    featurizer = Featurizer(_write(tmp_path, "aggregations: all"))

    assert sorted(featurizer.aggregations) == list(list_aggregations())


def test_all_renders_the_query_of_the_explicit_list(tmp_path: Path) -> None:
    """The string is a spelling of the full list, not a second code path."""
    names = ", ".join(get_aggregations())
    explicit = Featurizer(_write(tmp_path, f"aggregations: [{names}]", "explicit.yaml"))
    everything = Featurizer(_write(tmp_path, "aggregations: all"))

    assert everything.query == explicit.query
    assert everything.feature_manifest == explicit.feature_manifest
    # Wider than the curated defaults, or the option buys nothing.
    curated = Featurizer(_write(tmp_path, "", "curated.yaml"))
    assert len(everything.feature_manifest) > len(curated.feature_manifest)


def test_all_validates_clean(tmp_path: Path) -> None:
    result = validate_config(_write(tmp_path, "aggregations: all"))

    assert result.is_valid, result.format_errors()


def test_transformations_all_is_an_error_that_says_why(tmp_path: Path) -> None:
    path = tmp_path / "config.yaml"
    path.write_text(
        CONFIG.format(selection="aggregations: all").replace(
            "transformations: [identity]", "transformations: all"
        )
    )

    result = validate_config(str(path))

    assert not result.is_valid
    (error,) = result.errors
    assert error.location == "transformations"
    assert "'all' is accepted for 'aggregations' only" in error.message


@pytest.mark.parametrize("value", ["everything", "ALL", "sum"])
def test_another_string_is_still_an_error(tmp_path: Path, value: str) -> None:
    result = validate_config(_write(tmp_path, f"aggregations: {value}"))

    assert not result.is_valid
    (error,) = result.errors
    assert error.location == "aggregations"
    assert error.suggestion is not None and "aggregations: all" in error.suggestion


def test_validate_reports_the_planned_column_count(tmp_path: Path) -> None:
    path = _write(tmp_path, "aggregations: all")

    result = validate_config(path)

    assert result.n_columns == len(Featurizer(path).feature_manifest)
    assert result.n_columns is not None and result.n_columns > 0


def test_cli_prints_the_planned_column_count(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _write(tmp_path, "aggregations: all")
    expected = len(Featurizer(path).feature_manifest)

    assert validate_command(argparse.Namespace(config=path)) == 0

    out = capsys.readouterr().out
    assert f"Planned feature columns: {expected:,}\n" in out


def test_no_count_when_the_config_is_not_planned(tmp_path: Path) -> None:
    """A categorical without a vocabulary needs a database: nothing is planned."""
    path = tmp_path / "config.yaml"
    path.write_text(
        CONFIG.format(selection="aggregations: all").replace(
            "      age: {type: numeric}\n",
            "      age: {type: numeric}\n"
            "      tier: {type: categorical, role: categorical}\n",
        )
    )

    result = validate_config(str(path))

    assert result.is_valid
    assert result.n_columns is None
