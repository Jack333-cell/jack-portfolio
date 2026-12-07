import math

import pandas as pd
import pytest

from test_state import (
    EXPECTED_AREAS,
    EXPECTED_COLUMNS,
    EXPECTED_FWHM,
    EXPECTED_HEIGHTS,
    EXPECTED_SHIFTS,
)


def validate_table(df):
    """Validate a candidate peak table against the independently established construction values."""
    assert list(df.columns) == EXPECTED_COLUMNS, (
        f"Expected columns {EXPECTED_COLUMNS}; got {list(df.columns)}"
    )
    assert len(df) == 7, f"Expected 7 rows; got {len(df)}"
    assert df["peak_id"].tolist() == list(range(1, 8)), (
        "peak_id must contain exactly 1 through 7 in order."
    )

    shifts = df["raman_shift_cm1"].tolist()
    assert all(
        shifts[i] < shifts[i + 1]
        for i in range(len(shifts) - 1)
    ), "Raman-shift values must be strictly increasing."

    for column in EXPECTED_COLUMNS[1:]:
        assert df[column].notna().all(), f"{column} contains missing values."
        assert df[column].map(math.isfinite).all(), (
            f"{column} contains non-finite values."
        )

    for index, (observed, expected) in enumerate(
        zip(df["raman_shift_cm1"], EXPECTED_SHIFTS), start=1
    ):
        assert abs(observed - expected) <= 3.0, (
            f"Peak {index} shift differs by more than 3 cm^-1."
        )

    for index, (observed, expected) in enumerate(
        zip(df["height_au"], EXPECTED_HEIGHTS), start=1
    ):
        assert abs(observed - expected) <= 0.15 * expected, (
            f"Peak {index} height differs by more than 15%."
        )

    for index, (observed, expected) in enumerate(
        zip(df["fwhm_cm1"], EXPECTED_FWHM), start=1
    ):
        assert abs(observed - expected) <= 0.25 * expected, (
            f"Peak {index} FWHM differs by more than 25%."
        )

    for index, (observed, expected) in enumerate(
        zip(df["area_au_cm1"], EXPECTED_AREAS), start=1
    ):
        assert abs(observed - expected) <= 0.25 * expected, (
            f"Peak {index} area differs by more than 25%."
        )


def make_valid_variant():
    """Create a valid perturbed result that remains inside every acceptance tolerance."""
    return pd.DataFrame(
        {
            "peak_id": list(range(1, 8)),
            "raman_shift_cm1": [x + 0.8 for x in EXPECTED_SHIFTS],
            "height_au": [x * 1.04 for x in EXPECTED_HEIGHTS],
            "fwhm_cm1": [x * 0.96 for x in EXPECTED_FWHM],
            "area_au_cm1": [x * 1.05 for x in EXPECTED_AREAS],
        }
    )


def test_positive_calibration_variant():
    """Confirm that a scientifically valid result inside the stated tolerances is accepted."""
    validate_table(make_valid_variant())


def test_position_outside_tolerance_is_rejected():
    """Confirm that a peak position beyond the allowed tolerance is rejected."""
    df = make_valid_variant()
    df.loc[0, "raman_shift_cm1"] = EXPECTED_SHIFTS[0] + 4.0

    with pytest.raises(AssertionError):
        validate_table(df)


def test_area_outside_tolerance_is_rejected():
    """Confirm that an integrated area beyond the allowed tolerance is rejected."""
    df = make_valid_variant()
    df.loc[2, "area_au_cm1"] = EXPECTED_AREAS[2] * 1.30

    with pytest.raises(AssertionError):
        validate_table(df)
