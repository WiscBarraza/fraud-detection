import pytest

from risk_rules import label_risk, score_transaction


def make_tx(**overrides):
    """A low-risk baseline transaction that scores exactly 0.

    Each test changes one field so the effect of a single rule is isolated.
    """
    tx = {
        "device_risk_score": 10,
        "is_international": 0,
        "amount_usd": 50,
        "velocity_24h": 1,
        "failed_logins_24h": 0,
        "prior_chargebacks": 0,
    }
    tx.update(overrides)
    return tx


# --- Labels -----------------------------------------------------------------

@pytest.mark.parametrize(
    "score, expected",
    [
        (0, "low"),
        (29, "low"),
        (30, "medium"),  # boundary: 30 is the first medium score
        (59, "medium"),
        (60, "high"),  # boundary: 60 is the first high score
        (100, "high"),
    ],
)
def test_label_risk_thresholds(score, expected):
    assert label_risk(score) == expected


# --- Baseline and score bounds ----------------------------------------------

def test_baseline_transaction_scores_zero():
    assert score_transaction(make_tx()) == 0


def test_score_is_capped_at_100():
    worst_case = make_tx(
        device_risk_score=95,
        is_international=1,
        amount_usd=5000,
        velocity_24h=12,
        failed_logins_24h=9,
        prior_chargebacks=4,
    )
    assert score_transaction(worst_case) == 100


# --- One test per rule: exact points, including cut-off edges ---------------

@pytest.mark.parametrize(
    "device_risk_score, points",
    [(39, 0), (40, 10), (69, 10), (70, 25), (95, 25)],
)
def test_device_risk_adds_points(device_risk_score, points):
    assert score_transaction(make_tx(device_risk_score=device_risk_score)) == points


def test_international_adds_points():
    assert score_transaction(make_tx(is_international=1)) == 15


@pytest.mark.parametrize(
    "amount_usd, points",
    [(499.99, 0), (500, 10), (999.99, 10), (1000, 25), (1200, 25)],
)
def test_amount_adds_points(amount_usd, points):
    assert score_transaction(make_tx(amount_usd=amount_usd)) == points


@pytest.mark.parametrize(
    "velocity_24h, points",
    [(2, 0), (3, 5), (5, 5), (6, 20), (10, 20)],
)
def test_velocity_adds_points(velocity_24h, points):
    assert score_transaction(make_tx(velocity_24h=velocity_24h)) == points


@pytest.mark.parametrize(
    "failed_logins_24h, points",
    [(1, 0), (2, 10), (4, 10), (5, 20), (8, 20)],
)
def test_failed_logins_add_points(failed_logins_24h, points):
    assert score_transaction(make_tx(failed_logins_24h=failed_logins_24h)) == points


@pytest.mark.parametrize(
    "prior_chargebacks, points",
    [(0, 0), (1, 5), (2, 20), (3, 20)],
)
def test_prior_chargebacks_add_points(prior_chargebacks, points):
    assert score_transaction(make_tx(prior_chargebacks=prior_chargebacks)) == points


# --- Risk only goes up as a signal gets worse -------------------------------

@pytest.mark.parametrize(
    "field, low_value, high_value",
    [
        ("device_risk_score", 10, 85),
        ("is_international", 0, 1),
        ("amount_usd", 50, 1500),
        ("velocity_24h", 1, 8),
        ("failed_logins_24h", 0, 6),
        ("prior_chargebacks", 0, 3),
    ],
)
def test_worse_signal_never_lowers_score(field, low_value, high_value):
    # Start from a mid-risk transaction so a wrong-way rule would show up
    # as a drop in score rather than being hidden by the 0 floor.
    base = make_tx(device_risk_score=50, amount_usd=600, velocity_24h=3)
    low = score_transaction({**base, field: low_value})
    high = score_transaction({**base, field: high_value})
    assert high > low


# --- Realistic profiles -----------------------------------------------------

def test_classic_fraud_profile_is_high_risk():
    # Mirrors transaction 50011: risky device, international, large amount,
    # high velocity, many failed logins, one prior chargeback.
    tx = make_tx(
        device_risk_score=85,
        is_international=1,
        amount_usd=1400,
        velocity_24h=8,
        failed_logins_24h=7,
        prior_chargebacks=1,
    )
    assert label_risk(score_transaction(tx)) == "high"


def test_ordinary_domestic_purchase_is_low_risk():
    tx = make_tx(device_risk_score=12, amount_usd=64.50)
    assert label_risk(score_transaction(tx)) == "low"
