import pandas as pd

from analyze_fraud import summarize_results


def make_scored():
    """Five small transactions: two high, one medium, two low."""
    return pd.DataFrame(
        {
            "transaction_id": [1, 2, 3, 4, 5],
            "amount_usd": [1000.0, 500.0, 200.0, 50.0, 25.0],
            "risk_label": ["high", "high", "medium", "low", "low"],
        }
    )


def make_chargebacks():
    """Fraud on transactions 1 (high) and 4 (low)."""
    return pd.DataFrame(
        {
            "transaction_id": [1, 4],
            "loss_amount_usd": [1000.0, 50.0],
        }
    )


def row(summary, label):
    return summary.set_index("risk_label").loc[label]


def test_fraud_loss_dollars_by_label():
    summary = summarize_results(make_scored(), make_chargebacks())
    assert row(summary, "high")["fraud_loss_usd"] == 1000.0
    assert row(summary, "medium")["fraud_loss_usd"] == 0.0
    assert row(summary, "low")["fraud_loss_usd"] == 50.0


def test_empty_label_still_appears_with_zeros():
    scored = make_scored()
    scored["risk_label"] = "low"  # nothing is high or medium
    summary = summarize_results(scored, make_chargebacks())

    high = row(summary, "high")
    assert high["transactions"] == 0
    assert high["chargebacks"] == 0
    assert high["fraud_loss_usd"] == 0


def test_rows_ordered_high_medium_low():
    summary = summarize_results(make_scored(), make_chargebacks())
    assert list(summary["risk_label"]) == ["high", "medium", "low"]


def test_duplicate_chargeback_counted_once():
    chargebacks = pd.concat([make_chargebacks(), make_chargebacks().iloc[[0]]])
    summary = summarize_results(make_scored(), chargebacks)

    high = row(summary, "high")
    assert high["transactions"] == 2
    assert high["chargebacks"] == 1
    assert high["fraud_loss_usd"] == 1000.0


def test_false_positives_and_rates():
    summary = summarize_results(make_scored(), make_chargebacks())

    high = row(summary, "high")
    assert high["legit_transactions"] == 1  # one good customer flagged high
    assert high["chargeback_rate"] == 0.5
    assert high["share_of_fraud"] == 0.5


def test_share_of_fraud_sums_to_one():
    summary = summarize_results(make_scored(), make_chargebacks())
    assert abs(summary["share_of_fraud"].sum() - 1.0) < 1e-9
