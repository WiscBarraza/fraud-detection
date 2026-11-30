"""End-to-end checks on the real data files.

These confirm the risk summary reconciles to the raw inputs, so the numbers
business users see are complete and not double-counted.
"""
import pytest

from analyze_fraud import load_inputs, score_transactions, summarize_results


@pytest.fixture(scope="module")
def pipeline():
    accounts, transactions, chargebacks = load_inputs()
    scored = score_transactions(transactions, accounts)
    summary = summarize_results(scored, chargebacks)
    return transactions, chargebacks, scored, summary


def test_every_transaction_is_scored_once(pipeline):
    transactions, _, scored, _ = pipeline
    assert len(scored) == len(transactions)
    assert scored["transaction_id"].is_unique


def test_scores_and_labels_are_valid(pipeline):
    _, _, scored, _ = pipeline
    assert scored["risk_score"].between(0, 100).all()
    assert set(scored["risk_label"]) <= {"low", "medium", "high"}


def test_summary_reconciles_to_inputs(pipeline):
    transactions, chargebacks, _, summary = pipeline
    assert summary["transactions"].sum() == len(transactions)
    assert summary["total_amount_usd"].sum() == pytest.approx(transactions["amount_usd"].sum())
    assert summary["chargebacks"].sum() == chargebacks["transaction_id"].nunique()
    assert summary["fraud_loss_usd"].sum() == pytest.approx(chargebacks["loss_amount_usd"].sum())
    assert summary["share_of_fraud"].sum() == pytest.approx(1.0)
    assert (summary["legit_transactions"] + summary["chargebacks"] == summary["transactions"]).all()


def test_chargeback_file_matches_transaction_flag(pipeline):
    # Two sources record confirmed fraud; if they disagree, the metrics are suspect.
    transactions, chargebacks, _, _ = pipeline
    flagged = set(transactions.loc[transactions["chargeback_within_60d"] == 1, "transaction_id"])
    assert flagged == set(chargebacks["transaction_id"])


def test_known_fraud_is_concentrated_in_high_risk(pipeline):
    # Guards against scoring rules being flipped again: most fraud losses
    # should land in the high-risk bucket, and fraud should not be mostly "low".
    _, _, _, summary = pipeline
    by_label = summary.set_index("risk_label")
    total_loss = by_label["fraud_loss_usd"].sum()
    assert by_label.loc["high", "fraud_loss_usd"] / total_loss >= 0.75
    assert by_label.loc["low", "chargebacks"] == 0
