import pandas as pd
import pytest

import ml_utils
import prep
import tickets
import train


@pytest.fixture(scope="module")
def customers():
    return prep.clean_customers(prep.load_raw("data/customers.csv"))


def test_clean_customers_row_count(customers):
    assert len(customers) == 600


def test_threshold_equal_counts_as_churn():
    assert ml_utils.apply_threshold([0.5]) == [1]


def test_clean_text():
    assert tickets.clean_text("Net NOT working!!") == "net not working"


def test_baseline_model(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.DummyClassifier(strategy="most_frequent")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["accuracy"] == 0.733


# ---- my own tests below ----

# ml_utils: one test per bug
def test_encode_labels_ignores_case_and_spaces():
    assert ml_utils.encode_labels(["Yes", " no ", "YES", "No"]) == [1, 0, 1, 0]


def test_encode_labels_rejects_other_answers():
    with pytest.raises(KeyError):
        ml_utils.encode_labels(["maybe"])


def test_scaler_fitted_on_training_rows_only():
    X = [[float(i), float(i * i)] for i in range(40)]
    y = [0] * 28 + [1] * 12
    a, b, c, d, scaler = ml_utils.split_and_scale(X, y)
    assert (len(a), len(b), sum(d)) == (30, 10, 3)
    assert a.mean(axis=0) == pytest.approx([0, 0], abs=1e-6)


def test_threshold_custom_value():
    assert ml_utils.apply_threshold([0.2, 0.5, 0.71]) == [0, 1, 1]
    assert ml_utils.apply_threshold([0.3, 0.29], 0.3) == [1, 0]


def test_confusion_counts_false_positive_and_negative():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.confusion_counts(y_true, y_pred) == (3, 1, 2, 2)


def test_precision_recall_values():
    y_true = [1, 0, 1, 1, 0, 0, 1, 0]
    y_pred = [1, 0, 0, 1, 1, 0, 0, 0]
    assert ml_utils.precision_recall(y_true, y_pred) == (0.667, 0.5)


def test_precision_recall_no_division_by_zero():
    assert ml_utils.precision_recall([1, 1, 0], [0, 0, 0]) == (0.0, 0.0)


def test_f1_is_harmonic_mean():
    assert ml_utils.f1(1.0, 0.5) == 0.667
    assert ml_utils.f1(0.667, 0.5) == 0.572
    assert ml_utils.f1(0, 0) == 0.0


# prep.py
def test_clean_customers_does_not_change_input():
    raw = prep.load_raw("data/customers.csv")
    before = raw.copy()
    prep.clean_customers(raw)
    pd.testing.assert_frame_equal(raw, before)


def test_clean_customers_rules_on_small_frame():
    raw = pd.DataFrame({
        "customer_id": ["MFN1", "MFN1", "MFN2", "MFN3", "MFN4"],
        "area": ["Melur"] * 5,
        "area_type": [" rural ", "Rural", "RURAL", "rural", "rural"],
        "plan": [" PLUS ", "Plus", "basic", "pro", "pro"],
        "monthly_fee": ["Rs 1,099", "699", " 499", "699", "699"],
        "tenure_months": ["5", "5", "0", "12", "7"],
        "avg_speed_mbps": ["40.5", "", "30", "", "20"],
        "outages_last_3m": ["1"] * 5,
        "support_calls_last_3m": ["2"] * 5,
        "late_payments_last_6m": ["0"] * 5,
        "payment_mode": ["UPI"] * 5,
        "final_bill_raised": ["No"] * 5,
        "churned": [" YES", "no", "No", "", "no"],
    })
    out = prep.clean_customers(raw)
    # MFN1 duplicate dropped, MFN2 tenure 0 dropped, MFN3 empty churned dropped
    assert list(out["customer_id"]) == ["MFN1", "MFN4"]
    assert out.loc[0, "plan"] == "Plus" and out.loc[0, "area_type"] == "Rural"
    assert out.loc[0, "monthly_fee"] == 1099
    assert out.loc[0, "churned"] == 1
    assert out["tenure_months"].dtype.kind == "i"


def test_missing_speed_stays_nan(customers):
    assert customers["avg_speed_mbps"].isna().sum() == 31


def test_churn_rate_by_payment_mode(customers):
    rates = prep.churn_rate_by(customers, "payment_mode")
    assert rates.to_dict() == {"AutoPay": 15.9, "Cash": 37.9, "UPI": 23.8}


def test_prep_main_writes_files(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / "c.csv"
    csv.write_text(open(__import__("os").path.join(
        __import__("os").path.dirname(__file__), "..", "data", "customers.csv")).read())
    assert prep.main([str(csv)]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[:2] == ["Raw rows: 621", "Clean rows: 600"]
    assert (tmp_path / "out" / "customers_clean.csv").exists()
    assert (tmp_path / "out" / "eda.png").exists()


# train.py
def test_features_exclude_ids_and_leakage():
    for bad in ["customer_id", "area", "area_type", "final_bill_raised"]:
        assert bad not in train.FEATURES


def test_split_sizes(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    assert (len(X_train), len(X_test), int(y_test.sum())) == (450, 150, 40)


def test_group_report_small_case():
    rep = train.group_report([1, 0, 0, 1, 1], [1, 1, 0, 0, 1], ["B", "A", "A", "B", "B"])
    assert rep.loc["A"].tolist() == [2, 0.0, 50.0, 0.0]
    assert rep.loc["B"].tolist() == [3, 100.0, 66.7, 0.667]


def test_balanced_logistic_finds_more_churners(customers):
    X_train, X_test, y_train, y_test = train.split_data(customers)
    model = train.LogisticRegression(max_iter=1000, class_weight="balanced")
    pipe = train.build_pipeline(model).fit(X_train, y_train)
    assert train.evaluate(pipe, X_test, y_test)["confusion"] == [[78, 32], [16, 24]]


# tickets.py
def test_clean_text_keeps_digits_and_squeezes_spaces():
    assert tickets.clean_text(" NET not working!!! Since 9AM... ") == "net not working since 9am"
    assert tickets.clean_text("Bill: Rs.1,250??") == "bill rs 1 250"


@pytest.fixture(scope="module")
def ticket_model():
    return tickets.train_and_evaluate(pd.read_csv("data/tickets.csv"))


def test_ticket_model_scores(ticket_model):
    model, metrics, X_test, y_test = ticket_model
    assert len(X_test) == 60
    assert metrics == {"accuracy": 0.967, "macro_f1": 0.963}


def test_top_words(ticket_model):
    model = ticket_model[0]
    assert tickets.top_words(model, "no_connection", 3) == ["internet", "no", "no internet"]


def test_predict_ticket_confident_and_unsure(ticket_model):
    model = ticket_model[0]
    assert tickets.predict_ticket(model, "Net not working since morning")[0] == "no_connection"
    label, prob = tickets.predict_ticket(model, "hello")
    assert label == "needs_human" and prob < 0.5


def test_tickets_main_usage_message(capsys):
    assert tickets.main([]) == 1
    captured = capsys.readouterr()
    assert "Usage: python tickets.py" in captured.err and captured.out == ""
