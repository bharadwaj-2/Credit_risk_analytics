from prediction_helper import predict

BASE = dict(
  age=35, income=1200000, number_of_dependants=2,
  years_at_current_address=5, loan_amount=2000000,
  loan_tenure_months=36, number_of_open_accounts=2,
  number_of_closed_accounts=1, total_loan_months=40,
  total_dpd=90, enquiry_count=3, credit_utilization_ratio=95,
  loan_purpose="Home", residence_type="Rented", loan_type="Unsecured",
)

def test_high_risk():
  assert predict(BASE)[1] == "High"

def test_low_risk():
  safe = BASE | {"total_dpd": 0, "credit_utilization_ratio": 5}
  assert predict(safe)[1] == "Low"
