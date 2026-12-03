"""Finance constants (England, verified 3 Dec 2026). Every value lives here only."""
from math import inf

# https://www.gov.uk/stamp-duty-land-tax/residential-property-rates
SDLT_BANDS = [(125_000, 0.00), (250_000, 0.02), (925_000, 0.05), (1_500_000, 0.10), (inf, 0.12)]
FTB_BANDS = [(300_000, 0.00), (500_000, 0.05)]
FTB_MAX_PRICE = 500_000          # FTB relief lost entirely above this price
ADDITIONAL_SURCHARGE = 0.05      # https://www.gov.uk/guidance/stamp-duty-land-tax-buying-an-additional-residential-property
NON_RESIDENT_SURCHARGE = 0.02    # https://www.gov.uk/guidance/stamp-duty-land-tax-surcharge-for-non-uk-residents

# https://www.bankofengland.co.uk/financial-stability/financial-policy-committee (loan-to-income flow limit)
LTI_CAP = 4.5                    # stretch 5.0 is a UI note only
MAX_LTV_RESI = 0.95
MAX_LTV_BTL = 0.75

# https://www.bankofengland.co.uk/monetary-policy/the-interest-rate-bank-rate (raised 4 Nov 2026)
BANK_RATE = 0.04
# https://moneyfactscompare.co.uk/ (5-yr avg ~6.00%, Nov 2026)
MORTGAGE_RATE_RESI = 0.06
MORTGAGE_RATE_BTL = 0.06

ICR = {"basic": 1.25, "higher": 1.45, "additional": 1.45}
BTL_STRESS_RATE = 0.055

# https://www.gov.uk/government/publications/income-tax-changes-to-tax-rates-for-property-and-savings-income
PROPERTY_INCOME_TAX = {"basic": 0.24, "higher": 0.44, "additional": 0.49}   # from 6 Apr 2027
FINANCE_COST_CREDIT = 0.24       # unverified, flagged in UI tooltip

AGENT_FEE = 0.12
VOID_FRACTION = 1 / 12
MAINTENANCE = 0.01               # of price per year
INSURANCE = 400
BUY_FEES = 3_000

OPPORTUNITY_RATE = 0.04
RENT_SHARE_MAX = 0.35            # tenant rule of thumb
LANDLORD_INCOME_MULTIPLE = 30    # income >= 30x monthly rent
BUDGET_TARGET = 0.85             # "buy to live" scoring: aim for ~85% of max price (design choice: use most of the budget, keep a 15% buffer)
