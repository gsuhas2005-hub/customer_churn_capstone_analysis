-- =====================================================================
-- Customer Churn Analysis: SQL replication of key findings
-- Table: customers (500 rows)
-- Columns: CustomerID, Tenure, MonthlyCharges, TotalCharges, Contract,
--          PaymentMethod, PaperlessBilling, SeniorCitizen, Churn (0/1)
-- Works in PostgreSQL; also runs in SQLite (the ::numeric casts are
-- replaced with 1.0 * below so the same syntax works in both).
-- =====================================================================

-- 1. DATA QUALITY AUDIT -------------------------------------------------
SELECT
    COUNT(*)                                             AS total_rows,
    COUNT(DISTINCT CustomerID)                           AS unique_customers,
    COUNT(*) - COUNT(DISTINCT CustomerID)                AS duplicate_ids,
    SUM(CASE WHEN Tenure IS NULL OR MonthlyCharges IS NULL
              OR TotalCharges IS NULL OR Contract IS NULL
              OR Churn IS NULL THEN 1 ELSE 0 END)        AS rows_with_nulls,
    SUM(CASE WHEN Tenure < 0 OR MonthlyCharges < 0
              OR TotalCharges < 0 THEN 1 ELSE 0 END)     AS out_of_range_rows,
    SUM(CASE WHEN Churn NOT IN (0, 1) THEN 1 ELSE 0 END) AS invalid_churn_flags
FROM customers;

-- 2. OVERALL CHURN RATE (expected ~10.6%, 53 customers) -----------------
SELECT
    COUNT(*)                                   AS customers,
    SUM(Churn)                                 AS churned,
    ROUND(100.0 * SUM(Churn) / COUNT(*), 1)    AS churn_rate_pct
FROM customers;

-- 3. CHURN BY CONTRACT TYPE (month-to-month ~20.6% vs one-year ~4.3%) ---
SELECT
    Contract,
    COUNT(*)                                   AS customers,
    SUM(Churn)                                 AS churned,
    ROUND(100.0 * SUM(Churn) / COUNT(*), 1)    AS churn_rate_pct
FROM customers
GROUP BY Contract
ORDER BY churn_rate_pct DESC;

-- 4. CHURNED VS RETAINED PROFILE (tenure ~6.0 vs ~40.2 months) ----------
SELECT
    CASE WHEN Churn = 1 THEN 'Churned' ELSE 'Retained' END AS status,
    COUNT(*)                         AS customers,
    ROUND(AVG(Tenure), 1)            AS avg_tenure_months,
    ROUND(AVG(MonthlyCharges), 2)    AS avg_monthly_charges,
    ROUND(AVG(TotalCharges), 2)      AS avg_total_charges
FROM customers
GROUP BY Churn;

-- 5. CHURN BY LIFECYCLE STAGE (CTE + CASE, mirrors TenureGroup) ---------
WITH tenure_bands AS (
    SELECT *,
        CASE
            WHEN Tenure < 12 THEN '0-1 yr'
            WHEN Tenure < 24 THEN '1-2 yr'
            WHEN Tenure < 48 THEN '2-4 yr'
            ELSE '4+ yr'
        END AS tenure_group
    FROM customers
)
SELECT
    tenure_group,
    COUNT(*)                                   AS customers,
    SUM(Churn)                                 AS churned,
    ROUND(100.0 * SUM(Churn) / COUNT(*), 1)    AS churn_rate_pct
FROM tenure_bands
GROUP BY tenure_group
ORDER BY MIN(Tenure);

-- 6. CHURN BY SPEND TIER (mirrors ChargeGroup) --------------------------
WITH charge_bands AS (
    SELECT *,
        CASE
            WHEN MonthlyCharges < 60  THEN 'Low (<60)'
            WHEN MonthlyCharges < 120 THEN 'Medium (60-120)'
            ELSE 'High (120+)'
        END AS charge_group
    FROM customers
)
SELECT
    charge_group,
    COUNT(*)                                   AS customers,
    ROUND(100.0 * SUM(Churn) / COUNT(*), 1)    AS churn_rate_pct
FROM charge_bands
GROUP BY charge_group
ORDER BY churn_rate_pct DESC;

-- 7. PAYMENT METHOD VS CHURN (not statistically significant, p=0.144) ---
SELECT
    PaymentMethod,
    COUNT(*)                                   AS customers,
    ROUND(100.0 * SUM(Churn) / COUNT(*), 1)    AS churn_rate_pct
FROM customers
GROUP BY PaymentMethod
ORDER BY churn_rate_pct DESC;

-- 8. SENIOR CITIZEN AND PAPERLESS BILLING EFFECTS -----------------------
SELECT
    SeniorCitizen,
    PaperlessBilling,
    COUNT(*)                                   AS customers,
    ROUND(100.0 * SUM(Churn) / COUNT(*), 1)    AS churn_rate_pct
FROM customers
GROUP BY SeniorCitizen, PaperlessBilling
ORDER BY churn_rate_pct DESC;

-- 9. WINDOW FUNCTIONS: SHARE OF ALL CHURN + RANK BY CONTRACT ------------
WITH by_contract AS (
    SELECT
        Contract,
        COUNT(*)  AS customers,
        SUM(Churn) AS churned
    FROM customers
    GROUP BY Contract
)
SELECT
    Contract,
    customers,
    churned,
    ROUND(100.0 * churned / customers, 1)                    AS churn_rate_pct,
    ROUND(100.0 * churned / SUM(churned) OVER (), 1)         AS pct_of_all_churn,
    RANK() OVER (ORDER BY 1.0 * churned / customers DESC)    AS risk_rank
FROM by_contract;

-- 10. HIGH-RISK COHORT (SQL proxy for the "New High-Spenders" segment) --
-- Note: the K-Means segment was built in Python. This rule-based cohort is
-- an approximation (short tenure + above-average bill) to size the problem.
WITH cohort AS (
    SELECT *,
        CASE WHEN Tenure < 24 AND MonthlyCharges >= 100
             THEN 'High-risk cohort' ELSE 'Rest of base' END AS cohort_name
    FROM customers
)
SELECT
    cohort_name,
    COUNT(*)                                   AS customers,
    SUM(Churn)                                 AS churned,
    ROUND(100.0 * SUM(Churn) / COUNT(*), 1)    AS churn_rate_pct,
    ROUND(AVG(MonthlyCharges), 2)              AS avg_monthly_charges
FROM cohort
GROUP BY cohort_name;

-- 11. REVENUE AT RISK: ANNUALISED BILLING OF CHURNED CUSTOMERS ----------
SELECT
    Contract,
    SUM(CASE WHEN Churn = 1 THEN MonthlyCharges * 12 ELSE 0 END) AS annual_revenue_lost,
    ROUND(AVG(CASE WHEN Churn = 1 THEN MonthlyCharges END), 2)   AS avg_churner_bill
FROM customers
GROUP BY Contract
ORDER BY annual_revenue_lost DESC;

-- 12. WHAT-IF: ARR RETAINED IF ONE-THIRD OF HIGH-RISK CHURN IS PREVENTED
-- Mirrors the README estimate (~10 customers x avg bill x 12).
WITH cohort AS (
    SELECT * FROM customers
    WHERE Tenure < 24 AND MonthlyCharges >= 100
)
SELECT
    COUNT(*)                                          AS cohort_size,
    SUM(Churn)                                        AS expected_churners,
    ROUND(SUM(Churn) / 3.0, 1)                        AS churners_saved_at_one_third,
    ROUND((SUM(Churn) / 3.0) * AVG(MonthlyCharges) * 12, 0) AS retained_arr_estimate
FROM cohort;
