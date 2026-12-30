-- ============================================================
-- E-commerce Customer Analysis — SQL Queries
-- Database : Neon PostgreSQL
-- Table    : orders_clean
-- ============================================================


-- ── 1. OVERALL KPIs ─────────────────────────────────────────
SELECT
    COUNT(DISTINCT invoice)     AS total_orders,
    COUNT(DISTINCT customer_id) AS total_customers,
    COUNT(DISTINCT stockcode)   AS total_products,
    ROUND(SUM(total_price)::numeric, 2)          AS total_revenue,
    ROUND(AVG(total_price)::numeric, 2)           AS avg_line_value,
    ROUND((SUM(total_price) /
           COUNT(DISTINCT invoice))::numeric, 2)  AS avg_order_value
FROM orders_clean;


-- ── 2. MONTHLY REVENUE TREND ────────────────────────────────
SELECT
    TO_CHAR(DATE_TRUNC('month', invoicedate), 'YYYY-MM') AS month,
    COUNT(DISTINCT invoice)                               AS orders,
    COUNT(DISTINCT customer_id)                           AS customers,
    ROUND(SUM(total_price)::numeric, 2)                   AS revenue
FROM orders_clean
GROUP BY DATE_TRUNC('month', invoicedate)
ORDER BY DATE_TRUNC('month', invoicedate);


-- ── 3. REVENUE BY COUNTRY (top 10) ──────────────────────────
SELECT
    country,
    COUNT(DISTINCT customer_id) AS customers,
    COUNT(DISTINCT invoice)     AS orders,
    ROUND(SUM(total_price)::numeric, 2) AS revenue,
    ROUND((100.0 * SUM(total_price) /
          SUM(SUM(total_price)) OVER ())::numeric, 2) AS revenue_pct
FROM orders_clean
GROUP BY country
ORDER BY revenue DESC
LIMIT 10;


-- ── 4. TOP 10 PRODUCTS BY REVENUE ───────────────────────────
SELECT
    stockcode,
    description,
    SUM(quantity)                       AS units_sold,
    ROUND(SUM(total_price)::numeric, 2) AS revenue,
    ROUND(AVG(unit_price.price)::numeric, 2) AS avg_price
FROM orders_clean
JOIN (SELECT stockcode, AVG(price) AS price
      FROM orders_clean GROUP BY stockcode) unit_price
     USING (stockcode)
GROUP BY stockcode, description
ORDER BY revenue DESC
LIMIT 10;


-- ── 5. REVENUE BY DAY OF WEEK ───────────────────────────────
SELECT
    day_of_week,
    COUNT(DISTINCT invoice)             AS orders,
    ROUND(SUM(total_price)::numeric, 2) AS revenue,
    ROUND(AVG(total_price)::numeric, 2) AS avg_line_value
FROM orders_clean
GROUP BY day_of_week
ORDER BY
    CASE day_of_week
        WHEN 'Monday'    THEN 1
        WHEN 'Tuesday'   THEN 2
        WHEN 'Wednesday' THEN 3
        WHEN 'Thursday'  THEN 4
        WHEN 'Friday'    THEN 5
        WHEN 'Saturday'  THEN 6
        WHEN 'Sunday'    THEN 7
    END;


-- ── 6. REVENUE BY HOUR ──────────────────────────────────────
SELECT
    hour,
    COUNT(DISTINCT invoice)             AS orders,
    ROUND(SUM(total_price)::numeric, 2) AS revenue
FROM orders_clean
GROUP BY hour
ORDER BY hour;


-- ── 7. CUSTOMER ORDER FREQUENCY BUCKETS ─────────────────────
SELECT
    CASE
        WHEN order_count = 1  THEN '1 order (one-time)'
        WHEN order_count <= 3 THEN '2-3 orders'
        WHEN order_count <= 5 THEN '4-5 orders'
        WHEN order_count <= 10 THEN '6-10 orders'
        ELSE '10+ orders (loyal)'
    END AS frequency_bucket,
    COUNT(*)                                     AS customers,
    ROUND(AVG(total_spent)::numeric, 2)          AS avg_spend,
    ROUND(SUM(total_spent)::numeric, 2)          AS total_revenue
FROM (
    SELECT
        customer_id,
        COUNT(DISTINCT invoice) AS order_count,
        SUM(total_price)        AS total_spent
    FROM orders_clean
    GROUP BY customer_id
) customer_summary
GROUP BY frequency_bucket
ORDER BY MIN(order_count);


-- ── 8. COHORT ANALYSIS — FIRST PURCHASE MONTH ───────────────
WITH first_purchase AS (
    SELECT
        customer_id,
        DATE_TRUNC('month', MIN(invoicedate)) AS cohort_month
    FROM orders_clean
    GROUP BY customer_id
),
monthly_activity AS (
    SELECT
        o.customer_id,
        fp.cohort_month,
        DATE_TRUNC('month', o.invoicedate) AS activity_month
    FROM orders_clean o
    JOIN first_purchase fp USING (customer_id)
),
cohort_size AS (
    SELECT cohort_month, COUNT(DISTINCT customer_id) AS cohort_customers
    FROM first_purchase
    GROUP BY cohort_month
)
SELECT
    TO_CHAR(ma.cohort_month, 'YYYY-MM')   AS cohort,
    cs.cohort_customers,
    EXTRACT(MONTH FROM AGE(ma.activity_month, ma.cohort_month))::int AS months_since_first,
    COUNT(DISTINCT ma.customer_id) AS active_customers,
    ROUND(100.0 * COUNT(DISTINCT ma.customer_id) /
          cs.cohort_customers, 1)  AS retention_pct
FROM monthly_activity ma
JOIN cohort_size cs USING (cohort_month)
GROUP BY ma.cohort_month, cs.cohort_customers, ma.activity_month
ORDER BY ma.cohort_month, months_since_first
LIMIT 50;


-- ── 9. HIGH VALUE vs LOW VALUE CUSTOMERS ────────────────────
WITH customer_stats AS (
    SELECT
        customer_id,
        COUNT(DISTINCT invoice)             AS orders,
        ROUND(SUM(total_price)::numeric, 2) AS total_spent,
        ROUND(AVG(total_price)::numeric, 2) AS avg_order_value,
        MIN(invoicedate)                    AS first_purchase,
        MAX(invoicedate)                    AS last_purchase
    FROM orders_clean
    GROUP BY customer_id
)
SELECT
    CASE
        WHEN total_spent >= PERCENTILE_CONT(0.75) WITHIN GROUP
             (ORDER BY total_spent) OVER () THEN 'High Value (top 25%)'
        WHEN total_spent >= PERCENTILE_CONT(0.50) WITHIN GROUP
             (ORDER BY total_spent) OVER () THEN 'Mid Value'
        ELSE 'Low Value (bottom 50%)'
    END AS customer_tier,
    COUNT(*)                            AS customers,
    ROUND(AVG(orders)::numeric, 1)      AS avg_orders,
    ROUND(AVG(total_spent)::numeric, 2) AS avg_spend,
    ROUND(SUM(total_spent)::numeric, 2) AS total_revenue
FROM customer_stats
GROUP BY customer_tier
ORDER BY avg_spend DESC;


-- ── 10. MONTHLY NEW vs RETURNING CUSTOMERS ───────────────────
WITH first_purchase AS (
    SELECT customer_id, DATE_TRUNC('month', MIN(invoicedate)) AS first_month
    FROM orders_clean
    GROUP BY customer_id
),
monthly_customers AS (
    SELECT
        DATE_TRUNC('month', o.invoicedate) AS month,
        o.customer_id,
        fp.first_month
    FROM orders_clean o
    JOIN first_purchase fp USING (customer_id)
)
SELECT
    TO_CHAR(month, 'YYYY-MM') AS month,
    COUNT(DISTINCT CASE WHEN month = first_month THEN customer_id END) AS new_customers,
    COUNT(DISTINCT CASE WHEN month > first_month  THEN customer_id END) AS returning_customers
FROM monthly_customers
GROUP BY month
ORDER BY month;
