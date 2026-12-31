-- CTE 1: Monthly Revenue Summary
WITH monthly_revenue AS (
    SELECT
        DATE_TRUNC('month', invoicedate) AS month,
        ROUND(SUM(total_price)::numeric, 2) AS revenue
    FROM orders_clean
    GROUP BY DATE_TRUNC('month', invoicedate)
)
SELECT
    month,
    revenue,
    ROUND(SUM(revenue) OVER (ORDER BY month)::numeric, 2) AS running_total
FROM monthly_revenue
ORDER BY month;

-- Window Function: Rank months by revenue
SELECT
    DATE_TRUNC('month', invoicedate) AS month,
    ROUND(SUM(total_price)::numeric, 2) AS revenue,
    RANK() OVER (ORDER BY SUM(total_price) DESC) AS revenue_rank
FROM orders_clean
GROUP BY DATE_TRUNC('month', invoicedate)
ORDER BY revenue_rank;


-- Window Function: Month-over-month revenue change
SELECT
    DATE_TRUNC('month', invoicedate) AS month,
    ROUND(SUM(total_price)::numeric, 2) AS revenue,
    ROUND(LAG(SUM(total_price)) OVER (ORDER BY DATE_TRUNC('month', invoicedate))::numeric, 2) AS prev_month_revenue,
    ROUND((SUM(total_price) - LAG(SUM(total_price)) OVER (ORDER BY DATE_TRUNC('month', invoicedate)))::numeric, 2) AS month_change
FROM orders_clean
GROUP BY DATE_TRUNC('month', invoicedate)
ORDER BY month;

-- CTE + Window: Top customers with their rank
WITH customer_revenue AS (
    SELECT
        customer_id,
        COUNT(DISTINCT invoice)        AS total_orders,
        ROUND(SUM(total_price)::numeric, 2) AS total_spent
    FROM orders_clean
    GROUP BY customer_id
)
SELECT
    customer_id,
    total_orders,
    total_spent,
    RANK() OVER (ORDER BY total_spent DESC)    AS spending_rank,
    ROUND((total_spent / SUM(total_spent) OVER () * 100)::numeric, 2) AS pct_of_total
FROM customer_revenue
ORDER BY spending_rank
LIMIT 20;