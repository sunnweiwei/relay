# Marketplace data export

- `orders.csv`: one row per order, 2026-01-01 to 2026-06-30. `created_at` is UTC (ISO 8601). Amounts (`unit_price`, `refund_amount`) are in the order's local `currency`. `discount` is a fraction. `status`: completed, cancelled, refunded, partially_refunded.
- `customers.csv`: one row per customer (`email`, `country`, `segment`, `signup_date`).

pandas is installed.
