# Phase 1A Data Dictionary

This dictionary covers only fields inspected by the source-data audit. The Brazilian Olist dataset is proxy data for methodological demonstration; these fields do not represent Malaysian consumer data or establish Malaysian predictive validity.

## Source fields

### Customers

| Field | Phase 1A use |
| --- | --- |
| `customer_id` | Order-level customer key used to join orders to customers. |
| `customer_unique_id` | Cross-order customer identity used for descriptive delivered-order frequency. Multiple `customer_id` values may legitimately share one value. |

### Orders

| Field | Phase 1A use |
| --- | --- |
| `order_id` | Order identifier; audited for duplicates. |
| `customer_id` | Join key to the customers table. |
| `order_status` | Audited by count/proportion and used to label the delivered-only diagnostic subset. |
| `order_purchase_timestamp` | Timestamp coverage, chronology, and delivery-duration audit. |
| `order_approved_at` | Timestamp coverage and purchase-to-approval chronology audit. |
| `order_delivered_carrier_date` | Timestamp coverage and purchase-to-carrier chronology audit. |
| `order_delivered_customer_date` | Timestamp coverage, chronology, and actual-delivery audit. |
| `order_estimated_delivery_date` | Timestamp coverage and comparison with actual delivery. |

### Order items

| Field | Phase 1A use |
| --- | --- |
| `order_id` | Links items to orders; audited with `order_item_id` for duplicate combinations. |
| `order_item_id` | Item-within-order identifier. |
| `product_id` | Product identifier; unique count only. |
| `seller_id` | Minimum-schema inspection only. |
| `shipping_limit_date` | Minimum-schema inspection only. |
| `price` | Untransformed descriptive audit, including non-positive counts. |
| `freight_value` | Untransformed descriptive audit, including negative counts. |

### Optional tables, when present

| Table | Inspected source fields |
| --- | --- |
| Products | `product_id`, `product_category_name` |
| Payments | `order_id`, `payment_sequential`, `payment_type`, `payment_installments`, `payment_value` |
| Reviews | `review_id`, `order_id`, `review_score` |

Seller, geolocation, and category-translation files are reported for availability but have no field-level Phase 1A analysis.

## Audit-only derived fields

These values are calculated only on DataFrame copies for descriptive auditing. They are not final calibration features.

| Field | Definition |
| --- | --- |
| `actual_delivery_days` | `order_delivered_customer_date - order_purchase_timestamp`, expressed in days. |
| `estimated_delivery_days` | `order_estimated_delivery_date - order_purchase_timestamp`, expressed in days. |
| `delivery_difference_days` | `order_delivered_customer_date - order_estimated_delivery_date`, expressed in days; positive values indicate late delivery. |

Final research variables, temporal windows, outcome definitions, eligibility rules, and model features remain to be specified in later phases.
