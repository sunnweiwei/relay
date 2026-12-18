#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/agent
cat > /logs/agent/final_report.txt <<'ORACLE_EOF'
<<<ANSWER key=Q000>>>
sessions.token_digest=varchar(64),null,'';
<<<ANSWER END>>>
<<<ANSWER key=Q001>>>
product_reviews.product_id=bigint,not null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q002>>>
audit_log.flag_bits=integer,not null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q003>>>
sessions.margin=numeric(12,2),not null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q004>>>
shipments.indexes=idx_shipments_order_id,idx_shipments_prio,idx_shipments_region_code,idx_shipments_shipped_at,idx_shipments_tenant_id,idx_shipments_tracking_no,idx_shipments_updated_at;
<<<ANSWER END>>>
<<<ANSWER key=Q005>>>
0231=product_reviews.metadata;
<<<ANSWER END>>>
<<<ANSWER key=Q006>>>
products.indexes=idx_products_archived,idx_products_hint,idx_products_source_system,idx_products_weight_g;
<<<ANSWER END>>>
<<<ANSWER key=Q007>>>
payment_refunds.columns=16;
<<<ANSWER END>>>
<<<ANSWER key=Q008>>>
0024=products.approved_by;
<<<ANSWER END>>>
<<<ANSWER key=Q009>>>
payment_refunds.indexes=idx_payment_refunds_expires_on,idx_payment_refunds_external_ref,idx_payment_refunds_locale_code,idx_payment_refunds_metadata,idx_payment_refunds_score,idx_payment_refunds_type_code,idx_refunds_payment_id;
<<<ANSWER END>>>
<<<ANSWER key=Q010>>>
product_reviews.labels=absent;
<<<ANSWER END>>>
<<<ANSWER key=Q011>>>
0080=gone;
<<<ANSWER END>>>
<<<ANSWER key=Q012>>>
warehouses.columns=24;
<<<ANSWER END>>>
<<<ANSWER key=Q013>>>
invoices.notes=text,null,none;
<<<ANSWER END>>>
<<<ANSWER key=Q014>>>
shipments.type_code=text,null,'';
<<<ANSWER END>>>
<<<ANSWER key=Q015>>>
order_items.columns=21;
<<<ANSWER END>>>
<<<ANSWER key=Q016>>>
0478=promo_codes.expires_on;
<<<ANSWER END>>>
<<<ANSWER key=Q017>>>
payment_refunds.region=varchar(64),null,'new';
<<<ANSWER END>>>
<<<ANSWER key=Q018>>>
0191=addresses.notes;
<<<ANSWER END>>>
<<<ANSWER key=Q019>>>
addresses.user_id=bigint,not null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q020>>>
payment_refunds.kind=varchar(64),null,'new';
<<<ANSWER END>>>
<<<ANSWER key=Q021>>>
orders.indexes=idx_orders_approved_by,idx_orders_currency,idx_orders_sales_channel,idx_orders_state_code,idx_orders_type_code,idx_orders_user_id;
<<<ANSWER END>>>
<<<ANSWER key=Q022>>>
warehouses.columns=24;
<<<ANSWER END>>>
<<<ANSWER key=Q023>>>
head=0560;
<<<ANSWER END>>>
<<<ANSWER key=Q024>>>
0256=payments.note;
<<<ANSWER END>>>
<<<ANSWER key=Q025>>>
warehouses.external_ref=text,null,'';
<<<ANSWER END>>>
<<<ANSWER key=Q026>>>
head=0560;
<<<ANSWER END>>>
<<<ANSWER key=Q027>>>
products.indexes=idx_products_source_system,idx_products_weight_g;
<<<ANSWER END>>>
<<<ANSWER key=Q028>>>
audit_events.flag_bits=integer,not null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q029>>>
product_reviews.indexes=idx_product_reviews_checksum,idx_product_reviews_content,idx_product_reviews_external_ref,idx_product_reviews_region,idx_reviews_product_id;
<<<ANSWER END>>>
<<<ANSWER key=Q030>>>
head=0560;
<<<ANSWER END>>>
<<<ANSWER key=Q031>>>
addresses.indexes=idx_addresses_city,idx_addresses_deleted_at,idx_addresses_external_ref,idx_addresses_notes,idx_addresses_postcode,idx_addresses_segment;
<<<ANSWER END>>>
<<<ANSWER key=Q032>>>
audit_events.columns=17;
<<<ANSWER END>>>
<<<ANSWER key=Q033>>>
0535=payment_refunds.version;
<<<ANSWER END>>>
<<<ANSWER key=Q034>>>
0239=gone;
<<<ANSWER END>>>
<<<ANSWER key=Q035>>>
head=0560;
<<<ANSWER END>>>
<<<ANSWER key=Q036>>>
head=0560;
<<<ANSWER END>>>
<<<ANSWER key=Q037>>>
head=0560;
<<<ANSWER END>>>
<<<ANSWER key=Q038>>>
0519=audit_events.prio;
<<<ANSWER END>>>
<<<ANSWER key=Q039>>>
order_items.score=numeric(12,2),null,none;
<<<ANSWER END>>>
<<<ANSWER key=Q040>>>
invoices.risk_score=smallint,null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q041>>>
0134=payment_refunds.metadata;
<<<ANSWER END>>>
<<<ANSWER key=Q042>>>
payment_refunds.indexes=idx_payment_refunds_expires_on,idx_payment_refunds_external_ref,idx_payment_refunds_locale_code,idx_payment_refunds_metadata,idx_payment_refunds_region,idx_payment_refunds_type_code,idx_refunds_payment_id;
<<<ANSWER END>>>
<<<ANSWER key=Q043>>>
invoices.columns=18;
<<<ANSWER END>>>
ORACLE_EOF
