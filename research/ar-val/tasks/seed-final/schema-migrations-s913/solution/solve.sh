#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/agent
cat > /logs/agent/final_report.txt <<'ORACLE_EOF'
<<<ANSWER key=Q000>>>
0170=order_items.external_ref;
<<<ANSWER END>>>
<<<ANSWER key=Q001>>>
invoices.indexes=none;
<<<ANSWER END>>>
<<<ANSWER key=Q002>>>
0055=payment_refunds.rank;
<<<ANSWER END>>>
<<<ANSWER key=Q003>>>
product_reviews.stars=integer,not null,none;
<<<ANSWER END>>>
<<<ANSWER key=Q004>>>
products.archived=boolean,null,none;
<<<ANSWER END>>>
<<<ANSWER key=Q005>>>
0097=shipments.updated_at;
<<<ANSWER END>>>
<<<ANSWER key=Q006>>>
0239=gone;
<<<ANSWER END>>>
<<<ANSWER key=Q007>>>
fulfilment_sites.type_code=varchar(64),null,none;
<<<ANSWER END>>>
<<<ANSWER key=Q008>>>
user_sessions.retry_count=integer,not null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q009>>>
promo_codes.indexes=idx_coupons_max_uses,idx_promo_codes_kind,idx_promo_codes_margin,idx_promo_codes_percent_off,idx_promo_codes_region,idx_promo_codes_source,idx_promo_codes_updated_at,idx_promo_codes_valid_until;
<<<ANSWER END>>>
<<<ANSWER key=Q010>>>
fulfilment_sites.rank=integer,null,none;
<<<ANSWER END>>>
<<<ANSWER key=Q011>>>
products.hint=jsonb,null,'{}';
<<<ANSWER END>>>
<<<ANSWER key=Q012>>>
user_sessions.notes=varchar(255),not null,'';
<<<ANSWER END>>>
<<<ANSWER key=Q013>>>
product_reviews.note=text,null,'';
<<<ANSWER END>>>
<<<ANSWER key=Q014>>>
0554=order_items.note;
<<<ANSWER END>>>
<<<ANSWER key=Q015>>>
0021=products.approved_by;
<<<ANSWER END>>>
<<<ANSWER key=Q016>>>
orders.columns=21;
<<<ANSWER END>>>
<<<ANSWER key=Q017>>>
0356=order_items.region_code;
<<<ANSWER END>>>
<<<ANSWER key=Q018>>>
products.margin=numeric(12,2),null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q019>>>
0445=gone;
<<<ANSWER END>>>
<<<ANSWER key=Q020>>>
invoices.indexes=idx_invoices_locale_code,idx_invoices_metadata,idx_invoices_rank,idx_invoices_sales_channel;
<<<ANSWER END>>>
<<<ANSWER key=Q021>>>
promo_codes.priority=smallint,null,none;
<<<ANSWER END>>>
<<<ANSWER key=Q022>>>
audit_events.external_ref=varchar(64),not null,'';
<<<ANSWER END>>>
<<<ANSWER key=Q023>>>
order_items.tax_cents=integer,not null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q024>>>
payments.expires_on=date,not null,current_date;
<<<ANSWER END>>>
<<<ANSWER key=Q025>>>
addresses.weight_g=integer,null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q026>>>
head=0560;
<<<ANSWER END>>>
<<<ANSWER key=Q027>>>
payment_refunds.checksum=varchar(64),not null,'new';
<<<ANSWER END>>>
<<<ANSWER key=Q028>>>
users.columns=16;
<<<ANSWER END>>>
<<<ANSWER key=Q029>>>
user_sessions.indexes=idx_sessions_token_hash,idx_user_sessions_expires_at,idx_user_sessions_locale_code,idx_user_sessions_metadata,idx_user_sessions_origin,idx_user_sessions_retries,idx_user_sessions_retries_509,idx_user_sessions_row_version,idx_user_sessions_segment,idx_user_sessions_source,idx_user_sessions_user_id;
<<<ANSWER END>>>
<<<ANSWER key=Q030>>>
0245=product_reviews.notes;
<<<ANSWER END>>>
<<<ANSWER key=Q031>>>
0391=products.segment;
<<<ANSWER END>>>
<<<ANSWER key=Q032>>>
products.name=text,not null,'';
<<<ANSWER END>>>
<<<ANSWER key=Q033>>>
order_items.columns=21;
<<<ANSWER END>>>
<<<ANSWER key=Q034>>>
0548=fulfilment_sites.approved_by;
<<<ANSWER END>>>
<<<ANSWER key=Q035>>>
0027=product_reviews.expires_on;
<<<ANSWER END>>>
<<<ANSWER key=Q036>>>
0135=payments.version;
<<<ANSWER END>>>
<<<ANSWER key=Q037>>>
0303=payments.retries;
<<<ANSWER END>>>
<<<ANSWER key=Q038>>>
0299=users.hint;
<<<ANSWER END>>>
<<<ANSWER key=Q039>>>
0529=fulfilment_sites.tenant_id;
<<<ANSWER END>>>
<<<ANSWER key=Q040>>>
0306=promo_codes.kind;
<<<ANSWER END>>>
<<<ANSWER key=Q041>>>
promo_codes.sales_channel=varchar(255),null,'';
<<<ANSWER END>>>
<<<ANSWER key=Q042>>>
0019=addresses.batch_id;
<<<ANSWER END>>>
<<<ANSWER key=Q043>>>
order_items.sales_channel=text,not null,'';
<<<ANSWER END>>>
ORACLE_EOF
