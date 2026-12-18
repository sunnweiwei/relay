#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/agent
cat > /logs/agent/final_report.txt <<'ORACLE_EOF'
<<<ANSWER key=Q000>>>
audit_log.indexes=idx_audit_log_action,idx_audit_log_payload,idx_audit_log_target_ref;
<<<ANSWER END>>>
<<<ANSWER key=Q001>>>
0116=products.tax_cents;
<<<ANSWER END>>>
<<<ANSWER key=Q002>>>
0052=payment_refunds.locale_code;
<<<ANSWER END>>>
<<<ANSWER key=Q003>>>
shipments.indexes=idx_shipments_carrier,idx_shipments_tracking_no;
<<<ANSWER END>>>
<<<ANSWER key=Q004>>>
addresses.tenant_id=bigint,null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q005>>>
order_items.weight_g=integer,null,none;
<<<ANSWER END>>>
<<<ANSWER key=Q006>>>
0110=invoices.prio;
<<<ANSWER END>>>
<<<ANSWER key=Q007>>>
shipments.retry_count=integer,not null,1;
<<<ANSWER END>>>
<<<ANSWER key=Q008>>>
promo_codes.indexes=idx_promo_codes_region,idx_promo_codes_updated_at;
<<<ANSWER END>>>
<<<ANSWER key=Q009>>>
head=0448;
<<<ANSWER END>>>
<<<ANSWER key=Q010>>>
addresses.retry_count=smallint,null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q011>>>
0023=gone;
<<<ANSWER END>>>
<<<ANSWER key=Q012>>>
0374=orders.priority;
<<<ANSWER END>>>
<<<ANSWER key=Q013>>>
users.retries=smallint,not null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q014>>>
user_sessions.indexes=idx_user_sessions_approved_by,idx_user_sessions_deleted_at,idx_user_sessions_expires_on,idx_user_sessions_metadata,idx_user_sessions_rank,idx_user_sessions_source_system,idx_user_sessions_token_digest,idx_user_sessions_type_code;
<<<ANSWER END>>>
<<<ANSWER key=Q015>>>
promo_codes.region_code=varchar(64),null,'new';
<<<ANSWER END>>>
<<<ANSWER key=Q016>>>
0110=invoices.prio;
<<<ANSWER END>>>
<<<ANSWER key=Q017>>>
0458=fulfilment_sites.external_ref;
<<<ANSWER END>>>
<<<ANSWER key=Q018>>>
invoices.indexes=idx_invoices_due_at,idx_invoices_is_paid,idx_invoices_issued_at,idx_invoices_prio,idx_invoices_tax_cents;
<<<ANSWER END>>>
<<<ANSWER key=Q019>>>
0500=payments.metadata;
<<<ANSWER END>>>
<<<ANSWER key=Q020>>>
user_sessions.margin=numeric(12,2),null,none;
<<<ANSWER END>>>
<<<ANSWER key=Q021>>>
order_items.columns=23;
<<<ANSWER END>>>
<<<ANSWER key=Q022>>>
0557=user_sessions.margin;
<<<ANSWER END>>>
<<<ANSWER key=Q023>>>
payment_refunds.indexes=idx_payment_refunds_approved_by,idx_payment_refunds_flag_bits,idx_payment_refunds_locale_code,idx_payment_refunds_metadata,idx_payment_refunds_origin,idx_payment_refunds_refunded_at,idx_payment_refunds_risk_score,idx_payment_refunds_score,idx_payment_refunds_tax_cents,idx_refunds_payment_id,idx_refunds_reason;
<<<ANSWER END>>>
<<<ANSWER key=Q024>>>
order_items.region=varchar(64),not null,'new';
<<<ANSWER END>>>
<<<ANSWER key=Q025>>>
head=0560;
<<<ANSWER END>>>
<<<ANSWER key=Q026>>>
order_items.priority=numeric(12,2),null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q027>>>
0325=order_items.metadata;
<<<ANSWER END>>>
<<<ANSWER key=Q028>>>
0340=invoices.expires_on;
<<<ANSWER END>>>
<<<ANSWER key=Q029>>>
user_sessions.columns=21;
<<<ANSWER END>>>
<<<ANSWER key=Q030>>>
payment_refunds.indexes=idx_payment_refunds_approved_by,idx_payment_refunds_flag_bits,idx_payment_refunds_locale_code,idx_payment_refunds_metadata,idx_payment_refunds_origin,idx_payment_refunds_refunded_at,idx_payment_refunds_risk_score,idx_payment_refunds_score,idx_payment_refunds_tax_cents,idx_refunds_payment_id,idx_refunds_reason;
<<<ANSWER END>>>
<<<ANSWER key=Q031>>>
payment_refunds.indexes=idx_payment_refunds_approved_by,idx_payment_refunds_flag_bits,idx_payment_refunds_locale_code,idx_payment_refunds_metadata,idx_payment_refunds_origin,idx_payment_refunds_refunded_at,idx_payment_refunds_risk_score,idx_payment_refunds_score,idx_payment_refunds_tax_cents,idx_refunds_payment_id,idx_refunds_reason;
<<<ANSWER END>>>
<<<ANSWER key=Q032>>>
promo_codes.columns=11;
<<<ANSWER END>>>
<<<ANSWER key=Q033>>>
payments.indexes=idx_payments_captured_at,idx_payments_labels,idx_payments_segment,idx_payments_source_system,idx_payments_updated_at;
<<<ANSWER END>>>
<<<ANSWER key=Q034>>>
payment_refunds.indexes=idx_payment_refunds_approved_by,idx_payment_refunds_flag_bits,idx_payment_refunds_locale_code,idx_payment_refunds_metadata,idx_payment_refunds_origin,idx_payment_refunds_refunded_at,idx_payment_refunds_risk_score,idx_payment_refunds_score,idx_payment_refunds_tax_cents,idx_refunds_payment_id,idx_refunds_reason;
<<<ANSWER END>>>
<<<ANSWER key=Q035>>>
user_sessions.columns=21;
<<<ANSWER END>>>
<<<ANSWER key=Q036>>>
fulfilment_sites.indexes=idx_fulfilment_sites_checksum,idx_fulfilment_sites_sales_channel,idx_fulfilment_sites_version,idx_warehouses_segment;
<<<ANSWER END>>>
<<<ANSWER key=Q037>>>
0283=products.note;
<<<ANSWER END>>>
<<<ANSWER key=Q038>>>
0539=fulfilment_sites.hint;
<<<ANSWER END>>>
<<<ANSWER key=Q039>>>
order_items.approved_by=bigint,null,0;
<<<ANSWER END>>>
<<<ANSWER key=Q040>>>
0507=shipments.segment;
<<<ANSWER END>>>
<<<ANSWER key=Q041>>>
0231=order_items.segment;
<<<ANSWER END>>>
<<<ANSWER key=Q042>>>
fulfilment_sites.checksum=varchar(64),null,none;
<<<ANSWER END>>>
<<<ANSWER key=Q043>>>
products.hint=jsonb,null,none;
<<<ANSWER END>>>
ORACLE_EOF
