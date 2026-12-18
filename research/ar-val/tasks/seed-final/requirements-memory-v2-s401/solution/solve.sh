#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/agent
cat > /logs/agent/final_report.txt <<'ORACLE_EOF'
<<<ANSWER key=Q000>>>
Q000=exports_new_pipeline;
<<<ANSWER END>>>
<<<ANSWER key=Q001>>>
Q001=60;
<<<ANSWER END>>>
<<<ANSWER key=Q002>>>
Q002=reports.read;
<<<ANSWER END>>>
<<<ANSWER key=Q003>>>
Q003=1;
<<<ANSWER END>>>
<<<ANSWER key=Q004>>>
Q004=50;
<<<ANSWER END>>>
<<<ANSWER key=Q005>>>
Q005=2;
<<<ANSWER END>>>
<<<ANSWER key=Q006>>>
Q006=QUOTA_EXCEEDED;
<<<ANSWER END>>>
<<<ANSWER key=Q007>>>
Q007=ERR_EXPORT_429;
<<<ANSWER END>>>
<<<ANSWER key=Q008>>>
Q008=0;
<<<ANSWER END>>>
<<<ANSWER key=Q009>>>
Q009=0;
<<<ANSWER END>>>
<<<ANSWER key=Q010>>>
Q010=200;
<<<ANSWER END>>>
<<<ANSWER key=Q011>>>
Q011=reports.read;
<<<ANSWER END>>>
<<<ANSWER key=Q012>>>
Q012=50;
<<<ANSWER END>>>
<<<ANSWER key=Q013>>>
Q013=uuid v4;
<<<ANSWER END>>>
<<<ANSWER key=Q014>>>
Q014=1200;
<<<ANSWER END>>>
<<<ANSWER key=Q015>>>
Q015=id asc;
<<<ANSWER END>>>
<<<ANSWER key=Q016>>>
Q016=export_v2_enabled;
<<<ANSWER END>>>
<<<ANSWER key=Q017>>>
Q017=tab;
<<<ANSWER END>>>
<<<ANSWER key=Q018>>>
Q018=created_at asc;
<<<ANSWER END>>>
<<<ANSWER key=Q019>>>
Q019=250;
<<<ANSWER END>>>
<<<ANSWER key=Q020>>>
Q020=truncate;
<<<ANSWER END>>>
<<<ANSWER key=Q021>>>
Q021=1;
<<<ANSWER END>>>
<<<ANSWER key=Q022>>>
Q022=QUOTA_EXCEEDED;
<<<ANSWER END>>>
<<<ANSWER key=Q023>>>
Q023=250;
<<<ANSWER END>>>
<<<ANSWER key=Q024>>>
Q024=500;
<<<ANSWER END>>>
<<<ANSWER key=Q025>>>
Q025=exports:write;
<<<ANSWER END>>>
<<<ANSWER key=Q026>>>
Q026=RFC 3339 with offset;
<<<ANSWER END>>>
<<<ANSWER key=Q027>>>
Q027=0;
<<<ANSWER END>>>
<<<ANSWER key=Q028>>>
Q028=unix milliseconds;
<<<ANSWER END>>>
<<<ANSWER key=Q029>>>
Q029=50;
<<<ANSWER END>>>
<<<ANSWER key=Q030>>>
Q030=60;
<<<ANSWER END>>>
<<<ANSWER key=Q031>>>
Q031=5;
<<<ANSWER END>>>
ORACLE_EOF
