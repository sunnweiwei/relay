#!/usr/bin/env bash
set -euo pipefail
mkdir -p /logs/agent
cat > /logs/agent/final_report.txt <<'ORACLE_EOF'
<<<ANSWER key=Q000>>>
PLAT-1087=p.rossi,In Progress;
<<<ANSWER END>>>
<<<ANSWER key=Q001>>>
PLAT-1010.blockers=none;
<<<ANSWER END>>>
<<<ANSWER key=Q002>>>
search.Blocked=2;
<<<ANSWER END>>>
<<<ANSWER key=Q003>>>
PLAT-1115=unassigned,Open;
<<<ANSWER END>>>
<<<ANSWER key=Q004>>>
PLAT-1037=n.ivanova,Open;
<<<ANSWER END>>>
<<<ANSWER key=Q005>>>
PLAT-1020=e.cohen,In Review;
<<<ANSWER END>>>
<<<ANSWER key=Q006>>>
PLAT-1047=unassigned,Won't Do;
<<<ANSWER END>>>
<<<ANSWER key=Q007>>>
web.In_Review=2;
<<<ANSWER END>>>
<<<ANSWER key=Q008>>>
PLAT-1006=PLAT-1016;
<<<ANSWER END>>>
<<<ANSWER key=Q009>>>
PLAT-1062=t.nguyen,Won't Do;
<<<ANSWER END>>>
<<<ANSWER key=Q010>>>
PLAT-1010.blockers=none;
<<<ANSWER END>>>
<<<ANSWER key=Q011>>>
web.In_Review=0;
<<<ANSWER END>>>
<<<ANSWER key=Q012>>>
PLAT-1203.blockers=none;
<<<ANSWER END>>>
<<<ANSWER key=Q013>>>
PLAT-1211=n.ivanova,Open;
<<<ANSWER END>>>
<<<ANSWER key=Q014>>>
PLAT-1009=PLAT-1055;
<<<ANSWER END>>>
<<<ANSWER key=Q015>>>
PLAT-1037=PLAT-1103;
<<<ANSWER END>>>
<<<ANSWER key=Q016>>>
PLAT-1015=a.berg,Done;
<<<ANSWER END>>>
<<<ANSWER key=Q017>>>
PLAT-1039=m.okafor,Open;
<<<ANSWER END>>>
<<<ANSWER key=Q018>>>
PLAT-1032=PLAT-1015;
<<<ANSWER END>>>
<<<ANSWER key=Q019>>>
PLAT-1139.labels=q3-goal;
<<<ANSWER END>>>
<<<ANSWER key=Q020>>>
mobile.In_Review=1;
<<<ANSWER END>>>
<<<ANSWER key=Q021>>>
PLAT-1168=f.costa,Blocked;
<<<ANSWER END>>>
<<<ANSWER key=Q022>>>
infra.Blocked=4;
<<<ANSWER END>>>
<<<ANSWER key=Q023>>>
PLAT-1108=PLAT-1043;
<<<ANSWER END>>>
<<<ANSWER key=Q024>>>
PLAT-1158=h.sato,Open;
<<<ANSWER END>>>
<<<ANSWER key=Q025>>>
PLAT-1126.blockers=PLAT-1135;
<<<ANSWER END>>>
<<<ANSWER key=Q026>>>
infra.Open=14;
<<<ANSWER END>>>
<<<ANSWER key=Q027>>>
PLAT-1252=unassigned,Open;
<<<ANSWER END>>>
<<<ANSWER key=Q028>>>
PLAT-1027=PLAT-1187;
<<<ANSWER END>>>
<<<ANSWER key=Q029>>>
PLAT-1227=dana.k,Blocked;
<<<ANSWER END>>>
<<<ANSWER key=Q030>>>
PLAT-1114=li.wei,Open;
<<<ANSWER END>>>
<<<ANSWER key=Q031>>>
infra.In_Review=0;
<<<ANSWER END>>>
<<<ANSWER key=Q032>>>
PLAT-1041=dana.k,Done;
<<<ANSWER END>>>
<<<ANSWER key=Q033>>>
PLAT-1135.blockers=none;
<<<ANSWER END>>>
<<<ANSWER key=Q034>>>
PLAT-1071=PLAT-1017;
<<<ANSWER END>>>
<<<ANSWER key=Q035>>>
PLAT-1173=PLAT-1166;
<<<ANSWER END>>>
<<<ANSWER key=Q036>>>
billing.Open=8;
<<<ANSWER END>>>
<<<ANSWER key=Q037>>>
billing.Open=8;
<<<ANSWER END>>>
<<<ANSWER key=Q038>>>
search.Blocked=4;
<<<ANSWER END>>>
<<<ANSWER key=Q039>>>
data.Open=11;
<<<ANSWER END>>>
<<<ANSWER key=Q040>>>
PLAT-1055=li.wei,Won't Do;
<<<ANSWER END>>>
<<<ANSWER key=Q041>>>
PLAT-1022=t.nguyen,Done;
<<<ANSWER END>>>
<<<ANSWER key=Q042>>>
PLAT-1044=PLAT-1074;
<<<ANSWER END>>>
<<<ANSWER key=Q043>>>
data.In_Progress=5;
<<<ANSWER END>>>
ORACLE_EOF
