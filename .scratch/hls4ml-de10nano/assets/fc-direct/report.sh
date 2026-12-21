#!/bin/bash
# PROTOTYPE. report.sh <project dir>: exports the IP and prints the compiler's estimates
ulimit -v $((${MEM_GB:-40}*1000000))   # the compiler can use over 88 GB on these designs
mkdir -p $1/b_ip && cd $1/b_ip && cmake .. >cmake.log 2>&1 && s=$SECONDS && timeout ${LIMIT:-280} make fpga_ip_export >make.log 2>&1; r=$?; echo "$(basename $1) ip exit $r $((SECONDS-s))s"
python3 - <<'P'
import json,glob
f=glob.glob("*.prj/reports/resources/json/summary.json")
if f:
    s=json.load(open(f[0]))["estimatedResources"]
    for c in s["children"]: print("  %-60s"%c["name"][:60],c["data"],c.get("data_percent",""))
P
