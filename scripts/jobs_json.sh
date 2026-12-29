#!/bin/bash
# job table for the workbook (run on the login node; standard library only)
cd "$(dirname "$0")/.."
sacct -u "$USER" -S 2026-12-24T14:00 -X -n -P -o jobid,jobname,state,elapsedraw,nodelist,start,end | python3 -c "
import sys, json
out = {}
for l in sys.stdin:
    j, name, state, el, node, start, end = l.rstrip('\n').split('|')
    gpu = 'T4' if '-t4-' in node else 'A10' if '-a10-' in node else 'A40' if '-a40-' in node else 'L40S' if 'l40s' in node else 'L4' if '-l4-' in node else 'V100' if node.startswith('nv-ai') else ''
    out[name] = dict(jobid=j, state=state.split()[0], hours=round(int(el or 0) / 3600, 2), node=node, gpu=gpu, start=start, end=end)   # the latest job of a name wins
json.dump(out, open('out/jobs.json', 'w'), indent=1)
print(len(out), 'job names')
"
