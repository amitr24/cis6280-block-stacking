#!/bin/bash
#SBATCH --job-name=cis6280-recovery-report
#SBATCH --partition=p_nlp
#SBATCH --account=p_nlp
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:10:00
set -euo pipefail
cd "${PLAN3_REPO:?}"
export PYTHONPATH="$PLAN3_REPO"
"${PLAN3_PYTHON:?}" -m experiments.nlpgpu.plan3.run report --out "${PLAN3_OUT:?}"
"$PLAN3_PYTHON" - <<'PY'
import json
import os
from pathlib import Path
from experiments.nlpgpu.plan3.run import atomic

out = Path(os.environ['PLAN3_OUT'])
summary = json.loads((out/'summary.json').read_text())
rows = {r['name']: r for r in summary['results']}
if any(r['n'] != r['expected'] for r in rows.values()):
    raise SystemExit('Incomplete paired pilot')
recovery = rows['alpha50_recovery']['comparisons']
events = summary['diagnostics']['alpha50_recovery']['recovery_events']
promote = (events > 0 and recovery['baseline']['ratio'] <= 3
           and recovery['baseline']['delta'] > 0 and recovery['alpha50_legacy']['delta'] > 0)
alpha = rows['alpha50_legacy']['comparisons']['baseline']
fallback = 'alpha50_legacy' if alpha['ratio'] <= 3 else 'baseline'
decision = dict(
    manifest=summary['manifest'],
    recommended_planner='alpha50_recovery' if promote else fallback,
    recovery_events=events,
    recovery_comparisons=recovery,
    rationale='Recovery must activate, beat both controls on paired mean, and stay within 3x. '
              'Otherwise favor the historical alpha50, subject to the compute cap.',
)
atomic(out/'recommendation.json', decision)
print(json.dumps(decision, indent=2))
PY
