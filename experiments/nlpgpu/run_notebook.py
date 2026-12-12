"""Plain-Python driver for cis6280_multigpu_minimal_screen.ipynb (the handoff's allowed alternative to nbconvert).

Runs the notebook's code cells in order, unchanged, in one namespace. The only changes:
  * CIS6280_SELECTED=a,b,c   overrides SELECTED (used for the smoke test; unset for the real screen)
  * CIS6280_SCENES=N         overrides SCENES_PER_SEED
  * display() prints tables; plt.show() saves OUT/screen.png
  * CIS6280_BUNDLE=1         also runs the export cell (zip of results)
  * CIS6280_DRAW=N           overrides SCENE_DRAW_SEED (a different draw = new scenes)
  * CIS6280_EXTRA='{"name":{...}}'  adds advanced configs, cfg(**kwargs), before SELECTED is checked
  * CIS6280_SCENE_LIST=a,b,c explicit scene seeds instead of the random draw (written to a
                             separate runner file, so a running job's screen_planners.py is untouched)
  * CIS6280_SCREEN_ONLY=1    stop after the episodes run (sharded jobs; analyse with analyze_confirm.py)
  * shared files in ROOT are only rewritten when their content differs (safe for concurrent jobs)
Usage: python run_notebook.py path/to/cis6280_multigpu_minimal_screen.ipynb
"""
import json, os, sys
from pathlib import Path

nb = json.loads(Path(sys.argv[1]).read_text(encoding='utf-8'))
cells = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
anchor = 'POLICY_SEEDS=[0,2,3]'
override = (anchor + "\nfor _k,_v in json.loads(os.environ.get('CIS6280_EXTRA','{}')).items(): CONFIGS[_k]=cfg(**_v)"
            "\nif os.environ.get('CIS6280_DRAW'): SCENE_DRAW_SEED=int(os.environ['CIS6280_DRAW'])"
            "\nif os.environ.get('CIS6280_SELECTED'): SELECTED=os.environ['CIS6280_SELECTED'].split(',')"
            "\nif os.environ.get('CIS6280_SCENES'): SCENES_PER_SEED=int(os.environ['CIS6280_SCENES'])"
            "\nassert all(k in CONFIGS for k in SELECTED), SELECTED\nprint('SELECTED', SELECTED, 'SCENES_PER_SEED', SCENES_PER_SEED, 'DRAW', SCENE_DRAW_SEED, flush=True)")
assert sum(anchor in c for c in cells) == 1, 'notebook layout changed'
cells = [c.replace(anchor, override) for c in cells]
SCENE_LIST = [int(x) for x in os.environ.get('CIS6280_SCENE_LIST', '').split(',') if x.strip()]
if SCENE_LIST:
    assert len(set(SCENE_LIST)) == len(SCENE_LIST), SCENE_LIST
    edits = [("selected=sorted(np.random.default_rng(m['draw'])",
              "selected=sorted(m['scenes']) if m.get('scenes') else sorted(np.random.default_rng(m['draw'])"),
             ("runner=ROOT/'screen_planners.py'", "runner=ROOT/'screen_planners_list.py'"),
             ("mpath=OUT/'manifest.json'", f"manifest['scenes']={SCENE_LIST}\nmpath=OUT/'manifest.json'"),
             (override, override + f"\nSCENES_PER_SEED={len(SCENE_LIST)}\nprint('SCENE_LIST', {SCENE_LIST}, flush=True)")]
    for old, new in edits:
        assert sum(old in c for c in cells) == 1, old
        cells = [c.replace(old, new) for c in cells]
# Several jobs share ROOT: never rewrite an identical file another job may be importing.
for name in ('source_path', 'runner'):
    var = 'PLANNER_SOURCE' if name == 'source_path' else 'RUNNER'
    old = f'{name}.write_text({var})'
    assert sum(old in c for c in cells) == 1, old
    cells = [c.replace(old, f'({name}.exists() and {name}.read_text()=={var}) or {name}.write_text({var})') for c in cells]

import matplotlib
matplotlib.use('Agg')
ns = {'__name__': '__notebook__'}
def display(x):
    print(x.to_string() if hasattr(x, 'to_string') else x, flush=True)
ns['display'] = display
for i, src in enumerate(cells):
    if os.environ.get('CIS6280_SCREEN_ONLY') == '1' and 'RUN_SCREEN=True' in cells[i - 1 if i else 0] and 'RUN_SCREEN=True' not in src:
        print('== CIS6280_SCREEN_ONLY: episodes done, skipping analysis/export', flush=True); break
    if 'shutil.make_archive' in src and os.environ.get('CIS6280_BUNDLE') != '1':
        print(f'== skipping export cell {i}', flush=True); continue
    src = src.replace('plt.show()', "plt.savefig(OUT/'screen.png',dpi=120,bbox_inches='tight')")
    print(f'== code cell {i} ({len(src)} chars)', flush=True)
    exec(compile(src, f'<notebook code cell {i}>', 'exec'), ns)
print('NOTEBOOK DONE', ns.get('OUT'), flush=True)
