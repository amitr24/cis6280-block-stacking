"""Round 2: planning track only. Every config uses the official frozen policy and world model."""
BASE = dict(candidates=16, generate=16, execute=1, tau=.25)
def p(**k): return dict(BASE, advanced=True, **{x: v for x, v in k.items() if x not in BASE}) | {x: v for x, v in k.items() if x in BASE}

SA = dict(stall_mode='skip', patience_blocks=48, alpha=.5)       # the two best official-policy ideas of round 1
ALL = dict(w_count=1., w_prog=1.)

# Nothing learned: only the three supplied files.
PURE = {
    'baseline': BASE,
    'skip_alpha': p(**SA),
    'skip_alpha_c64': p(candidates=64, **SA),
    'temp50': p(temp=.5),
    'temp75': p(temp=.75),
    'cohere30': p(cohere=.3),
    'cohere100': p(cohere=1.),
    'blend': p(candidates=32, blend=8),
    'cohere_skip_alpha': p(cohere=.5, **SA),
    'temp75_cohere_skip_alpha': p(temp=.75, cohere=.5, **SA),
}
# Same, plus the progress scorer trained by train_value.py on the course dataset.
VALUE = {
    'v_count': p(w_goal=0., w_count=1.),
    'v_prog': p(w_goal=0., w_prog=1.),
    'v_both': p(w_goal=0., **ALL),
    'v_both_c64': p(w_goal=0., candidates=64, **ALL),
    'v_goal': p(**ALL),
    'v_goal_c64': p(candidates=64, **ALL),
    'v_goal_pess': p(pess=1., **ALL),
    'v_goal_skip_alpha': p(**ALL, **SA),
    'v_goal_cohere': p(cohere=.5, **ALL),
    'v_goal_temp75': p(temp=.75, **ALL),
    'v_goal_denoise': p(denoise=8, denoise_temp=.3, **ALL),
    'v_sel': p(goal_sel='prog'),
    'v_sel_goal': p(goal_sel='prog', **ALL),
}
OFFICIAL, OWN = PURE | VALUE, {}
CONFIGS = OFFICIAL
STAGE1_SCENES, STAGE2_SCENES = 20, 50       # consecutive val scenes, unused so far and not among the scored 300
PROMOTE = dict(pure=3, value=5)             # plus the baseline
SEEDS = (0, 2, 3)
START_SEED = 103818                         # round 1 used 103242-103817
