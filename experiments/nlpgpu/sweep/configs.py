"""Overnight sweep: what is tested. Names are stable keys; results are stored under them."""
BASE = dict(candidates=16, generate=16, execute=1, tau=.25)
def adv(**k): return dict(BASE, advanced=True, **{x: v for x, v in k.items() if x not in BASE}) | {x: v for x, v in k.items() if x in BASE}

DN = dict(denoise=8, denoise_temp=.3)
WIN = dict(goal_sel='window', back=4, fwd=4, lead=1)
RND = dict(stall_mode='random', patience_blocks=48, stall_execute=16)

# Official frozen policy (planning track).
OFFICIAL = {
    # reference points from the earlier rounds
    'baseline': BASE,
    'denoise': adv(**DN),
    'local': adv(refine=16, rho=.75),
    # every 'advanced' config also clips plans to the valid action range before scoring; this isolates that
    'clip_only': adv(),
    # commit to a plan for longer: less dithering between samples, and proportionally cheaper
    'exec2': adv(execute=2),
    'exec4': adv(execute=4),
    'exec8': adv(execute=8),
    'denoise_exec2': adv(execute=2, **DN),
    'denoise_exec4': adv(execute=4, **DN),
    'cand64_exec4': adv(candidates=64, execute=4),
    # when to move to the next subgoal
    'tau50': adv(tau=.5),
    'tau100': adv(tau=1.),
    'adaptive': adv(adaptive=True),
    'nearest': adv(goal_mode='nearest'),
    'skip48': adv(stall_mode='skip', patience_blocks=48),
    'win_f3': adv(goal_sel='window', back=0, fwd=3, lead=1),
    'win_b4f4': adv(**WIN),
    'win_b4f4_lead2': adv(**dict(WIN, lead=2)),
    # break out of stalls
    'rand48': adv(**RND),
    'rand24': adv(stall_mode='random', patience_blocks=24, stall_execute=8),
    'commit48': adv(stall_mode='commit', patience_blocks=48, stall_execute=8),
    'motion48': adv(stall_mode='motion', patience_blocks=48, beta=.5),
    # scoring and denoise settings
    'alpha50': adv(alpha=.5),
    'denoise_t50': adv(denoise=8, denoise_temp=.5),
    'denoise_s4': adv(denoise=4, denoise_temp=.3),
    # combinations
    'denoise_rand48': adv(**DN, **RND),
    'win_rand48': adv(**WIN, **RND),
    'win_exec2_denoise': adv(execute=2, **WIN, **DN),
    'win_exec4_cand64_denoise': adv(execute=4, candidates=64, **WIN, **DN),
}
# The team's retrained policy (training track), skipped if its checkpoint is not on the cluster.
OWN = {
    'own_baseline': BASE,
    'own_denoise': adv(**DN),
    'own_exec2': adv(execute=2),
    'own_exec4': adv(execute=4),
    'own_win': adv(**WIN),
    'own_rand48': adv(**RND),
    'own_win_rand48': adv(**WIN, **RND),
    'own_win_exec2_denoise': adv(execute=2, **WIN, **DN),
}
CONFIGS = OFFICIAL | OWN
STAGE1_SCENES, STAGE2_SCENES = 20, 40       # consecutive val scenes after the scored 300
PROMOTE = dict(official=6, own=2)           # plus both baselines
SEEDS = (0, 2, 3)
START_SEED = 103242                         # first val scene after the official 300 (last is 103240)
