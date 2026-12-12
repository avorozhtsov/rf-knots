"""Six actual-phase isolated CPU technical updates; no canary waiver or export."""
import argparse
import copy
import random
from pathlib import Path


def run(settings):
    import torch
    import balanced_rollout_preferences_v33 as balanced
    import train_additive_root_only_r2_v3 as prior
    import train_continuous_additive_r2_v11 as generic
    from train_continuous_hourly_r2_v15 import exact_tree
    from connected_learning_supervisor_v30 import finite
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    s = settings
    if sha(Path(s['parent'])) != s['parent_sha256']:
        raise ValueError('parent changed before isolated CPU proof')
    saved = torch.load(s['parent'], map_location='cpu', weights_only=False)
    finite(saved)
    torch.set_num_threads(1)
    prior.setup_training()
    base = balanced.base
    net, obj = base.load_actor()
    net.encoder.graph_rounds = 2
    head = base.AuxiliaryCostHead()
    for key, model in [('model', net), ('objective', obj), ('auxiliary_head', head)]:
        model.load_state_dict(saved[key])
        if not exact_tree(saved[key], model.state_dict()):
            raise ValueError('CPU model restore differs')
    opt = torch.optim.AdamW([*net.parameters(), *obj.parameters(), *head.parameters()],
                            lr=5e-5, weight_decay=.01)
    opt.load_state_dict(copy.deepcopy(saved['optimizer']))
    if len(opt.state) != 71 or not exact_tree(saved['optimizer'], opt.state_dict()):
        raise ValueError('CPU AdamW restoration differs')
    torch.set_rng_state(saved['torch_rng']);random.setstate(saved['rng'])
    balanced.initialize(s, saved)
    registry = balanced.rollout.ownership.get_registry(s)
    rng_before = torch.get_rng_state().clone()
    teacher = balanced.rollout.teacher(s, torch.device('cpu'))
    if not torch.equal(rng_before, torch.get_rng_state()):
        raise ValueError('teacher changed RNG')
    teacher_before = {k: v.clone() for k, v in teacher.state_dict().items()}
    generic.SETTINGS = s;prior.BANK = Path(s['bank']);prior.START_STEP = s['sampler_origin_step']
    order = generic.initialize_order()
    results = []
    for offset in range(6):
        step = saved['step'] + offset
        _, group, _ = generic.selected_group(order, step)
        before = copy.deepcopy(opt.state_dict())
        metrics = balanced.train_step(net, obj, head, opt, group, step)
        balanced.numerical_gate(metrics)
        for key, state in before['state'].items():
            delta = float(opt.state_dict()['state'][key]['step']) - float(state['step'])
            if not 0 <= delta <= 1:
                raise ValueError('AdamW step/reset failure')
        results.append(metrics)
    finite([net.state_dict(), obj.state_dict(), head.state_dict(), opt.state_dict()])
    if not exact_tree(teacher_before, teacher.state_dict()) or any(p.requires_grad for p in teacher.parameters()):
        raise ValueError('frozen teacher changed')
    if sha(Path(s['parent'])) != s['parent_sha256']:
        raise ValueError('parent mutated during CPU proof')
    inputs = {str(Path(p)): sha(Path(p)) for p in [__file__,
        'scripts/balanced_rollout_preferences_v33.py', 'scripts/rollout_preferences_v33.py',
        'scripts/rollout_ownership_v33.py', s['rollout_ownership_registry'],
        s['rollout_teacher'], s['parent']]}
    inputs.update(registry['inputs'])
    return dict(status='passed_v33_round_CPU_technical', updates=6, AdamW_states=71,
                source_sha256=s['parent_sha256'],
                positive_bank_sha256=s['positive_bank_sha256'],
                random_positive_bank_sha256=s['random_positive_bank_sha256'],
                results=results, inputs=inputs, weights_saved=False, active_clock_modified=False,
                teacher_frozen=True, teacher_RNG_neutral=True, exact_CPU_restore=True)


if __name__ == '__main__':
    from run_continuous_train_mcts_v1 import read
    from v33_cutover_artifacts_v1 import MetadataDirectory
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--settings', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    with MetadataDirectory(args.out.resolve()) as directory:
        directory.publish_once('STARTED.json', {'settings': str(args.settings), 'retry': False})
        report = run(read(args.settings))
        directory.publish_once('report.json', report)
