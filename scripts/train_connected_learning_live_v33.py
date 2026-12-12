"""Guarded rollout-aware continuation. STAGED: no released v33 spec exists."""
from pathlib import Path
import torch
import train_connected_learning_live_v30 as previous
import balanced_rollout_preferences_v33 as balanced
from build_mcts_training_supervision import sha
from run_continuous_train_mcts_v1 import read

PROTOCOL=Path('artifacts/connected-learning-live-v33-protocol.json')


def setup(path):
    # Fail closed before touching optimizer/model on an accidental staged launch.
    settings=read(path)
    if settings.get('version')!='connected-v33':
        raise ValueError('an immutable released v33 spec is required')
    release_path=Path(settings['rollout_release'])
    if sha(release_path)!=settings['rollout_release_sha256']:
        raise ValueError('v33 preflight release SHA differs')
    release=read(release_path)
    if release['status']!='passed_v33_cutover_preflight':
        raise ValueError('v33 has not passed cutover preflight')
    for key in ['rollout_teacher','rollout_teacher_sha256','D_origin','D_origin_sha256',
                'rollout_ownership_registry','rollout_ownership_registry_sha256']:
        if release[key]!=settings[key]:
            raise ValueError('cutover origin/teacher changed')
    for p,h in release['inputs'].items():
        if sha(Path(p))!=h:raise ValueError('release input changed:'+p)
    s,order,frozen=previous.setup(path)
    out=Path(s['out']);saved=None
    if (out/'manifest.json').exists():
        manifest=read(out/'manifest.json')
        if manifest['checkpoints']:
            entry=manifest['checkpoints'][-1];checkpoint=out/entry['file']
            if sha(checkpoint)!=entry['sha256']:raise ValueError('resume checkpoint SHA differs')
            saved=torch.load(checkpoint,map_location='cpu',weights_only=False)
    if saved is None:saved=torch.load(s['parent'],map_location='cpu',weights_only=False)
    balanced.initialize(s,saved)
    # initialize resets caches; reconstruct and verify the same pinned registry
    # before any native optimizer object/update is created by the core.
    ownership=balanced.rollout.ownership.get_registry(s)
    balanced.base.train_step=balanced.train_step
    balanced.base.CONFIG.update(
        objective='verified_root_and_rollout_preferences_full_norm_v33',
        positive_scope='root_and_verified_nonmechanical_spent_resource_TRAIN_states',
        rollout_policy_weights={'root':.5,'intermediate':.5},
        rollout_retention_KL_weight=.1,rollout_retention_inside_MCTS=True,
        rollout_teacher_sha256=s['rollout_teacher_sha256'],
        rollout_ownership_registry_sha256=s['rollout_ownership_registry_sha256'],
        rollout_release_sha256=s['rollout_release_sha256'],
        D_origin_sha256=s['D_origin_sha256'])
    for p in [Path(__file__),Path(balanced.__file__),Path(balanced.rollout.__file__),
              Path('tests/test_rollout_preferences_v33.py'),release_path,
              Path(s['rollout_teacher']),Path(s['D_origin']),PROTOCOL,
              Path(balanced.rollout.ownership.__file__),Path(s['rollout_ownership_registry']),
              Path('tests/test_rollout_ownership_v33.py')]:
        frozen[str(p)]=sha(p)
    frozen.update(ownership['inputs'])
    return s,order,frozen


if __name__=='__main__':
    core=previous.parent.parent.connected.old.guard.core
    core.PROTOCOL=PROTOCOL
    core.setup=setup
    core.numerical_gate=balanced.numerical_gate
    core.main()
