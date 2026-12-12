"""Fail-closed permission for intermediate TRAIN labels, separate from replay.

A successful TRAIN ROOT witness is not blanket TRAIN permission for every
state reached after crossing changes. This module performs no artifact writes.
"""
from pathlib import Path
from functools import lru_cache

SCHEMA='rf-knots-rollout-ownership-v33-v1'
_CURRENT=None
_IDENTITY=None
_PANELS=None


def freeze(value):
    return tuple(freeze(x) for x in value) if isinstance(value,(list,tuple)) else value


def panel_inventory():
    return tuple(str(p) for p in sorted(Path('artifacts').glob('*/panel.json')))


def required_input_pins():
    import learning_pipeline_v30 as pipeline
    import screen_legacy_unselected_root_f_v1 as legacy
    import screen_legacy_unselected_root_f_v2 as external
    from build_mcts_training_supervision import sha
    files=[Path(__file__),Path(pipeline.__file__),Path(legacy.__file__),Path(external.__file__),
           Path('scripts/build_continuous_train_roster_v1.py'),
           Path('scripts/export_mcts_root_positives_v1.py'),
           Path('scripts/build_f_curriculum_roster_v1.py'),
           legacy.BANK/'manifest.json',*legacy.VIEWED,*legacy.ROSTERS,
           *[getattr(external,n) for n in ['LONG','SOURCE','SHORT_DEV','LONG_DEV','F_DEV','TEST150']],
           *[Path(p) for p in panel_inventory()]]
    return {**pipeline.code_pins(),**{str(p):sha(p) for p in files}}


def reset():
    global _CURRENT,_IDENTITY,_PANELS
    _CURRENT=_IDENTITY=_PANELS=None
    state_fingerprint.cache_clear()


@lru_cache(maxsize=8192)
def state_fingerprint(word,strands):
    from rf_knots.embedding_replay_corpus import invariants,owner
    from rf_knots.embedding_normalization import fast_normalize_global_view
    fp=invariants(word,strands)
    return owner(fp),(fp[0],abs(fp[1])),fast_normalize_global_view(word,strands)


def allowed_state(state,registry):
    split,group,normalized=state_fingerprint(tuple(state.word),state.strands)
    return split=='train' and group not in registry['groups'] and normalized not in registry['states']


def capture_registry():
    """RETURN a prospective protected registry; the caller must freeze/pin it.

    No TRAIN novelty/known-root set is used as heldout. No labels/scores are
    extracted from panels. The caller must use a new immutable metadata path.
    """
    import learning_pipeline_v30 as pipeline
    from build_mcts_training_supervision import sha
    groups,states,_,_=pipeline.protected_registry()
    inputs=required_input_pins()
    return dict(schema=SCHEMA,status='frozen_protected_registry_v33',
                held_groups=sorted(groups),held_states=sorted(states),inputs=inputs)


def get_registry(settings):
    global _CURRENT,_IDENTITY,_PANELS
    if not settings.get('rollout_ownership_registry') or not settings.get('rollout_ownership_registry_sha256'):
        raise ValueError('pinned intermediate ownership registry required before v33 labels')
    identity=(settings['rollout_ownership_registry'],settings['rollout_ownership_registry_sha256'])
    inventory=panel_inventory()
    if _CURRENT is not None:
        if identity!=_IDENTITY or inventory!=_PANELS:
            raise ValueError('ownership registry or protected panel inventory changed')
        return _CURRENT
    from build_mcts_training_supervision import sha
    from run_continuous_train_mcts_v1 import read
    import learning_pipeline_v30 as pipeline
    path=Path(identity[0])
    if sha(path)!=identity[1]:raise ValueError('ownership registry SHA differs')
    r=read(path)
    if r.get('schema')!=SCHEMA or r.get('status')!='frozen_protected_registry_v33':
        raise ValueError('invalid intermediate ownership snapshot')
    required=required_input_pins()
    if any(r['inputs'].get(p)!=h for p,h in required.items()):
        raise ValueError('ownership code/panel pins missing or changed')
    pipeline.pins_ok(r['inputs'])
    # Independently reconstruct coverage from the current canonical exclusion
    # sources. A hand-written or incomplete JSON cannot remove a heldout state.
    groups,states,_,_=pipeline.protected_registry()
    actual_groups={freeze(x) for x in r['held_groups']}
    actual_states={freeze(x) for x in r['held_states']}
    if actual_groups!=groups or actual_states!=states:
        raise ValueError('ownership registry does not exactly cover protected source states/groups')
    _CURRENT=dict(groups=actual_groups,states=actual_states,inputs=r['inputs'])
    _IDENTITY,_PANELS=identity,inventory
    return _CURRENT
