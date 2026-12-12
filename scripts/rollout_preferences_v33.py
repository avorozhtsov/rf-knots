"""Verified TRAIN witness decisions, actual resources, no heldout/search calls.

This is a staged correction, not a universal no-forgetting guarantee. The
frozen teacher is the cutover model, never a replacement for the live state.
"""
import hashlib
import json
import random
from collections import OrderedDict

import torch
from rf_knots import mcts_loop as M
from rf_knots.cost_mcts_rollout import advance
from rf_knots.evidence import SemanticAction, UnknotWitness
from rf_knots.site_proposals import proposal_candidates
from verified_reduction_search_v28 import automatic_action
from pretrained_raster_policy import policy_log_probabilities
import rollout_ownership_v33 as ownership

_CACHE = OrderedDict()
_TEACHER = None
_TEACHER_ID = None


def reset():
    global _TEACHER, _TEACHER_ID
    _CACHE.clear()
    _TEACHER = _TEACHER_ID = None
    ownership.reset()


def verified_decisions(row, instance):
    """Extract geometric decisions; replay alone is NOT TRAIN permission.

    No normalization, budget reset, automatic-move imitation, reference labels,
    invented action pool, or negative labels for unobserved/unsolved states.
    A full-root rollout context is used: its visited set contains the prefix.
    """
    if (row.get('origin') != 'MCTS_best_success_not_reference'
            or row.get('gradient_scope') != 'exact_zero_spent_TRAIN_root_only'):
        raise ValueError('only independently admitted MCTS TRAIN paths allowed')
    context = (instance.word, instance.strands, instance.spec.max_len,
               instance.spec.max_strands, instance.cap_moves, instance.cap_crossing_changes,
               instance.spec.cyclic_band_generators)
    fingerprint = hashlib.sha256(json.dumps(
        [row['witness'], row['root_action'], row['achieved'], context],
        sort_keys=True).encode()).hexdigest()
    ident = row['path_id']
    if ident in _CACHE:
        before, decisions = _CACHE[ident]
        if before != fingerprint:
            raise ValueError('immutable path changed under cached trajectory')
        _CACHE.move_to_end(ident)
        return decisions
    witness = UnknotWitness.from_dict(row['witness'])
    witness.verify()
    if (witness.start.word != instance.word or witness.start.strands != instance.strands
            or witness.max_len != instance.spec.max_len or witness.max_strands != instance.spec.max_strands
            or witness.cyclic_band_generators != instance.spec.cyclic_band_generators
            or witness.moves > instance.cap_moves
            or witness.crossing_changes > instance.cap_crossing_changes
            or witness.moves != row['achieved']['moves']
            or witness.crossing_changes != row['achieved']['cc']
            or not witness.steps
            or witness.steps[0].action != SemanticAction(**row['root_action'])):
        raise ValueError('witness/root/resource/achieved identity differs')
    state = M.SearchState(instance.word, instance.strands, 0, 0)
    visited = {state.key}
    decisions = []
    for item in witness.steps:
        action = item.action.to_flat(instance.spec)
        after = advance(instance, state, action)
        if (after.word != item.after.word or after.strands != item.after.strands
                or after.key in visited):
            raise ValueError('replay mismatch or cyclic successful path')
        # Same bounded proposals and repeated-state filter as a root rollout.
        if state.used_moves > 0:
            actions = tuple(a for a in proposal_candidates(instance, state, 4)
                            if advance(instance, state, a).key not in visited)
            if (action in actions and len(actions) > 1
                    and automatic_action(instance, state, actions) is None):
                decisions.append((state, actions, action))
        visited.add(after.key)
        state = after
    if state.key != M.SOLVED:
        raise ValueError('successful witness did not solve')
    result = tuple(decisions)
    _CACHE[ident] = (fingerprint, result)
    if len(_CACHE) > 2048:
        _CACHE.popitem(last=False)
    return result


def permitted_decisions(row,instance,settings):
    registry=ownership.get_registry(settings)  # fail closed even for an empty path
    return tuple(d for d in verified_decisions(row,instance)
                 if ownership.allowed_state(d[0],registry))


def decision_index(path_id, step, count):
    if count < 1:
        raise ValueError('empty decision population')
    # Independent of global RNG, source parity and CC-weight parity.
    token = f'rollout-v33:{path_id}:{step}'.encode()
    return int.from_bytes(hashlib.sha256(token).digest(), 'big') % count


def teacher(settings, device):
    """Load an immutable frozen actor without advancing any training RNG."""
    global _TEACHER, _TEACHER_ID
    identity = (settings['rollout_teacher'], settings['rollout_teacher_sha256'], str(device))
    if _TEACHER is not None:
        if identity != _TEACHER_ID:
            raise ValueError('teacher changed inside a training process')
        return _TEACHER
    from pathlib import Path
    from build_mcts_training_supervision import sha
    from train_joint_f_r2_r4_v1 import load_actor
    path = Path(identity[0])
    if sha(path) != identity[1]:
        raise ValueError('cutover teacher SHA differs')
    cpu_rng = torch.get_rng_state()
    python_rng = random.getstate()
    mps_rng = torch.mps.get_rng_state() if device.type == 'mps' else None
    try:
        net, _ = load_actor()
        net.encoder.graph_rounds = 2
        saved = torch.load(path, map_location='cpu', weights_only=False)
        net.load_state_dict(saved['model'], strict=True)
        net.to(device).eval().requires_grad_(False)
        _TEACHER, _TEACHER_ID = net, identity
    finally:
        torch.set_rng_state(cpu_rng)
        random.setstate(python_rng)
        if mps_rng is not None:
            torch.mps.set_rng_state(mps_rng)
    return _TEACHER


def intermediate_loss(net, row, instance, step, settings):
    decisions = permitted_decisions(row, instance, settings)
    if not decisions:
        return None
    index = decision_index(row['path_id'], step, len(decisions))
    state, actions, action = decisions[index]
    request = [(instance, state, actions)]
    logp = policy_log_probabilities(net, request)[0, :len(actions)]
    with torch.no_grad():
        fixed = teacher(settings, next(net.parameters()).device)
        teacher_logp = policy_log_probabilities(fixed, request)[0, :len(actions)]
        teacher_p = teacher_logp.exp()
    # All teacher targets are detached; no frozen actor optimizer or RNG draws.
    kl = (teacher_p * (teacher_logp - logp)).sum().clamp_min(0.)
    nll = -logp[actions.index(action)]
    return dict(loss=nll, kl=kl, decisions=len(decisions), index=index,
                used_moves=state.used_moves, used_cc=state.used_cc,
                actions=len(actions), verified_action=action,
                teacher_good_probability=float(teacher_p[actions.index(action)]),
                current_good_probability=float(logp[actions.index(action)].detach().exp()))
