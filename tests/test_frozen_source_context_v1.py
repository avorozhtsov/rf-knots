import pytest
import frozen_source_context_v1 as F


def raw(word, strands=3):
    return dict(word=list(word), strands=strands)


def witness(start, after=()):
    return dict(start=raw(start), steps=[dict(after=raw(w)) for w in after])


def norm(word, strands):
    return tuple(word), strands


def test_novelty_is_not_heldout_and_empty_failed_roster_counts():
    result = F.reconstruct([(7, 2)], [], [],
        [dict(rows=[]), dict(rows=[dict(query_group=[99, 1], witness=witness([1, 2]))])],
        [dict(instance=raw([2, 1]))], norm)
    assert result['groups'] == frozenset([(7, 2)])
    assert not result['protected']
    assert result['known'] == frozenset([((1, 2), 3), ((2, 1), 3)])


def test_panel_root_always_protected_intermediate_normalized_length_threshold():
    panel = dict(rows=[dict(query_group=[8, 1], witness=witness([1], [[2]*19, [2]*20]))])
    result = F.reconstruct([], [], [panel], [], [], norm)
    assert result['groups'] == frozenset([(8, 1)])
    assert ((1,), 3) in result['protected']
    assert ((2,)*19, 3) not in result['protected']
    assert ((2,)*20, 3) in result['protected']
    assert result['protected'] <= result['known']


def test_normalized_threshold_not_raw_length_for_panel():
    def shortened(word, strands): return tuple(word[:1]), strands
    result = F.reconstruct([], [], [dict(rows=[dict(witness=witness([1], [[2]*25]))])], [], [], shortened)
    assert result['protected'] == frozenset([((1,), 3)])


def test_held_raw_states_and_bank_groups():
    result = F.reconstruct([], [((1, 2), 3)], [], [],
        [dict(groups=[dict(instance=raw([2, 2])), dict(instance=raw([1, 1]))])], norm)
    assert len(result['protected']) == 1 and len(result['known']) == 3


def test_duplicate_roster_observations_do_not_weight_keys():
    roster = dict(rows=[dict(witness=witness([1, 2]))]*4)
    a = F.reconstruct([], [], [], [roster]*3, [], norm)
    b = F.reconstruct([], [], [], [dict(rows=roster['rows'][:1])], [], norm)
    assert a == b and F.set_sha(a['known']) == F.set_sha(b['known'])


@pytest.mark.parametrize('value', [raw([0]), raw([3]), raw([True]), raw([1], True),
                                  dict(word=[1], strands=3, cyclic_band_generators=True)])
def test_invalid_raw_state(value):
    with pytest.raises(ValueError): F.state(value)


@pytest.mark.parametrize('row', [{}, dict(groups=None)])
def test_missing_bank_instance_refuses(row):
    with pytest.raises(ValueError): F.reconstruct([], [], [], [], [row], norm)


@pytest.mark.parametrize('roster', [{}, [], dict(rows=None)])
def test_missing_roster_rows_refuses(roster):
    with pytest.raises(ValueError): F.reconstruct([], [], [], [roster], [], norm)


def test_set_digest_independent_of_order():
    assert F.set_sha([(2, 1), (1, 2)]) == F.set_sha([(1, 2), (2, 1)])


def test_empty_F_group_row_matches_existing_registry_semantics():
    result = F.reconstruct([], [], [], [], [dict(groups=[])], norm)
    assert not result['known']
