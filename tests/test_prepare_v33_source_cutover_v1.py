import pytest
from prepare_v33_source_cutover_v1 import review_payload,TESTS
from v33_source_binding_v1 import validate_source_contract
from v33_source_cutover_adapter_v1 import canonical_sha

def test_exact_metadata_payload_not_native_authority():
    p=review_payload({'code':'a'*64},{'status':'VERIFIED_COMPLETED_COLLECTION_NOT_INSTALLED','source_cursor':1621},
        'review','b'*64,'log','c'*64)
    validate_source_contract(p['source_binding'])
    assert canonical_sha(p['source_binding'])==p['source_binding_sha256']
    assert not p['native_launch_authorized'] and not p['formula_changed']
    assert len(TESTS)==len(set(TESTS))

@pytest.mark.parametrize('proof',[{},dict(status='READY',source_cursor=1621),
    dict(status='VERIFIED_COMPLETED_COLLECTION_NOT_INSTALLED',source_cursor=1605)])
def test_partial_recovery_not_reviewed(proof):
    with pytest.raises(ValueError):review_payload({},proof,'r','b'*64,'l','c'*64)
