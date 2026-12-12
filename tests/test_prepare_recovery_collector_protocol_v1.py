"""Metadata-only fixture protocol; no archive/workload invocation."""
import json
from types import SimpleNamespace
import pytest
import prepare_recovery_collector_protocol_v1 as P


@pytest.fixture
def setup(tmp_path,monkeypatch):
    import recovery_collector_controller_v1 as C
    import recovery_collector_worker_v1 as W
    import v33_phase_evidence_v3 as E
    (tmp_path/'artifacts').mkdir();monkeypatch.chdir(tmp_path)
    calls=[];ref=dict(spec='spec',spec_sha256='specsha')
    expected={**C.FIXED,**W.DEPENDENCIES,**P.CONTROLLER}
    class Reads:
        def __init__(self,root):pass
        def read(self,name,sha=None,**kwargs):
            calls.append((name,sha))
            body={}
            if name=='artifacts/continuous-r2-current-training.json':body=ref
            elif name.endswith('/report.json'):
                old={f'scripts/old-{i}.py':'f'*64 for i in range(142)}
                old[str(tmp_path/'scripts/old-0.py')]='f'*64
                body=dict(inputs=old)
            elif 'runtime' in name:body=dict(files={})
            return dict(body=body,sha256=expected.get(name,'e'*64))
        def absent(self,name):return not (tmp_path/name).exists()
        def pins(self,values):pass
        def finish(self):calls.append(('finish',None))
    monkeypatch.setattr(E,'ReadSet',Reads)
    monkeypatch.setattr(C,'check_review',lambda *args:None)
    return tmp_path,ref,calls,lambda:P.prepare(tmp_path,ref_sha='refsha',spec='spec',spec_sha='specsha',own_sha='ownsha',own_test_sha='testsha')


def test_freeze_protocol_once_without_launch(setup):
    root,_,calls,run=setup
    result=run();body=json.loads((root/'artifacts/random-TRAIN-recovery-protocol-v1/PLAN.json').read_text())
    assert body['arguments']['windows']==4 and body['worker_cpu']+body['controller_cpu']+4==7200
    assert not body['source_installation_authorized'] and not body['native_launch_authorized']
    assert not body['prefix_aware_enabled'] and body['first_failure_stop']
    assert ('scripts/prepare_recovery_collector_protocol_v1.py','ownsha') in calls
    assert not (root/'artifacts/random-TRAIN-recovery-controller-v1').exists()
    with pytest.raises(FileExistsError):run()


def test_wrong_current_identity_refuses_before_protocol_creation(setup):
    root,ref,_,run=setup;ref['spec']='changed'
    with pytest.raises(ValueError,match='REF/spec'):run()
    assert not (root/'artifacts/random-TRAIN-recovery-protocol-v1').exists()


def test_existing_attempt_never_gets_another_protocol(setup):
    root,_,_,run=setup;(root/'artifacts/random-TRAIN-recovery-controller-v1').mkdir()
    with pytest.raises(ValueError,match='existing attempt'):run()
    assert not (root/'artifacts/random-TRAIN-recovery-protocol-v1').exists()
