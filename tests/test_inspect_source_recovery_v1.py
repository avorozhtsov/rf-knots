import hashlib
import json

import pytest
import inspect_source_recovery_v1 as I


def test_pin_and_final_boundary(tmp_path):
    p=tmp_path/'metadata.json';p.write_text(json.dumps(dict(a=1)))
    r=I.Reads();expected=hashlib.sha256(p.read_bytes()).hexdigest()
    assert r.read(p,expected)['body']==dict(a=1)
    r.finish()
    p.write_text(json.dumps(dict(a=2)))
    with pytest.raises(ValueError):r.finish()
    with pytest.raises(ValueError):r.read(p)


def test_wrong_sha_refuses(tmp_path):
    p=tmp_path/'metadata.json';p.write_text('{}')
    with pytest.raises(ValueError):I.Reads().read(p,'0'*64)


def test_existing_namespace_refuses_before_incident_read(tmp_path,monkeypatch):
    monkeypatch.setattr(I.Reads,'read',lambda *a: pytest.fail('must not inspect after existingnamespace'))
    with pytest.raises(ValueError):I.inspect(str(tmp_path),'unused','0'*64,1,'verified_reduction_search_v28')
