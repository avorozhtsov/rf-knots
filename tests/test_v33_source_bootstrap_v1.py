import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

import pytest

import v33_source_bootstrap_v1 as b


def prepare(tmp_path,monkeypatch,code,site_code=''):
    monkeypatch.chdir(tmp_path)
    script=tmp_path/'scripts/collect_connected_learning_v33_source_v1.py'
    script.parent.mkdir()
    script.write_text(code)
    site=tmp_path/'scripts/compact_runtime_v31a/sitecustomize.py'
    site.parent.mkdir();site.write_text(site_code)
    (tmp_path/'artifacts/random-TRAIN-stream-v33').mkdir(parents=True)
    def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
    pins={str(p.relative_to(tmp_path)):digest(p) for p in (script,site)}
    protocol=tmp_path/'artifacts/random-TRAIN-recovery-protocol-v1/PLAN.json'
    protocol.parent.mkdir();protocol.write_text(json.dumps(dict(reviewed_inputs=pins)))
    protocol_sha=digest(protocol)
    contract=tmp_path/'artifacts/connected-learning-live-v33/source-binding.json'
    contract.parent.mkdir();contract.write_text(json.dumps(dict(inputs=dict(pins,**{
        str(protocol.relative_to(tmp_path)):protocol_sha}))))
    command=b.command(tmp_path,1621,digest(script),
        ['--binding',str(contract.relative_to(tmp_path)),'--binding-sha256',digest(contract)],
                      parent_pid=os.getpid())
    # Only the frozen metadata protocol digest is substituted in this fixture.
    # No real RF archive/model is imported; bootstrap/cap code is unchanged.
    command[2]=command[2].replace(
        '7fcf8e749a0486c95eac19616bf341cdd68a049ab18ebeaefd36a86ba8711a41',protocol_sha)
    env=dict(os.environ,RF_KNOTS_COMPACT_ROOT=str(tmp_path),RF_KNOTS_COMPACT_V31='1',
             RF_KNOTS_COMPACT_WRITE='1',PYTHONDONTWRITEBYTECODE='1')
    return command,env


def test_real_disposable_preimport_caps_and_fork_refusal(tmp_path,monkeypatch):
    command,env=prepare(tmp_path,monkeypatch,
        'import resource,signal,json,os\n'
        'try:\n os.fork()\nexcept RuntimeError:\n blocked=True\n'
        'print(json.dumps(dict(cpu=resource.getrlimit(resource.RLIMIT_CPU),'
        'alarm=signal.getitimer(signal.ITIMER_REAL)[0],blocked=blocked)))\n')
    result=subprocess.run([sys.executable,*command],env=env,capture_output=True,text=True,timeout=10)
    assert result.returncode == 0,result.stderr
    proof=json.loads(result.stdout)
    assert proof['cpu']==[1725,1725] and 0<proof['alarm']<=3600 and proof['blocked']
    assert (tmp_path/'artifacts/random-TRAIN-stream-v33/bootstrap-001621/BOOTSTRAP_STARTED').is_file()
    with pytest.raises(ValueError,match='consumed'):
        b.command(tmp_path,1621,'a'*64,[],parent_pid=os.getpid())


def test_real_site_import_stall_is_kernel_bounded(tmp_path,monkeypatch):
    command,env=prepare(tmp_path,monkeypatch,'raise AssertionError("must not reach workload")\n',
                        site_code='import time\ntime.sleep(20)\n')
    # Absolute deadline set BEFORE child creation, never renewed by site/main.
    command[4]=str(time.monotonic()+0.5)
    result=subprocess.run([sys.executable,*command],env=env,capture_output=True,text=True,timeout=5)
    assert result.returncode == -signal.SIGALRM,result.stderr
    assert (tmp_path/'artifacts/random-TRAIN-stream-v33/bootstrap-001621/BOOTSTRAP_STARTED').is_file()


def test_unreviewed_import_bytes_refused_before_site(tmp_path,monkeypatch):
    command,env=prepare(tmp_path,monkeypatch,'raise AssertionError("workload must not run")\n')
    (tmp_path/'scripts/compact_runtime_v31a/sitecustomize.py').write_text('print("BAD_IMPORT")\n')
    result=subprocess.run([sys.executable,*command],env=env,capture_output=True,text=True,timeout=5)
    assert result.returncode != 0 and 'BAD_IMPORT' not in result.stdout


@pytest.mark.parametrize('cursor',[True,1620,1622,1624])
def test_no_partial_cursor(tmp_path,monkeypatch,cursor):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError):b.command(tmp_path,cursor,'a'*64,[],parent_pid=os.getpid())
