import os
import subprocess
import sys
from prepare_v33_source_cutover_v2 import TEST_BOOTSTRAP,fixture_command,TESTS

def test_fixture_optin_cleared_before_site(tmp_path):
    fake=tmp_path/'sitecustomize.py'
    fake.write_text('import os\nassert "RF_KNOTS_COMPACT_ROOT" not in os.environ\n')
    code=TEST_BOOTSTRAP.split(';import pytest;')[0]+";print('isolated')"
    env=dict(os.environ,PYTHONPATH=str(tmp_path),RF_KNOTS_COMPACT_ROOT='/not-fixture',
        RF_KNOTS_COMPACT_V31='1',RF_KNOTS_COMPACT_WRITE='0')
    p=subprocess.run([sys.executable,'-S','-c',code],env=env,capture_output=True,text=True,timeout=10)
    assert p.returncode==0,p.stderr
    assert p.stdout.strip()=='isolated'

def test_command_runs_pinned_tests_after_isolation():
    command=fixture_command()
    assert command[1:3]==['-S','-c'] and command[3]==TEST_BOOTSTRAP
    assert command[-len(TESTS):]==TESTS and len(TESTS)==len(set(TESTS))
