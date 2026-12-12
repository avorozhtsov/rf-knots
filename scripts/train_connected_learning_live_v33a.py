"""V33 integration entrypoint: unchanged formula plus explicit risk/release proof."""
from pathlib import Path
import train_connected_learning_live_v33 as staged
from v33_release_contract_v1 import validate


def setup(path):
    from run_continuous_train_mcts_v1 import read
    from build_mcts_training_supervision import sha
    settings = read(path)
    validate(settings)  # reject BEFORE model/optimizer setup
    result, order, frozen = staged.setup(path)
    for filename in [__file__, 'scripts/v33_release_contract_v1.py',
                     'scripts/connected_learning_supervisor_v33.py',
                     'scripts/check_connected_runtime_v33.py',
                     'scripts/smoke_connected_v33_round_v1.py',
                     settings['cpu_report']]:
        frozen[str(Path(filename))] = sha(Path(filename))
    return result, order, frozen


if __name__ == '__main__':
    core = staged.previous.parent.parent.connected.old.guard.core
    core.PROTOCOL = staged.PROTOCOL
    core.setup = setup
    core.numerical_gate = staged.balanced.numerical_gate
    core.main()
