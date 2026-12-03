"""Official RT758 policy entry point connecting _2_scene.py / eval_fast.py to fast_assembly."""
import os

from fast_assembly.controller import Controller
from fast_assembly.mission import run_mission

_CTRL = None


def act(observation):
    global _CTRL
    if _CTRL is None:
        _CTRL = Controller(mission_fn=run_mission)
    return _CTRL.act(observation)


def serve(pipe):
    """Child-process loop called by _2_scene.py (and tools/eval_fast.py)."""
    global _CTRL
    _CTRL = Controller(mission_fn=run_mission)
    try:
        while True:
            obs = pipe.recv()
            if obs is None:
                break
            pipe.send(_CTRL.act(obs))
    except EOFError:
        pass
