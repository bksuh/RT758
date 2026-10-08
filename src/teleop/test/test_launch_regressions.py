"""Regressions for missing controllers and continuously published clutch input."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

from launch import LaunchContext
from launch_ros.actions import Node
from std_msgs.msg import Bool

from teleop.cartesian_teleop import CartesianTeleopNode


def test_default_launch_starts_controller():
    path = Path(__file__).parents[1] / 'launch' / 'teleop.launch.py'
    spec = importlib.util.spec_from_file_location('teleop_launch', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    context = LaunchContext()
    entities = module.generate_launch_description().entities
    for entity in entities:
        if type(entity).__name__ == 'DeclareLaunchArgument':
            entity.execute(context)
    active = [str(e.node_executable) for e in entities
              if isinstance(e, Node) and (e.condition is None or e.condition.evaluate(context))]
    assert 'cartesian_teleop' in active


def test_repeated_engaged_clutch_does_not_reset_anchor():
    sentinel = object()
    node = SimpleNamespace(clutch_engaged=True, anchor=sentinel,
                           get_logger=lambda: SimpleNamespace(info=lambda *args: None))
    CartesianTeleopNode._on_clutch(node, Bool(data=True))
    assert node.anchor is sentinel
