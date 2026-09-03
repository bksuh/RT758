"""
joint_mapping.py - Joint-to-Joint mapping for RT758 course.
Maps Phantom Omni 6-DOF Master joints to ROBOTIS OMY-F3M 6-DOF Slave joints.

Mapping formulation:
q_slave = sign * scale * (q_master - offset_master) + offset_slave
"""

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union


@dataclass
class JointMappingConfig:
    master_name: str
    slave_name: str
    sign: float = 1.0
    scale: float = 1.0
    master_offset: float = 0.0
    slave_offset: float = 0.0
    slave_min_limit: float = -6.283185
    slave_max_limit: float = 6.283185
    auto_center_yaw: bool = False

    def map_value(self, master_val: float) -> float:
        eff_master = master_val
        if self.auto_center_yaw:
            eff_master = master_val - (2.0 * math.pi)

        val = self.sign * self.scale * (eff_master - self.master_offset) + self.slave_offset
        return max(self.slave_min_limit, min(self.slave_max_limit, val))


class JointMapper:
    """Master-Slave Joint-to-Joint teleoperation mapper with smoothing filter."""

    DEFAULT_CONFIGS = [
        JointMappingConfig('waist', 'joint1', sign=1.0, scale=1.0, master_offset=0.0, slave_offset=0.0),
        JointMappingConfig('shoulder', 'joint2', sign=-1.0, scale=1.0, master_offset=0.0, slave_offset=0.0),
        JointMappingConfig('elbow', 'joint3', sign=-1.0, scale=1.0, master_offset=0.0, slave_offset=0.0),
        JointMappingConfig('yaw', 'joint4', sign=1.0, scale=1.0, master_offset=0.0, slave_offset=0.0, auto_center_yaw=True),
        JointMappingConfig('pitch', 'joint5', sign=1.0, scale=1.0, master_offset=0.0, slave_offset=0.0),
        JointMappingConfig('roll', 'joint6', sign=1.0, scale=1.0, master_offset=0.0, slave_offset=0.0),
    ]

    def __init__(self, smoothing_factor: float = 1.0):
        self.smoothing_factor = max(0.01, min(1.0, smoothing_factor))
        self.configs: Dict[str, JointMappingConfig] = {cfg.master_name: cfg for cfg in self.DEFAULT_CONFIGS}
        self._previous_slave_values: Dict[str, float] = {}

    def set_config(self, master_name: str, **kwargs):
        if master_name in self.configs:
            cfg = self.configs[master_name]
            for k, v in kwargs.items():
                if hasattr(cfg, k) and v is not None:
                    setattr(cfg, k, v)

    def map_joint(self, master_name: str, master_val: float) -> Tuple[str, float]:
        if master_name not in self.configs:
            raise KeyError(f"Unknown master joint: {master_name}")

        cfg = self.configs[master_name]
        raw_val = cfg.map_value(master_val)

        if self.smoothing_factor < 1.0 and cfg.slave_name in self._previous_slave_values:
            prev = self._previous_slave_values[cfg.slave_name]
            filtered = self.smoothing_factor * raw_val + (1.0 - self.smoothing_factor) * prev
        else:
            filtered = raw_val

        self._previous_slave_values[cfg.slave_name] = filtered
        return cfg.slave_name, filtered

    def map_dict(self, master_dict: Dict[str, float]) -> Dict[str, float]:
        slave_dict = {}
        for m_name, cfg in self.configs.items():
            if m_name in master_dict:
                s_name, s_val = self.map_joint(m_name, master_dict[m_name])
                slave_dict[s_name] = s_val
        return slave_dict

    def map_all(self, master_input: Union[Dict[str, float], List[float]]) -> Tuple[Dict[str, float], List[float]]:
        ordered_master = ['waist', 'shoulder', 'elbow', 'yaw', 'pitch', 'roll']
        ordered_slave = ['joint1', 'joint2', 'joint3', 'joint4', 'joint5', 'joint6']

        if isinstance(master_input, dict):
            m_dict = master_input
        else:
            m_dict = {name: master_input[i] if i < len(master_input) else 0.0 for i, name in enumerate(ordered_master)}

        slave_dict = self.map_dict(m_dict)
        slave_list = [slave_dict.get(sn, 0.0) for sn in ordered_slave]
        return slave_dict, slave_list
