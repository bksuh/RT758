"""Midterm-only visualization additions to this repository's Omni model."""
import math
import xml.etree.ElementTree as ET


def master_description(xml, pitch_lower=-1.0):
    """Preserve all six FK joints; add an illustrative two-finger handle."""
    if not math.isfinite(pitch_lower) or pitch_lower >= 1.75:
        raise ValueError('master_pitch_lower must be finite and below the upper limit')
    root = ET.fromstring(xml)
    pitch_limit = root.find("joint[@name='pitch']/limit")
    if pitch_limit is not None:
        pitch_limit.set('lower', str(pitch_lower))
    stylus = root.find("link[@name='stylus']")
    if stylus is None:
        raise ValueError('Master model must contain the stylus link')
    for visual in list(stylus.findall('visual')):
        stylus.remove(visual)
    root.append(ET.fromstring("""
      <joint name="master_handle_mount" type="fixed">
        <parent link="stylus"/><child link="master_handle"/>
        <origin xyz="0 0 0" rpy="1.5707963267948966 0 0"/>
      </joint>"""))
    root.append(ET.fromstring("""
      <link name="master_handle">
        <visual>
          <origin xyz="0 -0.045 0" rpy="1.5707963267948966 0 0"/>
          <geometry><cylinder radius="0.009" length="0.09"/></geometry>
          <material name="midterm_handle_blue"><color rgba="0.1 0.25 0.85 1"/></material>
        </visual>
      </link>"""))
    for side, x in (('left', -0.006), ('right', 0.006)):
        root.append(ET.fromstring(f"""
          <link name="master_finger_{side}_link">
            <visual>
              <origin xyz="0 0.028 0"/>
              <geometry><box size="0.007 0.056 0.012"/></geometry>
              <material name="midterm_finger_{side}"><color rgba="0.9 0.8 0.1 1"/></material>
            </visual>
          </link>"""))
        root.append(ET.fromstring(f"""
          <joint name="master_finger_{side}" type="revolute">
            <parent link="master_handle"/><child link="master_finger_{side}_link"/>
            <origin xyz="{x} 0 0"/><axis xyz="0 0 1"/>
            <limit lower="-1.0" upper="1.0" effort="5" velocity="10"/>
          </joint>"""))
    return ET.tostring(root, encoding='unicode')
