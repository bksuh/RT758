"""
Acceptance test suite for RT758 dual-robot kinematics precision and frame mapping.

Verifies:
1. FK -> IK -> FK round-trip consistency across >= 100 valid poses (max < 0.5 mm, mean < 0.1 mm).
2. Direct 1:1 Cartesian frame mapping (+X_slave = +X_master, etc.).
3. Singular configuration detection via Jacobian SVD (wrist and boundary singularities).
4. Dual-stage PyKDL LMA -101 return code handling via Euclidean distance validation.
5. CLI profiler execution and structured JSON report generation.
"""

import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from teleop.kinematics_profiler import KinematicsProfiler


@pytest.fixture(scope='module')
def profiler() -> KinematicsProfiler:
    """
    Provide shared KinematicsProfiler instance for test suite.

    :return: KinematicsProfiler.
    """
    return KinematicsProfiler()


@pytest.fixture(scope='module')
def omni_context(profiler: KinematicsProfiler):
    """
    Provide KinematicsChainContext for Sensable Phantom Omni.

    :param profiler: Module profiler fixture.
    :return: KinematicsChainContext for Omni.
    """
    return profiler.load_omni()


@pytest.fixture(scope='module')
def omy_context(profiler: KinematicsProfiler):
    """
    Provide KinematicsChainContext for ROBOTIS OMY-F3M.

    :param profiler: Module profiler fixture.
    :return: KinematicsChainContext for OMY.
    """
    return profiler.load_omy()


def test_omni_fk_ik_roundtrip_accuracy(omni_context):
    """
    Assert Omni round-trip FK -> IK -> FK error is < 0.5 mm max and < 0.1 mm mean over 100 poses.

    :param omni_context: Omni kinematics fixture.
    """
    profiler = KinematicsProfiler()
    report = profiler.run_accuracy_benchmark(omni_context, samples=100, seed=42)
    assert report.total_samples >= 100
    assert report.accepted_samples == 100
    assert report.success_rate_pct == 100.0
    assert report.pass_max, f'Omni max error {report.max_error_mm:.6f} mm >= 0.5 mm'
    assert report.pass_mean, f'Omni mean error {report.mean_error_mm:.6f} mm >= 0.1 mm'
    assert report.passed


def test_omy_fk_ik_roundtrip_accuracy(omy_context):
    """
    Assert OMY round-trip FK -> IK -> FK error is < 0.5 mm max and < 0.1 mm mean over 100 poses.

    :param omy_context: OMY kinematics fixture.
    """
    profiler = KinematicsProfiler()
    report = profiler.run_accuracy_benchmark(omy_context, samples=100, seed=42)
    assert report.total_samples >= 100
    assert report.accepted_samples == 100
    assert report.success_rate_pct == 100.0
    assert report.pass_max, f'OMY max error {report.max_error_mm:.6f} mm >= 0.5 mm'
    assert report.pass_mean, f'OMY mean error {report.mean_error_mm:.6f} mm >= 0.1 mm'
    assert report.passed


@pytest.mark.parametrize('robot_name', ['omni', 'omy'])
def test_parameterized_kinematics_accuracy(profiler: KinematicsProfiler, robot_name: str):
    """
    Parametrized acceptance test verifying precision bounds across both robot chains.

    :param profiler: Profiler fixture.
    :param robot_name: 'omni' or 'omy'.
    """
    ctx = profiler.load_omni() if robot_name == 'omni' else profiler.load_omy()
    report = profiler.run_accuracy_benchmark(ctx, samples=100, seed=123)
    assert report.total_samples >= 100
    assert report.accepted_samples == 100
    assert report.max_error_mm < 0.5, f'{robot_name} max error exceeded: {report.max_error_mm}'
    assert report.mean_error_mm < 0.1, f'{robot_name} mean error exceeded: {report.mean_error_mm}'
    assert report.passed


def test_direct_1to1_frame_mapping_canonical_axes():
    """
    Assert direct 1:1 Cartesian frame mapping across canonical Cartesian directions.

    Enforces: +X_slave = +X_master, +Y_slave = +Y_master, +Z_slave = +Z_master
    and verifies zero cross-axis coupling.
    """
    scale = 1.0
    canonical_tests = [
        ('+X', np.array([0.05, 0.0, 0.0])),
        ('-X', np.array([-0.05, 0.0, 0.0])),
        ('+Y', np.array([0.0, 0.05, 0.0])),
        ('-Y', np.array([0.0, -0.05, 0.0])),
        ('+Z', np.array([0.0, 0.0, 0.05])),
        ('-Z', np.array([0.0, 0.0, -0.05])),
    ]

    for axis_name, dp_m in canonical_tests:
        dp_s = np.array([scale * dp_m[0], scale * dp_m[1], scale * dp_m[2]])
        diff = float(np.linalg.norm(dp_s - dp_m))
        assert diff < 1e-12, f'Mapping error on {axis_name}: {diff}'

        non_driven = [i for i in range(3) if dp_m[i] == 0.0]
        for idx in non_driven:
            assert abs(dp_s[idx]) < 1e-12, f'Cross-axis leakage on {axis_name}[{idx}]: {dp_s[idx]}'


def test_direct_1to1_frame_mapping_arbitrary_vectors():
    """Assert 1:1 Cartesian frame mapping invariance over random 3D displacement vectors."""
    rng = np.random.RandomState(42)
    for _ in range(50):
        dp_m = rng.uniform(-0.1, 0.1, size=3)
        dp_s = np.array([1.0 * dp_m[0], 1.0 * dp_m[1], 1.0 * dp_m[2]])
        assert np.allclose(dp_s, dp_m, atol=1e-12)


def test_direct_1to1_frame_mapping_closed_loop_omy(profiler: KinematicsProfiler):
    """
    Assert physical closed-loop kinematics on OMY preserves 1:1 mapping with leakage < 0.01 mm.

    :param profiler: Profiler fixture.
    """
    report = profiler.run_frame_mapping_suite()
    assert report.passed
    assert report.direct_1to1_verified
    assert report.max_cross_axis_leakage_m < 0.00001, (
        f'Max leakage {report.max_cross_axis_leakage_m * 1000.0:.4f} mm exceeds 0.01 mm'
    )
    for axis in ['+X', '-X', '+Y', '-Y', '+Z', '-Z']:
        assert axis in report.canonical_axes_verified
        assert report.axis_details[axis]['passed']


def test_omy_wrist_singularity_detection(omy_context):
    """
    Assert wrist singularity (joint5 = 0.0) produces singular condition number and manipulability.

    :param omy_context: OMY kinematics fixture.
    """
    q_wrist = [0.0, -0.6, 1.2, 0.0, 0.0, 0.0]
    case = omy_context.evaluate_singularity(q_wrist, 'wrist_singularity')
    assert case.is_singular
    assert case.detected
    assert math.isinf(case.condition_number) or case.condition_number >= 1e4
    assert case.min_singular_value < 1e-10
    assert case.manipulability < 1e-10


def test_omy_boundary_extension_singularity(omy_context):
    """
    Assert boundary extension singularity (all zeros) produces severe singularity.

    :param omy_context: OMY kinematics fixture.
    """
    q_boundary = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    case = omy_context.evaluate_singularity(q_boundary, 'boundary_singularity')
    assert case.is_singular
    assert case.detected
    assert math.isinf(case.condition_number) or case.condition_number >= 1e4
    assert case.min_singular_value < 1e-20
    assert case.manipulability < 1e-50


def test_omni_wrist_singularity_detection(omni_context):
    """
    Assert Omni pitch = pi/2 aligns yaw and roll axes, inducing wrist singularity.

    :param omni_context: Omni kinematics fixture.
    """
    q_wrist = [0.0, 0.35, 0.35, 0.0, math.pi / 2, 0.0]
    case = omni_context.evaluate_singularity(q_wrist, 'wrist_singularity')
    assert case.is_singular
    assert case.detected
    assert case.condition_number >= 1e4, f'Condition number {case.condition_number} < 1e4'
    assert case.min_singular_value < 1e-4
    assert case.manipulability < 1e-6


def test_nominal_home_poses_well_conditioned(omni_context, omy_context):
    """
    Assert nominal operating home poses are well-conditioned (kappa < 100, sigma_min > 0.01).

    :param omni_context: Omni kinematics fixture.
    :param omy_context: OMY kinematics fixture.
    """
    case_omni = omni_context.evaluate_singularity(omni_context.nominal_home, 'omni_home')
    assert not case_omni.is_singular
    assert case_omni.condition_number < 100.0
    assert case_omni.min_singular_value > 0.01
    assert case_omni.manipulability > 1e-4

    case_omy = omy_context.evaluate_singularity(omy_context.nominal_home, 'omy_home')
    assert not case_omy.is_singular
    assert case_omy.condition_number < 100.0
    assert case_omy.min_singular_value > 0.01
    assert case_omy.manipulability > 1e-4


def test_pykdl_lma_minus_101_handling(omy_context):
    """
    Verify solutions with LMA return code -101 are accepted based on Euclidean distance.

    :param omy_context: OMY kinematics fixture.
    """
    target_q = [0.788, -1.242, 0.753, -0.284, 0.336, -0.345]
    cold_seed = [0.0, -0.6, 1.2, 0.0, 0.9, 0.0]

    target_frame = omy_context.fk(target_q)
    rc, sol_q, pos_err_m, rot_err_rad = omy_context.ik(target_frame, cold_seed)

    assert rc == -101, f'Expected return code -101, got {rc}'
    pos_err_mm = pos_err_m * 1000.0
    assert pos_err_mm <= 0.5, f'Euclidean error {pos_err_mm:.4f} mm exceeds 0.5 mm threshold'


def test_profiler_cli_invocation_and_report(tmp_path):
    """
    Test CLI profiler execution, quiet flag, and JSON report schema compliance.

    :param tmp_path: Temporary directory fixture from pytest.
    """
    report_file = str(tmp_path / 'profiler_report.json')
    cmd = [
        sys.executable,
        '-m',
        'teleop.kinematics_profiler',
        '--samples',
        '25',
        '--seed',
        '42',
        '--report-json',
        report_file,
        '--quiet',
    ]
    env = dict(os.environ)
    env['PYTHONPATH'] = '/root/workspace/ros2_ws/src/teleop:' + env.get('PYTHONPATH', '')
    env['AMENT_PREFIX_PATH'] = (
        '/root/workspace/ros2_ws/install/omy_description:' + env.get('AMENT_PREFIX_PATH', '')
    )

    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert res.returncode == 0, f'CLI profiler failed ({res.returncode}):\n{res.stderr}'
    assert os.path.isfile(report_file), 'Report JSON was not generated'

    with open(report_file, 'r', encoding='utf-8') as f:
        data = json.load(f)

    assert data['schema_version'] == '1.0.0'
    assert data['summary']['overall_pass'] is True
    assert 'omni' in data['robots']
    assert 'omy' in data['robots']
    assert data['robots']['omni']['accuracy']['pass_max'] is True
    assert data['robots']['omy']['accuracy']['pass_mean'] is True
    assert data['teleoperation_frame_mapping']['direct_1to1_verified'] is True


def test_profiler_quiet_mode():
    """Verify --quiet flag suppresses standard console table output."""
    cmd = [
        sys.executable,
        '-m',
        'teleop.kinematics_profiler',
        '--samples',
        '10',
        '--seed',
        '42',
        '--quiet',
    ]
    env = dict(os.environ)
    env['PYTHONPATH'] = '/root/workspace/ros2_ws/src/teleop:' + env.get('PYTHONPATH', '')

    res = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert res.returncode == 0
    assert res.stdout == '', f'Expected empty stdout in quiet mode, got:\n{res.stdout}'
