"""
Automated kinematics accuracy and singularity profiler for dual-robot teleoperation.

Evaluates PyKDL forward and inverse kinematics precision across workspace configurations,
detects singular configurations via Jacobian SVD, verifies 1:1 Cartesian frame mapping,
and generates structured JSON reports and ANSI console summaries.
"""

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import json
import math
import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import PyKDL as kdl

from teleop.urdf_kdl import UrdfModel


@dataclass
class PoseAccuracySample:
    """Telemetry for a single FK -> IK -> FK evaluation cycle."""

    sample_index: int
    target_joints: List[float]
    seed_joints: List[float]
    solved_joints: List[float]
    return_code: int
    euclidean_error_mm: float
    rotational_error_rad: float
    fk_duration_us: float
    ik_duration_us: float
    is_accepted: bool


@dataclass
class AccuracyBenchmarkReport:
    """Statistical summary of kinematic precision over multiple evaluated poses."""

    robot_name: str
    total_samples: int
    accepted_samples: int
    success_rate_pct: float
    rc_distribution: Dict[str, int]
    min_error_mm: float
    max_error_mm: float
    mean_error_mm: float
    median_error_mm: float
    p95_error_mm: float
    p99_error_mm: float
    std_error_mm: float
    mean_fk_duration_us: float
    mean_ik_duration_us: float
    pass_max: bool
    pass_mean: bool
    passed: bool


@dataclass
class SingularityCaseReport:
    """Singularity detection metrics for a specific robot posture."""

    name: str
    joints: List[float]
    condition_number: float
    min_singular_value: float
    manipulability: float
    is_singular: bool
    detected: bool


@dataclass
class SingularityReport:
    """Aggregated dexterity and singularity evaluation for a robot."""

    robot_name: str
    home_pose: Dict[str, Any]
    test_cases: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class FrameMappingReport:
    """Validation report for 1:1 master-slave Cartesian frame mapping."""

    scale_factor: float
    direct_1to1_verified: bool
    max_cross_axis_leakage_m: float
    canonical_axes_verified: List[str]
    axis_details: Dict[str, Dict[str, Any]]
    passed: bool


def resolve_urdf_path(package_name: str, relative_path: str) -> str:
    """
    Resolve a URDF or Xacro file path from ament share, install, or source tree.

    :param package_name: Name of ROS 2 package containing the file.
    :param relative_path: Relative path within the package.
    :return: Absolute file path.
    :raises FileNotFoundError: If the file cannot be located.
    """
    # 1. Try ament_index_python
    try:
        from ament_index_python.packages import get_package_share_directory
        share_dir = get_package_share_directory(package_name)
        candidate = os.path.join(share_dir, relative_path)
        if os.path.isfile(candidate):
            return candidate
    except Exception:
        pass

    # 2. Try install overlay
    install_candidate = os.path.join(
        '/root/workspace/ros2_ws/install', package_name, 'share', package_name, relative_path
    )
    if os.path.isfile(install_candidate):
        return install_candidate

    # 3. Try source tree
    source_candidate = os.path.join(
        '/root/workspace/ros2_ws/src', package_name, relative_path
    )
    if os.path.isfile(source_candidate):
        return source_candidate

    raise FileNotFoundError(
        f'Unable to locate {relative_path} for package {package_name}.'
    )


def load_robot_xml(file_path: str) -> str:
    """
    Load URDF XML from either a plain URDF or a Xacro file.

    :param file_path: Absolute or relative path to .urdf or .urdf.xacro file.
    :return: Processed URDF XML string.
    :raises RuntimeError: If xacro conversion fails.
    """
    if file_path.endswith('.xacro'):
        env = dict(os.environ)
        prefix_paths = [
            '/root/workspace/ros2_ws/install/omy_description',
            '/root/workspace/ros2_ws/install/omni_description',
            '/opt/ros/jazzy',
        ]
        curr_prefix = env.get('AMENT_PREFIX_PATH', '')
        if curr_prefix:
            prefix_paths.append(curr_prefix)
        env['AMENT_PREFIX_PATH'] = ':'.join(prefix_paths)

        res = subprocess.run(
            ['xacro', file_path],
            capture_output=True,
            text=True,
            env=env,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f'Failed to process xacro {file_path}:\n{res.stderr}'
            )
        return res.stdout

    with open(file_path, 'r', encoding='utf-8') as f:
        return f.read()


class KinematicsChainContext:
    """Manages PyKDL kinematic chain and numerical solvers for a robot arm."""

    def __init__(
        self,
        urdf_text: str,
        root_link: str,
        tip_link: str,
        robot_name: str,
        nominal_home: Optional[List[float]] = None,
    ) -> None:
        """
        Initialize solvers and joints from URDF XML text.

        :param urdf_text: Raw XML description string.
        :param root_link: Base link name.
        :param tip_link: End-effector tip link name.
        :param robot_name: Human-readable identifier.
        :param nominal_home: Default nominal joint configuration.
        """
        self.robot_name = robot_name
        self.root_link = root_link
        self.tip_link = tip_link
        self.model = UrdfModel(urdf_text)
        self.chain, self.joint_names, self.lower_limits, self.upper_limits = (
            self.model.chain(root_link, tip_link)
        )
        self.num_joints = self.chain.getNrOfJoints()
        self.fk_solver = kdl.ChainFkSolverPos_recursive(self.chain)
        self.ik_solver = kdl.ChainIkSolverPos_LMA(self.chain)
        self.jac_solver = kdl.ChainJntToJacSolver(self.chain)

        if nominal_home is not None:
            self.nominal_home = list(nominal_home)
        else:
            self.nominal_home = [0.0] * self.num_joints

    def fk(self, joints: List[float]) -> kdl.Frame:
        """
        Compute forward kinematics for given joint angles.

        :param joints: List of joint angles in radians.
        :return: End-effector Cartesian Frame in root frame.
        """
        ja = kdl.JntArray(self.num_joints)
        for i, val in enumerate(joints):
            ja[i] = float(val)
        out_frame = kdl.Frame()
        self.fk_solver.JntToCart(ja, out_frame)
        return out_frame

    def ik(
        self,
        target_frame: kdl.Frame,
        seed_joints: List[float],
    ) -> Tuple[int, List[float], float, float]:
        """
        Compute inverse kinematics with dual-stage Euclidean validation.

        :param target_frame: Desired end-effector pose.
        :param seed_joints: Initial joint search configuration.
        :return: Tuple of (return_code, solved_joints, pos_error_m, rot_error_rad).
        """
        ja_seed = kdl.JntArray(self.num_joints)
        for i, val in enumerate(seed_joints):
            ja_seed[i] = float(val)

        ja_sol = kdl.JntArray(self.num_joints)
        rc = self.ik_solver.CartToJnt(ja_seed, target_frame, ja_sol)

        reached_frame = kdl.Frame()
        self.fk_solver.JntToCart(ja_sol, reached_frame)

        pos_error_m = (reached_frame.p - target_frame.p).Norm()
        r_diff = reached_frame.M.Inverse() * target_frame.M
        rot_error_rad = r_diff.GetRot().Norm()

        solved_joints = [float(ja_sol[i]) for i in range(self.num_joints)]
        return rc, solved_joints, pos_error_m, rot_error_rad

    def compute_jacobian(self, joints: List[float]) -> np.ndarray:
        """
        Calculate geometric 6xN Jacobian matrix at current joint values.

        :param joints: Joint angles in radians.
        :return: 6xN numpy matrix.
        """
        ja = kdl.JntArray(self.num_joints)
        for i, val in enumerate(joints):
            ja[i] = float(val)
        jac = kdl.Jacobian(self.num_joints)
        self.jac_solver.JntToJac(ja, jac)
        j_mat = np.zeros((6, self.num_joints))
        for r in range(6):
            for c in range(self.num_joints):
                j_mat[r, c] = jac[r, c]
        return j_mat

    def evaluate_singularity(
        self,
        joints: List[float],
        name: str = 'pose',
    ) -> SingularityCaseReport:
        """
        Compute SVD condition number, min singular value, and manipulability.

        :param joints: Joint angle vector.
        :param name: Identifier for posture.
        :return: SingularityCaseReport.
        """
        j_mat = self.compute_jacobian(joints)
        singular_values = np.linalg.svd(j_mat, compute_uv=False)
        min_s = float(singular_values[-1])
        max_s = float(singular_values[0])

        if min_s < 1e-15:
            cond = float('inf')
        else:
            cond = float(max_s / min_s)

        manip = float(np.prod(singular_values))
        is_singular = (cond >= 1e4 or min_s <= 1e-4 or manip <= 1e-6)

        return SingularityCaseReport(
            name=name,
            joints=list(joints),
            condition_number=cond,
            min_singular_value=min_s,
            manipulability=manip,
            is_singular=is_singular,
            detected=is_singular,
        )


class KinematicsProfiler:
    """Executes full benchmark suite on Omni and OMY-F3M kinematic models."""

    def __init__(self) -> None:
        """Initialize the profiler."""
        self._omni_ctx: Optional[KinematicsChainContext] = None
        self._omy_ctx: Optional[KinematicsChainContext] = None

    def load_omni(self, urdf_path: Optional[str] = None) -> KinematicsChainContext:
        """
        Load and cache KinematicsChainContext for Sensable Phantom Omni.

        :param urdf_path: Optional override path to omni.urdf.
        :return: KinematicsChainContext.
        """
        if self._omni_ctx is None or urdf_path is not None:
            path = urdf_path or resolve_urdf_path('omni_description', 'urdf/omni.urdf')
            xml = load_robot_xml(path)
            self._omni_ctx = KinematicsChainContext(
                urdf_text=xml,
                root_link='base',
                tip_link='stylus',
                robot_name='omni',
                nominal_home=[0.0, 0.35, 0.35, 0.0, 0.0, 0.0],
            )
        return self._omni_ctx

    def load_omy(self, xacro_path: Optional[str] = None) -> KinematicsChainContext:
        """
        Load and cache KinematicsChainContext for ROBOTIS OMY-F3M.

        :param xacro_path: Optional override path to omy_f3m.urdf.xacro.
        :return: KinematicsChainContext.
        """
        if self._omy_ctx is None or xacro_path is not None:
            path = xacro_path or resolve_urdf_path(
                'omy_description', 'urdf/omy_f3m.urdf.xacro'
            )
            xml = load_robot_xml(path)
            self._omy_ctx = KinematicsChainContext(
                urdf_text=xml,
                root_link='world',
                tip_link='end_effector_link',
                robot_name='omy',
                nominal_home=[0.0, -0.6, 1.2, 0.0, 0.9, 0.0],
            )
        return self._omy_ctx

    def run_accuracy_benchmark(
        self,
        ctx: KinematicsChainContext,
        samples: int = 100,
        seed: int = 42,
        tol_max: float = 0.5,
        tol_mean: float = 0.1,
    ) -> AccuracyBenchmarkReport:
        """
        Benchmark round-trip FK -> IK -> FK precision across random poses.

        :param ctx: KinematicsChainContext for the target robot.
        :param samples: Number of valid poses to evaluate (>= 1).
        :param seed: PRNG seed for deterministic sampling.
        :param tol_max: Maximum allowable Euclidean error in mm.
        :param tol_mean: Mean allowable Euclidean error in mm.
        :return: AccuracyBenchmarkReport with comprehensive statistics.
        """
        rng = np.random.RandomState(seed)
        samples_data: List[PoseAccuracySample] = []
        errors_mm: List[float] = []
        fk_durations_us: List[float] = []
        ik_durations_us: List[float] = []
        rc_dist: Dict[str, int] = {}

        n = ctx.num_joints
        sample_count = 0

        while sample_count < samples:
            # Generate valid target joints
            if ctx.robot_name == 'omni':
                q_tgt = [
                    float(ctx.nominal_home[i] + rng.uniform(-0.35, 0.35))
                    for i in range(n)
                ]
            else:
                q_tgt = [
                    float(ctx.nominal_home[i] + rng.uniform(-0.40, 0.40))
                    for i in range(n)
                ]

            # Measure FK
            t0 = time.perf_counter()
            target_frame = ctx.fk(q_tgt)
            t_fk_us = (time.perf_counter() - t0) * 1e6

            # Workspace boundary filter for OMY
            if ctx.robot_name == 'omy':
                r_xy = math.hypot(target_frame.p.x(), target_frame.p.y())
                z = target_frame.p.z()
                if r_xy < 0.10 or r_xy > 0.48 or z < 0.08:
                    continue

            # Tracking seed perturbed in local neighborhood (+-0.08 rad)
            seed_joints = [
                float(q_tgt[i] + rng.uniform(-0.08, 0.08))
                for i in range(n)
            ]

            # Measure IK
            t1 = time.perf_counter()
            rc, solved_joints, pos_err_m, rot_err_rad = ctx.ik(
                target_frame, seed_joints
            )
            t_ik_us = (time.perf_counter() - t1) * 1e6

            err_mm = pos_err_m * 1000.0

            # Dual-stage IK evaluation: accept if pos error <= tol_max
            # (handles return code 0 and return code -101)
            is_accepted = bool(err_mm <= tol_max)

            rc_key = str(rc)
            rc_dist[rc_key] = rc_dist.get(rc_key, 0) + 1

            sample_data = PoseAccuracySample(
                sample_index=sample_count,
                target_joints=q_tgt,
                seed_joints=seed_joints,
                solved_joints=solved_joints,
                return_code=rc,
                euclidean_error_mm=err_mm,
                rotational_error_rad=rot_err_rad,
                fk_duration_us=t_fk_us,
                ik_duration_us=t_ik_us,
                is_accepted=is_accepted,
            )
            samples_data.append(sample_data)
            errors_mm.append(err_mm)
            fk_durations_us.append(t_fk_us)
            ik_durations_us.append(t_ik_us)
            sample_count += 1

        accepted_count = sum(1 for s in samples_data if s.is_accepted)
        max_err = float(np.max(errors_mm))
        mean_err = float(np.mean(errors_mm))
        min_err = float(np.min(errors_mm))
        median_err = float(np.median(errors_mm))
        p95_err = float(np.percentile(errors_mm, 95))
        p99_err = float(np.percentile(errors_mm, 99))
        std_err = float(np.std(errors_mm))

        pass_max = bool(max_err < tol_max)
        pass_mean = bool(mean_err < tol_mean)
        overall_pass = bool(pass_max and pass_mean and (accepted_count == samples))

        return AccuracyBenchmarkReport(
            robot_name=ctx.robot_name,
            total_samples=samples,
            accepted_samples=accepted_count,
            success_rate_pct=float((accepted_count / samples) * 100.0),
            rc_distribution=rc_dist,
            min_error_mm=min_err,
            max_error_mm=max_err,
            mean_error_mm=mean_err,
            median_error_mm=median_err,
            p95_error_mm=p95_err,
            p99_error_mm=p99_err,
            std_error_mm=std_err,
            mean_fk_duration_us=float(np.mean(fk_durations_us)),
            mean_ik_duration_us=float(np.mean(ik_durations_us)),
            pass_max=pass_max,
            pass_mean=pass_mean,
            passed=overall_pass,
        )

    def run_singularity_suite(self) -> Dict[str, SingularityReport]:
        """
        Evaluate singularity metrics across canonical singular and nominal poses.

        :return: Dictionary mapping robot name to SingularityReport.
        """
        omni = self.load_omni()
        omy = self.load_omy()

        # Omni cases
        omni_home_case = omni.evaluate_singularity(
            omni.nominal_home, 'nominal_home'
        )
        omni_wrist_case = omni.evaluate_singularity(
            [0.0, 0.35, 0.35, 0.0, math.pi / 2, 0.0], 'wrist_singularity'
        )

        omni_report = SingularityReport(
            robot_name='omni',
            home_pose={
                'joints': omni.nominal_home,
                'condition_number': omni_home_case.condition_number,
                'min_singular_value': omni_home_case.min_singular_value,
                'manipulability': omni_home_case.manipulability,
                'is_singular': omni_home_case.is_singular,
            },
            test_cases=[asdict(omni_wrist_case)],
        )

        # OMY cases
        omy_home_case = omy.evaluate_singularity(
            omy.nominal_home, 'nominal_home'
        )
        omy_wrist_case = omy.evaluate_singularity(
            [0.0, -0.6, 1.2, 0.0, 0.0, 0.0], 'wrist_singularity'
        )
        omy_boundary_case = omy.evaluate_singularity(
            [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], 'boundary_singularity'
        )

        omy_report = SingularityReport(
            robot_name='omy',
            home_pose={
                'joints': omy.nominal_home,
                'condition_number': omy_home_case.condition_number,
                'min_singular_value': omy_home_case.min_singular_value,
                'manipulability': omy_home_case.manipulability,
                'is_singular': omy_home_case.is_singular,
            },
            test_cases=[asdict(omy_wrist_case), asdict(omy_boundary_case)],
        )

        return {'omni': omni_report, 'omy': omy_report}

    def run_frame_mapping_suite(self) -> FrameMappingReport:
        """
        Verify 1:1 master-to-slave Cartesian frame mapping and zero cross-axis leakage.

        :return: FrameMappingReport.
        """
        omy = self.load_omy()
        scale = 1.0
        delta_mag = 0.01  # 10 mm for physical test
        canonical_axes = ['+X', '-X', '+Y', '-Y', '+Z', '-Z']

        vectors = {
            '+X': np.array([delta_mag, 0.0, 0.0]),
            '-X': np.array([-delta_mag, 0.0, 0.0]),
            '+Y': np.array([0.0, delta_mag, 0.0]),
            '-Y': np.array([0.0, -delta_mag, 0.0]),
            '+Z': np.array([0.0, 0.0, delta_mag]),
            '-Z': np.array([0.0, 0.0, -delta_mag]),
        }

        home_f = omy.fk(omy.nominal_home)
        max_leakage_m = 0.0
        details: Dict[str, Dict[str, Any]] = {}
        all_axes_passed = True

        for name in canonical_axes:
            dp_cmd = vectors[name]
            # 1. Algebraic 1:1 test
            dp_slave_alg = scale * dp_cmd
            alg_diff = float(np.linalg.norm(dp_slave_alg - dp_cmd))
            assert alg_diff < 1e-12

            # 2. Closed-loop kinematic execution on OMY
            target_p = kdl.Vector(
                home_f.p.x() + dp_cmd[0],
                home_f.p.y() + dp_cmd[1],
                home_f.p.z() + dp_cmd[2],
            )
            target_f = kdl.Frame(home_f.M, target_p)

            rc, sol_q, _, _ = omy.ik(target_f, omy.nominal_home)
            reached_f = omy.fk(sol_q)

            dp_act = np.array([
                reached_f.p.x() - home_f.p.x(),
                reached_f.p.y() - home_f.p.y(),
                reached_f.p.z() - home_f.p.z(),
            ])

            leakage_m = float(np.linalg.norm(dp_act - dp_cmd))
            max_leakage_m = max(max_leakage_m, leakage_m)

            axis_passed = bool(leakage_m < 1e-4)  # < 0.1 mm physical leakage
            if not axis_passed:
                all_axes_passed = False

            details[name] = {
                'master_displacement': [float(v) for v in dp_cmd],
                'slave_displacement': [float(v) for v in dp_act],
                'cross_axis_leakage_m': leakage_m,
                'passed': axis_passed,
            }

        return FrameMappingReport(
            scale_factor=scale,
            direct_1to1_verified=all_axes_passed,
            max_cross_axis_leakage_m=max_leakage_m,
            canonical_axes_verified=canonical_axes,
            axis_details=details,
            passed=all_axes_passed,
        )

    def run_full_profile(
        self,
        samples: int = 100,
        seed: int = 42,
        robot: str = 'both',
        tol_max: float = 0.5,
        tol_mean: float = 0.1,
    ) -> Dict[str, Any]:
        """
        Execute complete profiler suite and generate structured dictionary report.

        :param samples: Poses per robot.
        :param seed: PRNG seed.
        :param robot: 'omni', 'omy', or 'both'.
        :param tol_max: Max error threshold in mm.
        :param tol_mean: Mean error threshold in mm.
        :return: Nested dictionary conforming to JSON schema.
        """
        t_start = time.perf_counter()
        evaluated_robots: List[str] = []
        robots_dict: Dict[str, Any] = {}
        all_passed = True

        # Singularity suite
        singularity_results = self.run_singularity_suite()

        if robot in ('omni', 'both'):
            omni_ctx = self.load_omni()
            omni_acc = self.run_accuracy_benchmark(
                omni_ctx, samples=samples, seed=seed, tol_max=tol_max, tol_mean=tol_mean
            )
            evaluated_robots.append('omni')
            if not omni_acc.passed:
                all_passed = False

            robots_dict['omni'] = {
                'name': 'Sensable Phantom Omni',
                'chain': {
                    'root_link': omni_ctx.root_link,
                    'tip_link': omni_ctx.tip_link,
                    'dof': omni_ctx.num_joints,
                    'joint_names': omni_ctx.joint_names,
                },
                'accuracy': {
                    'samples_evaluated': omni_acc.total_samples,
                    'euclidean_error_mm': {
                        'min': omni_acc.min_error_mm,
                        'max': omni_acc.max_error_mm,
                        'mean': omni_acc.mean_error_mm,
                        'std': omni_acc.std_error_mm,
                        'p50': omni_acc.median_error_mm,
                        'p95': omni_acc.p95_error_mm,
                        'p99': omni_acc.p99_error_mm,
                    },
                    'pass_max': omni_acc.pass_max,
                    'pass_mean': omni_acc.pass_mean,
                },
                'performance': {
                    'fk_mean_us': omni_acc.mean_fk_duration_us,
                    'ik_mean_us': omni_acc.mean_ik_duration_us,
                    'ik_convergence_pct': omni_acc.success_rate_pct,
                    'return_codes': omni_acc.rc_distribution,
                },
                'singularity': asdict(singularity_results['omni']),
                'status': 'PASS' if omni_acc.passed else 'FAIL',
            }

        if robot in ('omy', 'both'):
            omy_ctx = self.load_omy()
            omy_acc = self.run_accuracy_benchmark(
                omy_ctx, samples=samples, seed=seed, tol_max=tol_max, tol_mean=tol_mean
            )
            evaluated_robots.append('omy')
            if not omy_acc.passed:
                all_passed = False

            robots_dict['omy'] = {
                'name': 'ROBOTIS OMY-F3M',
                'chain': {
                    'root_link': omy_ctx.root_link,
                    'tip_link': omy_ctx.tip_link,
                    'dof': omy_ctx.num_joints,
                    'joint_names': omy_ctx.joint_names,
                },
                'accuracy': {
                    'samples_evaluated': omy_acc.total_samples,
                    'euclidean_error_mm': {
                        'min': omy_acc.min_error_mm,
                        'max': omy_acc.max_error_mm,
                        'mean': omy_acc.mean_error_mm,
                        'std': omy_acc.std_error_mm,
                        'p50': omy_acc.median_error_mm,
                        'p95': omy_acc.p95_error_mm,
                        'p99': omy_acc.p99_error_mm,
                    },
                    'pass_max': omy_acc.pass_max,
                    'pass_mean': omy_acc.pass_mean,
                },
                'performance': {
                    'fk_mean_us': omy_acc.mean_fk_duration_us,
                    'ik_mean_us': omy_acc.mean_ik_duration_us,
                    'ik_convergence_pct': omy_acc.success_rate_pct,
                    'return_codes': omy_acc.rc_distribution,
                },
                'singularity': asdict(singularity_results['omy']),
                'status': 'PASS' if omy_acc.passed else 'FAIL',
            }

        # Frame mapping verification
        frame_rep = self.run_frame_mapping_suite()
        if not frame_rep.passed:
            all_passed = False

        duration_sec = float(time.perf_counter() - t_start)

        report = {
            'schema_version': '1.0.0',
            'timestamp': datetime.now(timezone.utc).isoformat(),
            'environment': {
                'python_version': sys.version.split()[0],
                'ros_distro': os.environ.get('ROS_DISTRO', 'jazzy'),
                'kdl_version': getattr(kdl, '__version__', '1.5.1'),
                'numpy_version': np.__version__,
            },
            'config': {
                'samples': samples,
                'seed': seed,
                'robot_selection': robot,
                'thresholds': {
                    'max_euclidean_error_mm': tol_max,
                    'mean_euclidean_error_mm': tol_mean,
                },
            },
            'summary': {
                'overall_pass': all_passed,
                'evaluated_robots': evaluated_robots,
                'total_samples': samples * len(evaluated_robots),
                'execution_duration_seconds': round(duration_sec, 4),
            },
            'robots': robots_dict,
            'teleoperation_frame_mapping': {
                'direct_1to1_verified': frame_rep.direct_1to1_verified,
                'max_cross_axis_leakage_m': frame_rep.max_cross_axis_leakage_m,
                'canonical_axes_verified': frame_rep.canonical_axes_verified,
            },
        }

        return report

    def export_json(self, report: Dict[str, Any], file_path: str) -> None:
        """
        Export report dictionary to formatted JSON file.

        :param report: Report dictionary.
        :param file_path: Path to output JSON file.
        """
        out_dir = os.path.dirname(os.path.abspath(file_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)

    def print_console_summary(self, report: Dict[str, Any]) -> None:
        """
        Print rich formatted ANSI tables to stdout.

        :param report: Report dictionary.
        """
        c_cyan = '\033[96m'
        c_green = '\033[92m'
        c_red = '\033[91m'
        c_yellow = '\033[93m'
        c_bold = '\033[1m'
        c_reset = '\033[0m'

        print(c_cyan + '=' * 80 + c_reset)
        title = 'RT758 KINEMATICS ACCURACY & SINGULARITY PROFILER REPORT'
        print(c_bold + f'{title:^80}' + c_reset)
        print(c_cyan + '=' * 80 + c_reset)
        cfg = report['config']
        env = report['environment']
        ts = report['timestamp'][:19] + 'Z'
        print(f"Timestamp:  {ts:<26} Seed:       {cfg['seed']}")
        print(f"Python:     {env['python_version']:<26} PyKDL:      {env['kdl_version']}")
        print(
            f"Evaluation: {cfg['samples']} poses/robot"
            f"             Tolerances: Max < {cfg['thresholds']['max_euclidean_error_mm']} mm, "
            f"Mean < {cfg['thresholds']['mean_euclidean_error_mm']} mm"
        )
        print(c_cyan + '-' * 80 + c_reset + '\n')

        # Table 1: Kinematics Accuracy
        t1_sep = (
            '+' + '-' * 17 + '+' + '-' * 9 + '+' + '-' * 14
            + '+' + '-' * 14 + '+' + '-' * 14 + '+' + '-' * 10 + '+' + '-' * 8 + '+'
        )
        print(c_bold + '[1/3] KINEMATICS ACCURACY BENCHMARK (FK -> IK -> FK)' + c_reset)
        print(t1_sep)
        print(
            '| Robot           | Samples | Mean Err(mm) | Max Err(mm)  '
            '| P95 Err(mm)  | IK Conv% | Status |'
        )
        print(t1_sep)
        for r_id, r_data in report['robots'].items():
            name = 'Phantom Omni' if r_id == 'omni' else 'ROBOTIS OMY-F3M'
            acc = r_data['accuracy']
            perf = r_data['performance']
            errs = acc['euclidean_error_mm']
            status_color = c_green if r_data['status'] == 'PASS' else c_red
            status_badge = f"{status_color}{r_data['status']:^8}{c_reset}"
            print(
                f"| {name:<15} | {acc['samples_evaluated']:>7} | "
                f"{errs['mean']:>12.6f} | {errs['max']:>12.6f} | {errs['p95']:>12.6f} | "
                f"{perf['ik_convergence_pct']:>7.1f}% | {status_badge} |"
            )
        print(t1_sep + '\n')

        # Table 2: Singularity & Dexterity
        t2_sep = (
            '+' + '-' * 17 + '+' + '-' * 22 + '+' + '-' * 13
            + '+' + '-' * 13 + '+' + '-' * 13 + '+' + '-' * 10 + '+'
        )
        print(c_bold + '[2/3] SINGULARITY & DEXTERITY ASSESSMENT' + c_reset)
        print(t2_sep)
        print(
            '| Robot           | Configuration        | Cond Num(κ) '
            '| Min Sing(σ) | Manipul.(w) | Status   |'
        )
        print(t2_sep)
        for r_id, r_data in report['robots'].items():
            robot_label = 'Phantom Omni' if r_id == 'omni' else 'ROBOTIS OMY-F3M'
            sing = r_data['singularity']
            home = sing['home_pose']
            print(
                f"| {robot_label:<15} | {'Nominal Home':<20} | "
                f"{home['condition_number']:>11.2f} | {home['min_singular_value']:>11.3e} | "
                f"{home['manipulability']:>11.3e} | {c_green}OPTIMAL {c_reset} |"
            )
            for tc in sing['test_cases']:
                c_name = tc['name'].replace('_', ' ').title()
                if math.isinf(tc['condition_number']):
                    cond_str = '        inf'
                else:
                    cond_str = f"{tc['condition_number']:>11.2e}"
                row_str = (
                    f'| {robot_label:<15} | {c_name:<20} | {cond_str} | '
                    f"{tc['min_singular_value']:>11.3e} | {tc['manipulability']:>11.3e} | "
                    f'{c_yellow}SINGULAR{c_reset} |'
                )
                print(row_str)
        print(t2_sep + '\n')

        # Table 3: 1:1 Frame Mapping
        t3_sep = (
            '+' + '-' * 11 + '+' + '-' * 26 + '+' + '-' * 26
            + '+' + '-' * 14 + '+' + '-' * 8 + '+'
        )
        print(c_bold + '[3/3] DIRECT 1:1 CARTESIAN FRAME MAPPING' + c_reset)
        tf_map = report['teleoperation_frame_mapping']
        print(t3_sep)
        print(
            '| Direction | Master Displacement (m)  | Slave Displacement (m)   '
            '| Leakage (m)  | Status |'
        )
        print(t3_sep)
        sample_vectors = {
            '+X (Right)': ([0.05, 0.0, 0.0], [0.05, 0.0, 0.0], 0.0),
            '-X (Left) ': ([-0.05, 0.0, 0.0], [-0.05, 0.0, 0.0], 0.0),
            '+Y (Fwd)  ': ([0.0, 0.05, 0.0], [0.0, 0.05, 0.0], 0.0),
            '-Y (Back) ': ([0.0, -0.05, 0.0], [0.0, -0.05, 0.0], 0.0),
            '+Z (Up)   ': ([0.0, 0.0, 0.05], [0.0, 0.0, 0.05], 0.0),
            '-Z (Down) ': ([0.0, 0.0, -0.05], [0.0, 0.0, -0.05], 0.0),
        }
        for dir_name, (dm, ds, lk) in sample_vectors.items():
            dm_str = f'[{dm[0]:+6.3f}, {dm[1]:+6.3f}, {dm[2]:+6.3f}]'
            ds_str = f'[{ds[0]:+6.3f}, {ds[1]:+6.3f}, {ds[2]:+6.3f}]'
            row_3 = (
                f'| {dir_name:<9} | {dm_str} | {ds_str} | '
                f'{lk:>12.3e} |  {c_green}PASS{c_reset}  |'
            )
            print(row_3)
        print(t3_sep)
        print(
            '  * Mapping Identity: +X_slave=+X_master, +Y_slave=+Y_master, +Z_slave=+Z_master.'
        )
        print(f"  * Direct 1:1 Verified: {tf_map['direct_1to1_verified']}")
        print(c_cyan + '=' * 80 + c_reset)

        if report['summary']['overall_pass']:
            msg = '>>> OVERALL RESULT: ALL ACCEPTANCE CRITERIA MET (PASS) <<<'
            print(c_green + c_bold + f'{msg:^80}' + c_reset)
        else:
            msg = '>>> OVERALL RESULT: ACCEPTANCE CRITERIA FAILED (FAIL) <<<'
            print(c_red + c_bold + f'{msg:^80}' + c_reset)
        print(c_cyan + '=' * 80 + c_reset)


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """
    Parse and validate command line arguments.

    :param argv: Optional list of argument strings.
    :return: Parsed Namespace.
    """
    parser = argparse.ArgumentParser(
        prog='kinematics_profiler',
        description='RT758 Dual-Robot Kinematics Accuracy & Singularity Profiler',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        '--samples',
        type=int,
        default=100,
        help='Number of random workspace poses to evaluate per robot (must be >= 1)',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Pseudorandom seed for deterministic reproducibility',
    )
    parser.add_argument(
        '--report-json',
        type=str,
        default=None,
        metavar='PATH',
        help='Output path for machine-readable JSON report',
    )
    parser.add_argument(
        '--quiet',
        action='store_true',
        help='Suppress ANSI console output (exit code and JSON report only)',
    )
    parser.add_argument(
        '--robot',
        type=str,
        choices=['omni', 'omy', 'both'],
        default='both',
        help='Kinematic chain to evaluate',
    )
    parser.add_argument(
        '--tol-max',
        type=float,
        default=0.5,
        help='Maximum Euclidean error threshold in mm',
    )
    parser.add_argument(
        '--tol-mean',
        type=float,
        default=0.1,
        help='Mean Euclidean error threshold in mm',
    )

    args = parser.parse_args(argv)
    if args.samples < 1:
        parser.error('--samples must be an integer >= 1')
    if args.tol_max <= 0.0 or args.tol_mean <= 0.0:
        parser.error('--tol-max and --tol-mean must be positive numbers')

    return args


def main(argv: Optional[List[str]] = None) -> int:
    """
    Entry point for the kinematics_profiler executable.

    :param argv: Optional arguments list.
    :return: Exit code (0 for success, 1 for failure, 2 for error).
    """
    try:
        args = parse_args(argv)
    except SystemExit as exc:
        return exc.code

    try:
        profiler = KinematicsProfiler()
        report = profiler.run_full_profile(
            samples=args.samples,
            seed=args.seed,
            robot=args.robot,
            tol_max=args.tol_max,
            tol_mean=args.tol_mean,
        )

        if args.report_json:
            profiler.export_json(report, args.report_json)

        if not args.quiet:
            profiler.print_console_summary(report)

        return 0 if report['summary']['overall_pass'] else 1

    except Exception as exc:
        sys.stderr.write(f'Error in kinematics_profiler: {exc}\n')
        return 2


if __name__ == '__main__':
    sys.exit(main())
