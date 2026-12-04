"""This module contains classes to test
FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem."""

import math
import re
import types
import unittest
import warnings
from typing import Any

import mujoco
import numpy as np
import numpy.testing as npt

import pterasoftware as ps
from pterasoftware import (
    free_flight_multibody_flap_driven_aeroelastic_unsteady_problem as robot_problem_mod,
)
from tests.unit.fixtures import (
    free_flight_multibody_flap_driven_aeroelastic_unsteady_problem_fixtures as fixtures,
)
from tests.unit.fixtures import robot_description_fixtures

# The held body comparison's run: two flaps held, then one free time step (which builds
# nothing after it), with the fluid torque acting after two time steps.
HELD_STEPS = 2 * fixtures.STEPS_PER_FLAP
HELD_STEP_DISCARDS = 2


def _wing_force(problem: Any, step: int) -> np.ndarray:
    """Returns the first Airplane's first Wing's force at a time step, summed over its
    Panels (in geometry axes, N)."""
    wing = problem.get_steady_problem(step).airplanes[0].wings[0]
    return np.asarray(
        sum(np.array(panel.forces_GP1) for panel in wing.panels.ravel()), dtype=float
    )


def _center_of_mass_velocity(dynamics: Any) -> np.ndarray:
    """Returns the robot's center of mass's velocity in MuJoCo's world axes (m/s), from
    a copy of the engine's state."""
    model = dynamics.model
    data = mujoco.MjData(model)
    data.qpos[:] = dynamics.data.qpos
    data.qvel[:] = dynamics.data.qvel
    mujoco.mj_forward(model, data)
    mujoco.mj_subtreeVel(model, data)
    # Every body is in the base body's subtree (the base is the world's only child).
    return np.array(data.subtree_linvel[1], dtype=float)


class TestHeldBody(unittest.TestCase):
    """This is a class with functions to test that, with its airframe held, a
    FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem agrees with a
    FlapDrivenAeroelasticUnsteadyProblem on the same robot.

    With the airframe held, the robot is a flap drive on a fixed body, which the
    FlapDrive path simulates with its own equation of motion. With gravity off (the
    FlapDrive has no weight torque) and a nearly massless linkage (it models only the
    rotor and the wings), the two must agree to their integrators' accuracy.
    """

    robot_problem: Any
    flap_problem: Any
    num_steps: int

    @classmethod
    def setUpClass(cls) -> None:
        """Solve the robot problem and the FlapDrive problem once."""
        robot = fixtures.load_robot_fixture()
        cls.num_steps = HELD_STEPS + 1
        cls.robot_problem = fixtures.make_robot_problem_fixture(
            robot,
            prescribed_num_steps=HELD_STEPS,
            free_num_steps=1,
            step_discards=HELD_STEP_DISCARDS,
        )
        cls.flap_problem = fixtures.make_flap_problem_fixture(
            robot, cls.num_steps, step_discards=HELD_STEP_DISCARDS
        )
        ps.free_flight_aeroelastic_unsteady_ring_vortex_lattice_method.FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver(
            cls.robot_problem
        ).run(
            prescribed_wake=True, show_progress=False
        )
        ps.aeroelastic_unsteady_ring_vortex_lattice_method.AeroelasticUnsteadyRingVortexLatticeMethodSolver(
            cls.flap_problem
        ).run(
            prescribed_wake=True, show_progress=False
        )

    def test_flap_angles_match(self) -> None:
        """Test that the flap angles, and so the Wing's geometry, match."""
        robot_angles = np.array(self.robot_problem.flap_angles_rad[0])
        flap_angles = np.array(self.flap_problem.flap_angles_rad[0])
        self.assertEqual(robot_angles.shape, flap_angles.shape)
        # The run covers a real stroke, so the comparison isn't trivial.
        self.assertGreater(np.ptp(np.rad2deg(flap_angles)), 30.0)
        npt.assert_allclose(robot_angles, flap_angles, rtol=0.0, atol=1e-9)

    def test_motor_states_and_torques_match(self) -> None:
        """Test that the motor's angle, rate, and torque match."""
        npt.assert_allclose(
            self.robot_problem.flap_actuator_positions[0],
            self.flap_problem.flap_actuator_positions[0],
            rtol=0.0,
            atol=1e-7,
        )
        npt.assert_allclose(
            self.robot_problem.flap_actuator_velocities[0],
            self.flap_problem.flap_actuator_velocities[0],
            rtol=0.0,
            atol=1e-5,
        )
        npt.assert_allclose(
            self.robot_problem.flap_actuator_forces[0],
            self.flap_problem.flap_actuator_forces[0],
            rtol=0.0,
            atol=1e-10,
        )

    def test_fluid_torques_match(self) -> None:
        """Test that the fluid torque about the flap axis matches, and that it's
        withheld for the discarded time steps and acts after them."""
        robot_torques = np.array(self.robot_problem.flap_fluid_torques[0])
        flap_torques = np.array(self.flap_problem.flap_fluid_torques[0])
        npt.assert_allclose(robot_torques, flap_torques, rtol=0.0, atol=1e-9)
        self.assertGreater(np.abs(robot_torques).max(), 1e-3)

    def test_wing_forces_match(self) -> None:
        """Test that the Wing's aerodynamic force matches at every time step."""
        for step in range(self.num_steps):
            npt.assert_allclose(
                _wing_force(self.robot_problem, step),
                _wing_force(self.flap_problem, step),
                rtol=0.0,
                atol=1e-8,
            )

    def test_seed_crank_angles_equal_the_accepted_ones_when_held(self) -> None:
        """Test that each time step after the first records how far the accepted pass's
        crank angle is from the seed pass's, and that it's exactly zero while the
        airframe is held (both passes then run the same loads from the same state)."""
        differences = self.robot_problem.seed_crank_angle_differences_rad
        self.assertEqual(len(differences), 1)
        self.assertEqual(len(differences[0]), self.num_steps - 1)
        npt.assert_array_equal(differences[0], 0.0)

    def test_wing_loads_use_the_pose_their_geometry_was_built_at(self) -> None:
        """Test that a Wing's force reaches its body turned into the body's axes at the
        flap angle the loads' time step was built at, not another time step's.

        A wrong pose turns the wrench about the hinge, which leaves the hinge's torque
        (and so the held comparison) unchanged but moves the reactions on the airframe,
        so it needs this direct check.
        """
        problem = self.robot_problem
        operating_point = problem.get_steady_problem(0).operating_point
        body = fixtures.wing_root_body_fixture(problem.robot)
        body_id = problem.robot.model.body(body).id
        force_GP1 = np.array([0.1, -0.2, 0.3])
        loads = types.SimpleNamespace(
            stackWingForces_GP1=force_GP1[np.newaxis, :],
            stackWingMoments_GP1_CgP1=np.zeros((1, 3)),
        )
        # Geometry axes to body axes, which are the world axes at the reference pose.
        expected_world = np.diag([-1.0, 1.0, -1.0]) @ force_GP1
        flap_angles_deg = np.rad2deg(problem.flap_angles_rad[0])
        for step in (6, 12, 18):
            with self.subTest(step=step):
                # The time steps differ in flap angle, so a wrong pose would show.
                self.assertGreater(abs(flap_angles_deg[step] - flap_angles_deg[0]), 5.0)
                wrenches = problem._robot_wrenches(
                    operating_point, None, problem.step_discards, loads, step
                )
                R_body_to_world = (
                    problem._posed_at_geometry(step).xmat[body_id].reshape(3, 3)
                )
                npt.assert_allclose(
                    R_body_to_world @ wrenches[body][0],
                    expected_world,
                    rtol=0.0,
                    atol=1e-14,
                )

    def test_transmission_torques_are_nan(self) -> None:
        """Test that the transmission torque history holds NaN, since the robot's
        linkage has no single value for it."""
        torques = np.array(self.robot_problem.flap_transmission_torques[0])
        self.assertEqual(len(torques), len(self.flap_problem.flap_angles_rad[0]))
        self.assertTrue(np.all(np.isnan(torques)))

    def test_histories_cover_every_step(self) -> None:
        """Test that every flap history has as many entries as the FlapDrive
        problem's."""
        expected = len(self.flap_problem.flap_angles_rad[0])
        for name in (
            "flap_actuator_positions",
            "flap_actuator_velocities",
            "flap_actuator_accelerations",
            "flap_actuator_forces",
            "flap_fluid_torques",
            "flap_angles_rad",
            "flap_angle_derivatives_rad",
            "flap_angle_second_derivatives_rad",
        ):
            with self.subTest(name=name):
                self.assertEqual(len(getattr(self.robot_problem, name)[0]), expected)


class TestRobotProblem(unittest.TestCase):
    """This is a class with functions to test a
    FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem's construction, its loads,
    and its passes, without solving it."""

    robot: Any

    @classmethod
    def setUpClass(cls) -> None:
        """Load the test robot once."""
        cls.robot = fixtures.load_robot_fixture()

    def test_mass_properties_match_mujocos_mass_matrix(self) -> None:
        """Test that the robot's mass and its inertia about CgP1 match the ones in
        MuJoCo's mass matrix: the free joint's rotational block is the whole robot's
        inertia about the base body's origin, in the base body's axes."""
        robot = self.robot
        model = robot.model
        data = mujoco.MjData(model)
        for drive in robot.drives:
            data.qpos[drive.joints.qpos_indices] = drive.joints.joint_angles(
                drive.level_gearbox_crank_joint_angle_rad
            )
        mujoco.mj_forward(model, data)
        mass_matrix = np.zeros((model.nv, model.nv))
        mujoco.mj_fullM(model, data, mass_matrix)

        base_id = model.body(robot.base_body).id
        R_base_to_world = data.xmat[base_id].reshape(3, 3)
        total_mass = float(mujoco.mj_getTotalmass(model))
        I_origin_base = mass_matrix[3:6, 3:6]
        # Moved to the center of mass, then to CgP1, in the base body's axes.
        r_base = R_base_to_world.T @ (data.subtree_com[base_id] - data.xpos[base_id])
        I_com_base = I_origin_base - total_mass * (
            np.dot(r_base, r_base) * np.eye(3) - np.outer(r_base, r_base)
        )
        d_base = R_base_to_world.T @ (
            data.subtree_com[base_id] - robot.cgP1_world_worldOrigin
        )
        I_cgP1_base = I_com_base + total_mass * (
            np.dot(d_base, d_base) * np.eye(3) - np.outer(d_base, d_base)
        )
        expected = R_base_to_world @ I_cgP1_base @ R_base_to_world.T

        mass, I_BP1_CgP1 = robot_problem_mod._robot_mass_properties(robot)
        self.assertAlmostEqual(mass, total_mass, places=14)
        npt.assert_allclose(I_BP1_CgP1, expected, rtol=0.0, atol=1e-12)
        npt.assert_array_equal(I_BP1_CgP1, I_BP1_CgP1.T)

    def test_problem_takes_the_robots_mass_and_inertia(self) -> None:
        """Test that the problem's mass and inertia are the robot's."""
        problem = fixtures.make_robot_problem_fixture(self.robot)
        mass, I_BP1_CgP1 = robot_problem_mod._robot_mass_properties(self.robot)
        self.assertEqual(problem.mass, mass)
        npt.assert_array_equal(problem.I_BP1_CgP1, I_BP1_CgP1)
        self.assertIs(problem.robot, self.robot)
        self.assertEqual(
            problem.wing_bodies, (fixtures.wing_root_body_fixture(self.robot),)
        )

    def test_gravity_is_set_from_g_E_in_the_z_up_world(self) -> None:
        """Test that MuJoCo's gravity is the OperatingPoint's g_E, turned into the z up
        world."""
        problem = fixtures.make_robot_problem_fixture(self.robot, g_E_down=9.80665)
        npt.assert_allclose(
            problem.robot_dynamics.model.opt.gravity,
            [0.0, 0.0, -9.80665],
            rtol=0.0,
            atol=1e-15,
        )

    def test_starts_at_the_initial_operating_points_state(self) -> None:
        """Test that the robot starts at the initial OperatingPoint's state: CgP1 at its
        position, flying level north at the speed (pitched up by the angle of attack),
        and not rotating."""
        problem = fixtures.make_robot_problem_fixture(self.robot)
        operating_point = problem.get_steady_problem(0).operating_point
        state = problem._body_state()
        npt.assert_allclose(
            state["position_E_Eo"], operating_point.CgP1_E_Eo, rtol=0.0, atol=1e-12
        )
        npt.assert_allclose(
            state["velocity_E__E"],
            [fixtures.SPEED_M_S, 0.0, 0.0],
            rtol=0.0,
            atol=1e-12,
        )
        npt.assert_allclose(state["omegas_BP1__E"], 0.0, rtol=0.0, atol=1e-12)
        pitch_rad = np.deg2rad(fixtures.ALPHA_DEG)
        # The body axes pitched up: from Earth axes, a rotation about y.
        R_pas_E_to_BP1 = np.array(
            [
                [np.cos(pitch_rad), 0.0, -np.sin(pitch_rad)],
                [0.0, 1.0, 0.0],
                [np.sin(pitch_rad), 0.0, np.cos(pitch_rad)],
            ]
        )
        npt.assert_allclose(
            state["R_pas_E_to_BP1"], R_pas_E_to_BP1, rtol=0.0, atol=1e-12
        )
        self.assertEqual(state["time"], 0.0)

    def test_mujoco_steps_per_time_step(self) -> None:
        """Test that each time step is split into the fewest equal MuJoCo steps no
        longer than mujoco_step_s, and that an exact multiple doesn't round up."""
        for mujoco_step_s, expected in (
            (1e-3, int(np.ceil(fixtures.DELTA_TIME_S / 1e-3))),
            (fixtures.DELTA_TIME_S / 4.0, 4),
            (fixtures.DELTA_TIME_S, 1),
            (1.0, 1),
        ):
            with self.subTest(mujoco_step_s=mujoco_step_s):
                problem = fixtures.make_robot_problem_fixture(
                    self.robot, mujoco_step_s=mujoco_step_s
                )
                self.assertEqual(problem.mujoco_steps_per_time_step, expected)

    def test_rejects_a_robot_that_isnt_a_robot_description(self) -> None:
        """Test that robot must be a RobotDescription."""
        with self.assertRaisesRegex(TypeError, "robot must be a RobotDescription"):
            fixtures.make_robot_problem_fixture(self.robot, problem_robot="robot")

    def test_rejects_a_bad_mujoco_step(self) -> None:
        """Test that mujoco_step_s must be a positive, finite number."""
        for mujoco_step_s in (0.0, -1e-3, float("nan"), float("inf"), True, "1e-3"):
            with self.subTest(mujoco_step_s=mujoco_step_s):
                with self.assertRaises(ValueError):
                    fixtures.make_robot_problem_fixture(
                        self.robot, mujoco_step_s=mujoco_step_s
                    )

    def test_rejects_wing_bodies_of_the_wrong_length(self) -> None:
        """Test that wing_bodies must have one entry per Wing."""
        body = fixtures.wing_root_body_fixture(self.robot)
        with self.assertRaises(ValueError):
            fixtures.make_robot_problem_fixture(self.robot, wing_bodies=[body, None])

    def test_rejects_a_driven_wing_off_its_drives_wing(self) -> None:
        """Test that a FlapDrive's Wing must be on its own robot drive's wing."""
        for body in (None, "airframe"):
            with self.subTest(body=body):
                with self.assertRaises(ValueError):
                    fixtures.make_robot_problem_fixture(self.robot, wing_bodies=[body])

    def test_geometry_check_reports_a_moved_wing(self) -> None:
        """Test that the first time step's Wing is checked against the robot's wing:

        its leading edge root's distance from the root frame's plane is reported, 0 mm
        as built, still about 0 mm with the Wing moved 5 mm along geometry x (in the
        plane, which isn't an error), and most of 5 mm with it moved 5 mm up (off the
        plane, which the test robot's root frame tilts about 22.5 deg from level).
        """
        pattern = re.compile(r"leading edge root is ([0-9.]+) mm")
        for shift_m, low_mm, high_mm in (
            ((0.0, 0.0, 0.0), 0.0, 0.001),
            # The test robot's root frame's x axis is 0.17 deg off geometry x, so this
            # leaves the plane by a hundredth of a millimeter.
            ((0.005, 0.0, 0.0), 0.0, 0.02),
            ((0.0, 0.0, 0.005), 4.0, 5.0),
        ):
            with self.subTest(shift_m=shift_m):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fixtures.make_robot_problem_fixture(
                        self.robot, ler_shift_m=shift_m, quiet=False
                    )
                    distances = [
                        float(match.group(1))
                        for warning in caught
                        if (match := pattern.search(str(warning.message)))
                    ]
                if high_mm < 1.0 and not distances:
                    # A Wing that matches within the tolerances doesn't warn.
                    continue
                self.assertEqual(len(distances), 1)
                self.assertGreaterEqual(distances[0], low_mm)
                self.assertLessEqual(distances[0], high_mm)

    def test_aerodynamic_loads_are_withheld_for_the_discarded_steps(self) -> None:
        """Test that the Wing's loads reach its body from time step step_discards on,
        and not before."""
        problem = fixtures.make_robot_problem_fixture(self.robot, step_discards=3)
        operating_point = problem.get_steady_problem(0).operating_point
        force_GP1 = np.array([0.1, -0.2, 0.3])
        loads = types.SimpleNamespace(
            stackWingForces_GP1=force_GP1[np.newaxis, :],
            stackWingMoments_GP1_CgP1=np.zeros((1, 3)),
        )
        body = fixtures.wing_root_body_fixture(self.robot)
        for step, expected_force in ((2, 0.0), (3, np.linalg.norm(force_GP1))):
            with self.subTest(step=step):
                wrenches = problem._robot_wrenches(
                    operating_point, None, step, loads, 0  # type: ignore[arg-type]
                )
                force = wrenches.get(body, (np.zeros(3), np.zeros(3)))[0]
                self.assertAlmostEqual(
                    float(np.linalg.norm(force)), float(expected_force), places=14
                )

    def test_external_loads_act_on_the_base_body(self) -> None:
        """Test that external_loads_fn's force and moment (in wind axes, relative to
        CgP1) reach the base body, turned into its axes (the body axes, FRD), and that
        no other body gets a load."""
        external: dict[str, np.ndarray] = {}

        def external_loads_fn(
            operating_point: ps.operating_point.OperatingPoint,
            airplane: ps.geometry.airplane.Airplane,
        ) -> tuple[np.ndarray, np.ndarray]:
            return external["force_W"], external["moment_W_CgP1"]

        problem = fixtures.make_robot_problem_fixture(
            self.robot, external_loads_fn=external_loads_fn
        )
        operating_point = problem.get_steady_problem(0).operating_point
        airplane = problem.get_steady_problem(0).airplanes[0]
        # Geometry axes (x aft, y right, z up) to body axes (x forward, y right, z
        # down).
        R_GP1_to_BP1 = np.diag([-1.0, 1.0, -1.0])
        T_W_to_GP1 = operating_point.T_pas_W_CgP1_to_GP1_CgP1[:3, :3]
        base_body = self.robot.base_body

        # A pure moment, the same about any point.
        external["force_W"] = np.zeros(3)
        external["moment_W_CgP1"] = np.array([0.01, -0.02, 0.03])
        wrenches = problem._robot_wrenches(operating_point, airplane, 0, None, 0)
        npt.assert_allclose(wrenches[base_body][0], 0.0, rtol=0.0, atol=1e-15)
        npt.assert_allclose(
            wrenches[base_body][1],
            R_GP1_to_BP1 @ T_W_to_GP1 @ external["moment_W_CgP1"],
            rtol=0.0,
            atol=1e-15,
        )

        # A pure force.
        external["force_W"] = np.array([0.4, 0.5, -0.6])
        external["moment_W_CgP1"] = np.zeros(3)
        wrenches = problem._robot_wrenches(operating_point, airplane, 0, None, 0)
        npt.assert_allclose(
            wrenches[base_body][0],
            R_GP1_to_BP1 @ T_W_to_GP1 @ external["force_W"],
            rtol=0.0,
            atol=1e-15,
        )
        for body, (force, moment) in wrenches.items():
            if body != base_body:
                npt.assert_array_equal(force, 0.0)
                npt.assert_array_equal(moment, 0.0)

    def test_a_free_pass_changes_the_momentum_by_gravity_alone(self) -> None:
        """Test that a free pass with no loads changes the robot's center of mass's
        velocity by gravity over the time step, whatever the drive does inside it, and
        advances the time by one time step."""
        problem = fixtures.make_robot_problem_fixture(self.robot, g_E_down=9.80665)
        dynamics = problem.robot_dynamics
        before = _center_of_mass_velocity(dynamics)
        start_time = dynamics.time
        problem._run_pass({}, held=False)
        after = _center_of_mass_velocity(dynamics)
        self.assertAlmostEqual(
            dynamics.time - start_time, fixtures.DELTA_TIME_S, places=15
        )
        npt.assert_allclose(
            after - before,
            [0.0, 0.0, -9.80665 * fixtures.DELTA_TIME_S],
            rtol=0.0,
            atol=1e-9,
        )

    def test_save_and_restore_put_back_the_robot(self) -> None:
        """Test that a pass after _restore_body repeats the first pass exactly, as the
        sub-iteration's trials need."""
        problem = fixtures.make_robot_problem_fixture(self.robot)
        dynamics = problem.robot_dynamics
        snapshot = problem._save_body()
        problem._run_pass({}, held=False)
        first = (dynamics.data.qpos.copy(), dynamics.data.qvel.copy(), dynamics.time)
        problem._restore_body(snapshot)
        problem._run_pass({}, held=False)
        npt.assert_array_equal(dynamics.data.qpos, first[0])
        npt.assert_array_equal(dynamics.data.qvel, first[1])
        self.assertEqual(dynamics.time, first[2])


def _brute_force_rk4_limit_s(
    motor_inertia: float, position_gain: float, rate_gain: float
) -> float:
    """Returns the longest step at which RK4 keeps the linear loop I e'' = -kp e - kd
    e' stable, found independently of _rk4_stable_step_s: RK4's one step matrix for x'
    = A x is the Taylor series of e^(A h) to fourth order, and the step is stable while
    its spectral radius is at most 1, bisected over h."""
    A = np.array(
        [[0.0, 1.0], [-position_gain / motor_inertia, -rate_gain / motor_inertia]]
    )

    def stable(h: float) -> bool:
        Ah = A * h
        step_matrix = (
            np.eye(2)
            + Ah
            + Ah @ Ah / 2.0
            + Ah @ Ah @ Ah / 6.0
            + Ah @ Ah @ Ah @ Ah / 24.0
        )
        return bool(np.max(np.abs(np.linalg.eigvals(step_matrix))) <= 1.0 + 1e-12)

    low, high = 0.0, 1.0
    while stable(high):
        high *= 2.0
    for _ in range(80):
        middle = 0.5 * (low + high)
        if stable(middle):
            low = middle
        else:
            high = middle
    return low


class TestMujocoStepStability(unittest.TestCase):
    """This is a class with functions to test the MuJoCo step's stability limit: the
    limit itself, the probe of the controller's gains, and the warning."""

    robot: Any

    @classmethod
    def setUpClass(cls) -> None:
        """Load the test robot once."""
        cls.robot = fixtures.load_robot_fixture()

    def test_limit_matches_brute_force_rk4(self) -> None:
        """Test that the limit is where RK4's step matrix on the linear loop stops being
        stable, for an overdamped loop (the FAAV's gains), an underdamped one, a gentle
        one, and a pure rate gain, which is 2.785 / (kd / I) exactly."""
        inertia = robot_description_fixtures.ROTOR_INERTIA
        for position_gain, rate_gain in (
            (1.0, 0.01),
            (1.0, 1e-4),
            (2e-3, 2e-5),
            (0.0, 0.01),
        ):
            with self.subTest(position_gain=position_gain, rate_gain=rate_gain):
                self.assertAlmostEqual(
                    robot_problem_mod._rk4_stable_step_s(
                        inertia, position_gain, rate_gain
                    )
                    / _brute_force_rk4_limit_s(inertia, position_gain, rate_gain),
                    1.0,
                    places=9,
                )
        # RK4's stability region meets the negative real axis at -2.785293563405282.
        self.assertAlmostEqual(
            robot_problem_mod._rk4_stable_step_s(inertia, 0.0, 0.01)
            / (2.785293563405282 / (0.01 / inertia)),
            1.0,
            places=9,
        )

    def test_no_limit_without_inertia_gains_or_a_stable_loop(self) -> None:
        """Test that the limit is infinite with no inertia, no gains, or a loop that is
        unstable whatever the step (a negative gain)."""
        for inertia, position_gain, rate_gain in (
            (0.0, 1.0, 0.01),
            (1e-6, 0.0, 0.0),
            (1e-6, -1.0, 0.01),
            (1e-6, 1.0, -0.01),
        ):
            with self.subTest(
                inertia=inertia, position_gain=position_gain, rate_gain=rate_gain
            ):
                self.assertEqual(
                    robot_problem_mod._rk4_stable_step_s(
                        inertia, position_gain, rate_gain
                    ),
                    math.inf,
                )

    def test_probe_measures_the_controllers_gains(self) -> None:
        """Test that the probe gives a pure proportional and derivative controller's
        gains (a linear law, so the central differences are exact to round off) and
        leaves the state as it was.

        The controller here has no feedforward: a FlapDrive's feedforward depends on the
        motor's measured state (the linkage's inertia changes with the angle), so with
        it the probe measures the gains plus the feedforward's own slope, which is what
        the loop feels.
        """
        problem = fixtures.make_robot_problem_fixture(
            self.robot, flap_drive_kwargs=dict(feedforward=False)
        )
        drives = problem._robot_flap_drives
        qpos = problem.robot_dynamics.data.qpos.copy()
        # The motor starts exactly on its reference, so the feedback alone commands
        # nothing there. The constructor already probed: had it not restored the state,
        # the last actuator force would be a nudged state's, not zero.
        npt.assert_array_equal(drives.last_actuator_forces, 0.0)
        position_gain, rate_gain = drives.motor_loop_gains(0)
        self.assertAlmostEqual(position_gain / fixtures.POSITION_GAIN, 1.0, places=6)
        self.assertAlmostEqual(rate_gain / fixtures.RATE_GAIN, 1.0, places=6)
        npt.assert_array_equal(problem.robot_dynamics.data.qpos, qpos)
        # The probe's calls set the last actuator force, which the restore puts back.
        npt.assert_array_equal(drives.last_actuator_forces, 0.0)

    def test_probe_leaves_a_saturations_state(self) -> None:
        """Test that probing a saturating controller leaves its leaky buckets as they
        were."""
        problem = fixtures.make_robot_problem_fixture(
            self.robot,
            flap_drive_kwargs=dict(
                saturating=True,
                saturation_kwargs=dict(
                    motor_continuous_torque=1e-6, motor_peak_duration=0.01
                ),
            ),
        )
        saturation = problem.flap_drives[0].actuator_state_holders[0]
        before = saturation.save_state()
        problem._robot_flap_drives.motor_loop_gains(0)
        self.assertEqual(saturation.save_state(), before)

    def _step_warnings(self, **kwargs: Any) -> tuple[Any, list[str]]:
        """Builds a problem with the FAAV's stiff gains and returns it and its MuJoCo
        step warnings."""
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            problem = fixtures.make_robot_problem_fixture(
                self.robot,
                quiet=False,
                flap_drive_kwargs=dict(saturating=True),
                **kwargs,
            )
        return problem, [
            str(warning.message)
            for warning in caught
            if "keeps flap_drives[0]'s motor loop stable" in str(warning.message)
        ]

    def test_warns_above_the_limit(self) -> None:
        """Test that with the FAAV's stiff gains (a rate gain of 0.01 N*m*s/rad on its
        1.089e-6 kg*m^2 rotor) a 1 ms MuJoCo step warns, and the limit is the loop's
        (about 0.31 ms)."""
        problem, messages = self._step_warnings(mujoco_step_s=1e-3)
        self.assertEqual(len(messages), 1)
        inertia = robot_description_fixtures.ROTOR_INERTIA
        self.assertAlmostEqual(
            problem.mujoco_step_limits_s[0]
            / _brute_force_rk4_limit_s(inertia, 1.0, 0.01),
            1.0,
            places=5,
        )

    def test_default_step_is_under_the_limit(self) -> None:
        """Test that the default MuJoCo step (0.25 ms) doesn't warn with the FAAV's
        stiff gains."""
        _, messages = self._step_warnings()
        self.assertEqual(messages, [])

    def test_no_check_with_a_control_period(self) -> None:
        """Test that with a control period (the controller's force held between updates,
        so RK4 doesn't integrate the loop's stiffness) there is no limit and no
        warning."""
        problem, messages = self._step_warnings(
            mujoco_step_s=1e-3, control_period_s=1e-3
        )
        self.assertEqual(messages, [])
        self.assertEqual(problem.mujoco_step_limits_s, (math.inf,))


class _RecordingProblem(
    robot_problem_mod.FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem
):
    """A FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem that records the
    robot's center of mass's velocity each time the parent commits a time step's state
    (the robot then sits at that state), keyed by the time step just solved.

    The class has slots, so the record lives in a module level dict keyed by each
    instance's id.
    """

    __slots__ = ()

    def _commit_next_problem(
        self,
        next_operating_point: ps.operating_point.OperatingPoint,
        next_airplane: ps.geometry.airplane.Airplane | None,
        step: int,
    ) -> None:
        _COMMITTED_VELOCITIES.setdefault(id(self), {})[step] = _center_of_mass_velocity(
            self.robot_dynamics
        )
        super()._commit_next_problem(next_operating_point, next_airplane, step)


# Each _RecordingProblem's center of mass velocities (in world axes, m/s), by its id and
# then by the time step just solved.
_COMMITTED_VELOCITIES: dict[int, dict[int, np.ndarray]] = {}


class TestFreeFlightGravity(unittest.TestCase):
    """This is a class with functions to test that, in a solved free flight run with no
    aerodynamic or external loads, the robot's center of mass falls at exactly g.

    The parent's one body path adds the weight, mass * g_E, to its loads, while the
    multibody path's gravity is MuJoCo's, on every body. So a center of mass falling at
    exactly g, not 2 g or 0, shows that the parent's weight term is never added and
    MuJoCo's gravity is set, through the whole strongly coupled sub-iteration. The drive
    keeps flapping, which moves the center of mass relative to the airframe but can't
    change its velocity, since the drive's forces are internal.
    """

    velocities: dict[int, np.ndarray]
    prescribed_num_steps: int
    num_steps: int

    @classmethod
    def setUpClass(cls) -> None:
        """Solve one free flight run with gravity on and the aerodynamic loads withheld
        for every time step."""
        robot = fixtures.load_robot_fixture()
        cls.prescribed_num_steps = 1
        free_num_steps = 4
        cls.num_steps = cls.prescribed_num_steps + free_num_steps
        problem = fixtures.make_robot_problem_fixture(
            robot,
            prescribed_num_steps=cls.prescribed_num_steps,
            free_num_steps=free_num_steps,
            g_E_down=9.80665,
            step_discards=100,
            problem_class=_RecordingProblem,
        )
        ps.free_flight_aeroelastic_unsteady_ring_vortex_lattice_method.FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver(
            problem
        ).run(
            prescribed_wake=True, show_progress=False
        )
        cls.velocities = _COMMITTED_VELOCITIES.pop(id(problem))

    def test_every_built_time_step_is_committed(self) -> None:
        """Test that the parent committed a state after every time step but the last
        (which builds nothing after it)."""
        self.assertEqual(sorted(self.velocities), list(range(self.num_steps - 1)))

    def test_center_of_mass_falls_at_g_in_free_flight(self) -> None:
        """Test that over each free flight time step the center of mass's velocity
        changes by g times the time step, straight down (world -z), and not sideways."""
        expected = np.array([0.0, 0.0, -9.80665 * fixtures.DELTA_TIME_S])
        for step in range(self.prescribed_num_steps, self.num_steps - 1):
            with self.subTest(step=step):
                npt.assert_allclose(
                    self.velocities[step] - self.velocities[step - 1],
                    expected,
                    rtol=0.0,
                    atol=1e-9,
                )


class TestSaturatingMotorHeldBody(unittest.TestCase):
    """This is a class with functions to test that, with a motor that saturates in a
    good share of its controller's calls, the held robot still agrees with a
    FlapDrivenAeroelasticUnsteadyProblem using the same saturating actuator.

    The saturation (the FAAV's motor, at a supply voltage low enough that it can't give
    the torque the stiff gains ask for at the flapping speed) keeps state across calls:
    its leaky buckets. The multibody problem runs each time step's seed pass and then
    restores the robot, so the agreement shows the buckets' state is restored with it
    and carried by the accepted pass only. It runs at the default MuJoCo step (0.25 ms),
    under the stiff gains' stability limit (about 0.31 ms).
    """

    robot_problem: Any
    flap_problem: Any
    robot_counts: list[int]
    flap_counts: list[int]

    @classmethod
    def setUpClass(cls) -> None:
        """Solve the robot problem and the FlapDrive problem once, each with its own
        saturation."""
        robot = fixtures.load_robot_fixture()
        held_steps = 2 * 8
        cls.robot_counts = [0, 0]
        cls.flap_counts = [0, 0]
        flap_drive_kwargs: dict[str, Any] = dict(saturating=True, supply_voltage=4.7)
        cls.robot_problem = fixtures.make_robot_problem_fixture(
            robot,
            prescribed_num_steps=held_steps,
            free_num_steps=1,
            step_discards=HELD_STEP_DISCARDS,
            flap_drive_kwargs=dict(flap_drive_kwargs, counts=cls.robot_counts),
        )
        cls.flap_problem = fixtures.make_flap_problem_fixture(
            robot,
            held_steps + 1,
            step_discards=HELD_STEP_DISCARDS,
            flap_drive_kwargs=dict(flap_drive_kwargs, counts=cls.flap_counts),
        )
        ps.free_flight_aeroelastic_unsteady_ring_vortex_lattice_method.FreeFlightAeroelasticUnsteadyRingVortexLatticeMethodSolver(
            cls.robot_problem
        ).run(
            prescribed_wake=True, show_progress=False
        )
        ps.aeroelastic_unsteady_ring_vortex_lattice_method.AeroelasticUnsteadyRingVortexLatticeMethodSolver(
            cls.flap_problem
        ).run(
            prescribed_wake=True, show_progress=False
        )

    def test_the_motor_saturates(self) -> None:
        """Test that the saturation clips a good share of each path's calls, so the
        comparison exercises it."""
        for name, counts in (
            ("robot", self.robot_counts),
            ("FlapDrive", self.flap_counts),
        ):
            with self.subTest(path=name):
                self.assertGreater(counts[1] / counts[0], 0.1)

    def test_restore_puts_back_the_saturations_state(self) -> None:
        """Test that _restore_body puts the saturation's leaky buckets back exactly,
        after a pass that fills them, as the seed pass and every trial need.

        The comparison above can't show this: at its supply voltage the motor is limited
        by its torque speed line, which keeps no state. Here the motor's continuous
        torque is tiny, so every call fills its bucket.
        """
        problem = fixtures.make_robot_problem_fixture(
            fixtures.load_robot_fixture(),
            flap_drive_kwargs=dict(
                saturating=True,
                saturation_kwargs=dict(
                    motor_continuous_torque=1e-6, motor_peak_duration=0.01
                ),
            ),
        )
        saturation = problem.flap_drives[0].actuator_state_holders[0]
        before = saturation.save_state()
        snapshot = problem._save_body()
        problem._run_pass({}, held=True)
        # The pass must have changed the buckets, or the restore would show nothing.
        self.assertNotEqual(saturation.save_state(), before)
        problem._restore_body(snapshot)
        self.assertEqual(saturation.save_state(), before)

    def test_flap_angles_and_motor_torques_match(self) -> None:
        """Test that the flap angles and the motor's torque match while it saturates."""
        npt.assert_allclose(
            self.robot_problem.flap_angles_rad[0],
            self.flap_problem.flap_angles_rad[0],
            rtol=0.0,
            atol=np.deg2rad(1e-4),
        )
        npt.assert_allclose(
            self.robot_problem.flap_actuator_forces[0],
            self.flap_problem.flap_actuator_forces[0],
            rtol=0.0,
            atol=2e-5,
        )


if __name__ == "__main__":
    unittest.main()
