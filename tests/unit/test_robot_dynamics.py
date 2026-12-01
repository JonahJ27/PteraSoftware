"""This module contains classes to test RobotDynamics."""

import shutil
import tempfile
import unittest
import warnings
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from scipy.integrate import solve_ivp

from pterasoftware import _mujoco_model, _robot_dynamics, flap_drive, robot_description
from tests.unit.fixtures import robot_description_fixtures as fixtures


def _momenta_and_energy(
    dynamics: _robot_dynamics.RobotDynamics,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Returns the robot's linear momentum (in world axes), its angular momentum about
    its center of mass (in world axes), its center of mass (in world axes, relative to
    the world origin), and its kinetic energy, from MuJoCo's own subtree quantities at
    the dynamics' current qpos and qvel."""
    model, data = dynamics.model, dynamics.data
    qacc = data.qacc.copy()
    mujoco.mj_forward(model, data)
    mujoco.mj_subtreeVel(model, data)
    mujoco.mj_energyVel(model, data)
    base = model.body("airframe").id
    linear = model.body_subtreemass[base] * data.subtree_linvel[base].copy()
    angular = data.subtree_angmom[base].copy()
    center = data.subtree_com[base].copy()
    energy = float(data.energy[1])
    # mj_forward's own qacc ignores the linkages, so put back the dynamics' one.
    data.qacc[:] = qacc
    return linear, angular, center, energy


class TestRobotDynamics(unittest.TestCase):
    """This class contains methods for testing RobotDynamics on the fixture robot (one
    drive with a rotor, a mirrored wing, and the CAD's wing masses)."""

    folder: Path
    robot: robot_description.RobotDescription

    @classmethod
    def setUpClass(cls) -> None:
        """Write and load the fixture robot once."""
        cls.folder = Path(tempfile.mkdtemp())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.robot = robot_description.RobotDescription(
                fixtures.write_robot_folder_fixture(
                    cls.folder, with_rotor=True, with_wings=True
                )
            )

    @classmethod
    def tearDownClass(cls) -> None:
        """Remove the folder."""
        shutil.rmtree(cls.folder, ignore_errors=True)

    def _moving(self) -> _robot_dynamics.RobotDynamics:
        """Returns a RobotDynamics with the base tilted, moving, and spinning, and the
        gearbox crank turning."""
        dynamics = _robot_dynamics.RobotDynamics(self.robot)
        base_qpos = dynamics.base_qpos
        quat_wxyz = np.array([0.9, 0.1, 0.3, -0.2])
        base_qpos[3:] = quat_wxyz / np.linalg.norm(quat_wxyz)
        dynamics.set_state(
            base_qpos, np.array([0.1, -0.2, 0.05, 0.3, -0.2, 0.5]), [0.2], [30.0]
        )
        return dynamics

    def test_linkage_exact_after_steps(self) -> None:
        """Test that after steps under a motor force, every mechanism hinge's angle and
        rate are exactly their drive's kinematics at its gearbox crank."""
        dynamics = self._moving()
        dynamics.set_drive_forces(np.array([0.05]))
        for _ in range(50):
            dynamics.step(5e-4)
        joints = self.robot.drives[0].joints
        angle_rad = float(dynamics.gearbox_crank_joint_angles_rad[0])
        rate_rad = float(dynamics.gearbox_crank_joint_rates_rad[0])
        jacobian, _ = joints.jacobian_and_hessian(angle_rad)
        np.testing.assert_array_equal(
            dynamics.data.qpos[joints.qpos_indices], joints.joint_angles(angle_rad)
        )
        np.testing.assert_allclose(
            dynamics.data.qvel[joints.dof_indices], jacobian * rate_rad, atol=1e-13
        )
        # The crank turned, so the check isn't of a mechanism at rest.
        self.assertGreater(abs(angle_rad - 0.2), 0.3)

    def test_the_loop_stays_closed_in_velocity_and_acceleration(self) -> None:
        """Test that the qvel and qacc the engine sets (from the velocity map's
        Jacobians and the Hessian term) keep each pin of the loop together: the pin,
        taken as a point fixed in either of the two bodies it joins, has the same
        velocity and acceleration in both, by MuJoCo's own point Jacobians and their
        time derivatives (mj_jac and mj_jacDot), which know nothing of CrankLinkage.

        The two pins are the crank pin (the gearbox crank and the link's end body, at
        the link's end hinge) and the wing crank pin (the wing and the link, at the
        link's hinge on the wing crank), so the whole loop is covered. The robot is
        free, spinning, under a motor force and a wing wrench, so every term counts.
        """
        dynamics = self._moving()
        dynamics.set_drive_forces(np.array([0.05]))
        dynamics.set_body_wrenches(
            {"wing": (np.array([0.2, -0.1, 0.3]), np.array([0.01, 0.02, -0.01]))}
        )
        model, data = dynamics.model, dynamics.data
        pins = (
            ("gearbox_crank", "link_end", "link_on_gearbox_crank_hinge"),
            ("wing", "link", "link_on_wing_crank_hinge"),
        )
        worst_velocity, worst_acceleration, largest = 0.0, 0.0, 0.0
        for _ in range(6):
            for _ in range(20):
                dynamics.step(2e-4)
            # The engine's last evaluation left qvel, qacc, and MuJoCo's position and
            # velocity quantities at the current state.
            for first, second, hinge in pins:
                # The pin's world position: its hinge's anchor.
                point = data.xanchor[model.joint(hinge).id].copy()
                velocities, accelerations = [], []
                for body_name in (first, second):
                    body = model.body(body_name).id
                    # The point's Jacobian and its time derivative, as a point fixed in
                    # this body.
                    jacobian = np.zeros((3, model.nv))
                    jacobian_rate = np.zeros((3, model.nv))
                    mujoco.mj_jac(model, data, jacobian, None, point, body)
                    mujoco.mj_jacDot(model, data, jacobian_rate, None, point, body)
                    # Its velocity, J qvel, and acceleration, J qacc + J' qvel.
                    velocities.append(jacobian @ data.qvel)
                    accelerations.append(
                        jacobian @ data.qacc + jacobian_rate @ data.qvel
                    )
                worst_velocity = max(
                    worst_velocity, float(np.abs(velocities[0] - velocities[1]).max())
                )
                worst_acceleration = max(
                    worst_acceleration,
                    float(np.abs(accelerations[0] - accelerations[1]).max()),
                )
                largest = max(largest, float(np.abs(accelerations[0]).max()))
        # The pins' accelerations reach tens of m/s^2 here; both sides agree to round
        # off.
        self.assertGreater(largest, 1.0)
        self.assertLess(worst_velocity, 1e-12)
        self.assertLess(worst_acceleration, 1e-10 * largest)

    def test_evaluate_matches_lagrange_multipliers(self) -> None:
        """Test that the acceleration the engine's reduced equations give (T' M T a =
        T' (f - M b), then qacc = T a + b) is the one the full constrained mechanism
        gives by Lagrange multipliers, a formulation that uses none of T, b, or
        CrankLinkage: [M C'; C 0] [qacc; lambda] = [f; -C' qvel], with C the
        mechanism's constraints on qvel and C' their time derivative.

        The constraints: the crank pin stays together (the link's end hinge's anchor
        as a point fixed in the gearbox crank and in the link's end body, by MuJoCo's
        mj_jac and mj_jacDot), the link's end bearing turns with the gearbox crank, the
        mirrored wing turns opposite the wing through the 1:1 gear, and the rotor turns
        at the gear ratio times the gearbox crank. M and f
        are MuJoCo's own at the engine's state. The robot is free, spinning, under a
        motor force and a wing wrench.
        """
        dynamics = self._moving()
        dynamics.set_drive_forces(np.array([0.05]))
        dynamics.set_body_wrenches(
            {"wing": (np.array([0.2, -0.1, 0.3]), np.array([0.01, 0.02, -0.01]))}
        )
        model, data = dynamics.model, dynamics.data
        drive = self.robot.drives[0]
        gear_ratio = drive.joints.linkage.gear_ratio
        # The fixture's drive has a rotor.
        rotor_joint = drive.rotor_joint
        assert rotor_joint is not None
        worst, largest = 0.0, 0.0
        for _ in range(5):
            for _ in range(20):
                dynamics.step(2e-4)
            # The engine's last evaluation left qvel, qacc, and qfrc_smooth (f, with the
            # drive's torque on the rotor hinge and the wing's wrench) at this state.
            engine_qacc = data.qacc.copy()
            forces = data.qfrc_smooth.copy()
            # MuJoCo's mass matrix, computed here.
            mass_matrix = np.zeros((model.nv, model.nv))
            mujoco.mj_fullM(model, data, mass_matrix)

            rows, biases = [], []
            # The crank pin: its velocity as a point fixed in the gearbox crank minus as
            # a point fixed in the link's end body is zero, and so is its acceleration:
            # (J1 - J2) qacc + (J1' - J2') qvel = 0.
            point = data.xanchor[model.joint("link_on_gearbox_crank_hinge").id].copy()
            jacobians, jacobian_rates = [], []
            for body_name in ("gearbox_crank", "link_end"):
                body = model.body(body_name).id
                jacobian = np.zeros((3, model.nv))
                jacobian_rate = np.zeros((3, model.nv))
                mujoco.mj_jac(model, data, jacobian, None, point, body)
                mujoco.mj_jacDot(model, data, jacobian_rate, None, point, body)
                jacobians.append(jacobian)
                jacobian_rates.append(jacobian_rate)
            # Only its two components across the hinges' common axis (the world's x axis
            # at the reference pose, turned with the base): along that axis the parallel
            # hinges already keep it together, so that row would repeat the others and
            # make the system singular.
            base = model.body(self.robot.base_body).id
            across = data.xmat[base].reshape(3, 3)[:, 1:].T
            rows.append(across @ (jacobians[0] - jacobians[1]))
            biases.append(
                across @ ((jacobian_rates[0] - jacobian_rates[1]) @ data.qvel)
            )

            # The link's end bearing turns with the gearbox crank (the engine's modeling
            # choice for the bearing, whose spin the CAD's pin leaves free): their
            # angular velocities about the hinges' common axis are equal, and so are
            # their angular accelerations, by MuJoCo's rotation Jacobians.
            axis = data.xmat[base].reshape(3, 3)[:, 0]
            rotation_jacobians, rotation_rates = [], []
            for body_name in ("link_end", "gearbox_crank"):
                body = model.body(body_name).id
                rotation_jacobian = np.zeros((3, model.nv))
                rotation_rate = np.zeros((3, model.nv))
                mujoco.mj_jac(model, data, None, rotation_jacobian, point, body)
                mujoco.mj_jacDot(model, data, None, rotation_rate, point, body)
                rotation_jacobians.append(rotation_jacobian)
                rotation_rates.append(rotation_rate)
            rows.append(axis @ (rotation_jacobians[0] - rotation_jacobians[1])[None, :])
            biases.append(
                np.atleast_1d(
                    axis @ (rotation_rates[0] - rotation_rates[1]) @ data.qvel
                )
            )

            def dof(joint_name: str) -> int:
                # A hinge's index in qvel.
                return int(model.jnt_dofadr[model.joint(joint_name).id])

            # The 1:1 gear: both wing hinges share an axis in the fixture's MJCF, and
            # the mirrored wing turns opposite, so their rates sum to zero.
            gear_row = np.zeros((1, model.nv))
            gear_row[0, dof("wing_hinge")] = 1.0
            gear_row[0, dof("mirrored_wing_hinge")] = 1.0
            rows.append(gear_row)
            biases.append(np.zeros(1))
            # The rotor: its rate is the gear ratio times the gearbox crank's, with the
            # sign its direction gives (read from the current rates' sign only).
            sign = np.sign(
                data.qvel[dof(rotor_joint)] / data.qvel[dof("gearbox_crank_hinge")]
            )
            rotor_row = np.zeros((1, model.nv))
            rotor_row[0, dof(rotor_joint)] = 1.0
            rotor_row[0, dof("gearbox_crank_hinge")] = -sign * gear_ratio
            rows.append(rotor_row)
            biases.append(np.zeros(1))

            constraints = np.vstack(rows)
            bias = np.concatenate(biases)
            # The saddle point system, nonsingular with the five independent constraints
            # (the pin's two, the bearing's, the gear's, and the rotor's), which leave
            # the base's six and the gearbox crank's one free, as the engine's.
            count = constraints.shape[0]
            system = np.block(
                [
                    [mass_matrix, constraints.T],
                    [constraints, np.zeros((count, count))],
                ]
            )
            right_side = np.concatenate([forces, -bias])
            solution = np.linalg.solve(system, right_side)
            multiplier_qacc = solution[: model.nv]
            worst = max(worst, float(np.abs(multiplier_qacc - engine_qacc).max()))
            largest = max(largest, float(np.abs(engine_qacc).max()))
        self.assertGreater(largest, 1.0)
        self.assertLess(worst, 1e-9 * largest)

    def test_momentum_and_energy_conserved(self) -> None:
        """Test that the free robot with no loads and no gravity keeps its momentum and
        its kinetic energy while the mechanism turns."""
        dynamics = self._moving()
        linear0, angular0, _, energy0 = _momenta_and_energy(dynamics)
        for _ in range(200):
            dynamics.step(2.5e-4)
        linear1, angular1, _, energy1 = _momenta_and_energy(dynamics)
        np.testing.assert_allclose(linear1, linear0, atol=1e-9 * np.abs(linear0).max())
        np.testing.assert_allclose(
            angular1, angular0, atol=1e-8 * np.abs(angular0).max()
        )
        self.assertAlmostEqual(energy1 / energy0, 1.0, delta=1e-9)

    def test_motor_work_equals_energy_change(self) -> None:
        """Test that a constant drive force's work (force times the gearbox crank's
        turn) equals the kinetic energy it adds."""
        dynamics = self._moving()
        _, _, _, energy0 = _momenta_and_energy(dynamics)
        angle0_rad = float(dynamics.gearbox_crank_joint_angles_rad[0])
        force = 0.1
        dynamics.set_drive_forces(np.array([force]))
        for _ in range(200):
            dynamics.step(2.5e-4)
        _, _, _, energy1 = _momenta_and_energy(dynamics)
        work = force * (float(dynamics.gearbox_crank_joint_angles_rad[0]) - angle0_rad)
        self.assertGreater(abs(work), 0.1 * energy0)
        self.assertAlmostEqual((energy1 - energy0) / work, 1.0, delta=1e-7)

    def test_motor_reaction_keeps_momentum(self) -> None:
        """Test that the drive force is internal: it turns the mechanism but doesn't
        change the free robot's momentum (the stator's reaction lands on the
        airframe)."""
        dynamics = self._moving()
        linear0, angular0, _, _ = _momenta_and_energy(dynamics)
        dynamics.set_drive_forces(np.array([0.05]))
        for _ in range(200):
            dynamics.step(2.5e-4)
        linear1, angular1, _, _ = _momenta_and_energy(dynamics)
        np.testing.assert_allclose(linear1, linear0, atol=1e-9 * np.abs(linear0).max())
        np.testing.assert_allclose(
            angular1, angular0, atol=1e-7 * np.abs(angular0).max()
        )

    def test_fourth_order_convergence(self) -> None:
        """Test that halving the step cuts the error against a fine reference by about
        sixteen (RK4)."""

        def final_state(h: float) -> np.ndarray:
            dynamics = self._moving()
            dynamics.set_drive_forces(np.array([0.05]))
            for _ in range(round(0.02 / h)):
                dynamics.step(h)
            return np.concatenate(
                [
                    dynamics.base_qpos,
                    dynamics.base_qvel,
                    dynamics.gearbox_crank_joint_angles_rad,
                    dynamics.gearbox_crank_joint_rates_rad,
                ]
            )

        reference = final_state(1.25e-4)
        coarse = np.abs(final_state(2e-3) - reference).max()
        fine = np.abs(final_state(1e-3) - reference).max()
        self.assertGreater(coarse / fine, 12.0)

    def test_gravity_accelerates_the_center_of_mass(self) -> None:
        """Test that with gravity and no other loads the robot's linear momentum grows
        by its weight times the time (to RK4's error from the mechanism's motion)."""
        dynamics = self._moving()
        gravity_world = np.array([0.0, 0.0, 9.80665])
        dynamics.model.opt.gravity[:] = gravity_world
        linear0, _, _, _ = _momenta_and_energy(dynamics)
        for _ in range(40):
            dynamics.step(5e-4)
        linear1, _, _, _ = _momenta_and_energy(dynamics)
        mass = float(
            dynamics.model.body_subtreemass[dynamics.model.body("airframe").id]
        )
        np.testing.assert_allclose(
            linear1 - linear0,
            mass * gravity_world * 0.02,
            rtol=0.0,
            atol=1e-7 * mass * 9.80665 * 0.02,
        )
        # The copy's gravity, not the RobotDescription's.
        np.testing.assert_array_equal(self.robot.model.opt.gravity, np.zeros(3))

    def test_body_wrenches_turn_with_their_bodies(self) -> None:
        """Test that a wrench held in a body's own axes is applied at every evaluation
        in world axes by the body's current orientation, and pushes the robot's momentum
        along it."""
        dynamics = self._moving()
        force_body = np.array([0.3, -0.1, 0.2])
        moment_body = np.array([0.01, 0.02, -0.03])
        dynamics.set_body_wrenches({"wing": (force_body, moment_body)})
        linear0, _, _, _ = _momenta_and_energy(dynamics)
        h = 1e-5
        dynamics.step(h)
        wing = dynamics.model.body("wing").id
        orientation = dynamics.data.xmat[wing].reshape(3, 3)
        np.testing.assert_allclose(
            dynamics.data.xfrc_applied[wing],
            np.concatenate([orientation @ force_body, orientation @ moment_body]),
            atol=1e-15,
        )
        linear1, _, _, _ = _momenta_and_energy(dynamics)
        np.testing.assert_allclose(
            (linear1 - linear0) / h, orientation @ force_body, rtol=1e-3
        )

    def test_held_impulse_equals_momentum_change(self) -> None:
        """Test that with the base held still, the base doesn't move, and the holder's
        impulse equals the change of the robot's linear momentum and of its angular
        momentum about the base's origin."""
        dynamics = _robot_dynamics.RobotDynamics(self.robot)
        dynamics.set_state(dynamics.base_qpos, np.zeros(6), [0.2], [30.0])
        dynamics.set_drive_forces(np.array([0.05]))
        base_qpos0 = dynamics.base_qpos
        base = dynamics.model.body("airframe").id
        origin = dynamics.data.xpos[base].copy()
        orientation = dynamics.data.xmat[base].reshape(3, 3).copy()

        def momenta_about_origin() -> tuple[np.ndarray, np.ndarray]:
            linear, angular, center, _ = _momenta_and_energy(dynamics)
            return linear, angular + np.cross(center - origin, linear)

        linear0, angular0 = momenta_about_origin()
        impulse = np.zeros(6)
        h = 2.5e-4
        for _ in range(100):
            impulse += h * dynamics.step_held(h)
        linear1, angular1 = momenta_about_origin()
        np.testing.assert_array_equal(dynamics.base_qpos, base_qpos0)
        np.testing.assert_allclose(
            linear1 - linear0, impulse[:3], atol=1e-6 * np.abs(impulse[:3]).max()
        )
        np.testing.assert_allclose(
            angular1 - angular0,
            orientation @ impulse[3:],
            atol=1e-6 * np.abs(impulse[3:]).max(),
        )
        self.assertGreater(np.abs(impulse[:3]).max(), 1e-5)

    def test_save_and_restore(self) -> None:
        """Test that restoring a saved state and stepping again repeats the steps bit
        for bit."""
        dynamics = self._moving()
        dynamics.set_drive_forces(np.array([0.05]))
        saved = dynamics.save_state()
        for _ in range(10):
            dynamics.step(5e-4)
        first = dynamics.save_state()
        dynamics.restore_state(saved)
        for _ in range(10):
            dynamics.step(5e-4)
        np.testing.assert_array_equal(dynamics.save_state(), first)
        self.assertAlmostEqual(dynamics.time, 5e-3, places=15)

    def test_bad_inputs_raise(self) -> None:
        """Test that wrongly shaped inputs raise a ValueError."""
        dynamics = _robot_dynamics.RobotDynamics(self.robot)
        with self.assertRaises(ValueError):
            dynamics.set_state(np.zeros(6), np.zeros(6), [0.0], [0.0])
        with self.assertRaises(ValueError):
            dynamics.set_drive_forces(np.zeros(2))
        with self.assertRaises(ValueError):
            dynamics.set_body_wrenches({"wing": (np.zeros(2), np.zeros(3))})


def _load_robot(linkage_mass: float) -> robot_description.RobotDescription:
    """Loads the fixture robot (a rotor, a mirrored wing, and the wing masses) with the
    given mass for each of the linkage's bodies, in a folder removed afterward."""
    folder = Path(tempfile.mkdtemp())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return robot_description.RobotDescription(
                fixtures.write_robot_folder_fixture(
                    folder, with_rotor=True, with_wings=True, linkage_mass=linkage_mass
                )
            )
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _wing_flap_inertia(robot: robot_description.RobotDescription) -> float:
    """Returns the wings' inertia about their hinges, summed over each wing's bodies at
    the reference pose: a FlapDrive's wing flap inertia for this robot."""
    model = robot.model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)

    def subtree(body: int) -> list[int]:
        # A body and every body below it.
        children = [
            child
            for child in range(model.nbody)
            if child != body and model.body_parentid[child] == body
        ]
        return [body] + [b for child in children for b in subtree(child)]

    inertia = 0.0
    for joint_name in ("wing_hinge", "mirrored_wing_hinge"):
        joint = model.joint(joint_name).id
        for body in subtree(int(model.jnt_bodyid[joint])):
            # Each body's inertia about the hinge line (the hinge doesn't change it).
            inertia += robot_description._inertia_about_axis(
                model, data, body, data.xanchor[joint], data.xaxis[joint]
            )
    return inertia


def _fluid_torque_wrench(
    robot: robot_description.RobotDescription,
    joint_angle_rad: float,
    fluid_torque: float,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Returns the body wrench that puts a fluid torque on the wing about its hinge,
    positive raising the flap, as a FlapDrive's fluid torque: a pure moment on the wing
    body, in its own axes (the hinge is fixed in them)."""
    model = robot.model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    joints = robot.drives[0].joints
    joint = model.joint("wing_hinge").id
    body = int(model.jnt_bodyid[joint])
    index = list(joints.joint_names).index("wing_hinge")
    # Which way the hinge turns as the flap rises, near this joint angle.
    nudge = 1e-6
    rising = np.sign(
        (
            joints.joint_angles(joint_angle_rad + nudge)[index]
            - joints.joint_angles(joint_angle_rad)[index]
        )
        / (
            joints.flap_angle_rad(joint_angle_rad + nudge)
            - joints.flap_angle_rad(joint_angle_rad)
        )
    )
    # The hinge's axis in the wing body's axes (the transpose turns world axes into the
    # body's).
    hinge_axis_body = data.xmat[body].reshape(3, 3).T @ data.xaxis[joint]
    return {
        model.body(body).name: (np.zeros(3), fluid_torque * rising * hinge_axis_body)
    }


class TestRobotDynamicsAgainstFlapDrive(unittest.TestCase):
    """This class contains methods for testing that RobotDynamics, with its base held,
    is the same model as a FlapDrive's equation of motion and its inverse dynamics: the
    same CrankLinkage, the wings' inertia about their hinges as the FlapDrive's wing
    flap inertia, and the rotor's inertia as its actuator inertia.

    FlapDrive leaves out the linkage's own inertia, so the robot's linkage is made
    nearly massless, and the difference that remains is that inertia.
    """

    # The run: the gearbox crank's start, the length, and the step.
    START_JOINT_ANGLE_RAD = 0.3
    START_JOINT_RATE_RAD = 25.0
    DURATION_S = 0.05
    STEP_S = 1e-4
    SAMPLES = 50
    # The fluid torque on the wings about the flap axis, in N*m, positive raising the
    # flap.
    FLUID_TORQUE = -0.01

    # The motor torques, in N*m at the motor.
    @staticmethod
    def _constant_motor_torque(time: float) -> float:
        return 0.004

    @staticmethod
    def _varying_motor_torque(time: float) -> float:
        return float(0.004 + 0.002 * np.sin(2.0 * np.pi * 40.0 * time))

    def _difference(
        self, motor_torque: Any, linkage_mass: float, step_s: float
    ) -> float:
        """Runs both models from the same state under the same torques, and returns the
        largest difference between their motor angle histories, relative to the motor
        angle's range."""
        robot = _load_robot(linkage_mass)
        joints = robot.drives[0].joints
        gear_ratio = joints.linkage.gear_ratio
        # The MuJoCo joint angle turns CrankLinkage's crank angle by handedness times
        # the hinge's sign, and the motor angle is the gear ratio times the crank angle.
        direction = joints.handedness * joints.signs[0]

        # The FlapDrive on the same CrankLinkage (its actuator position is the motor
        # angle), with the rotor's inertia as the actuator's, integrated tightly.
        reference = flap_drive.FlapReference(
            [0.0, 1.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0], period=None
        )
        drive = flap_drive.FlapDrive(
            [0],
            joints.linkage,
            lambda inputs: motor_torque(inputs.time),
            fixtures.ROTOR_INERTIA,
            wing_flap_inertia=_wing_flap_inertia(robot),
            reference=reference,
            use_position_lookup=False,
        )

        def rates(time: float, state: np.ndarray) -> list[float]:
            inputs = drive.inverse_dynamics_controller(
                time, state[0], state[1], self.FLUID_TORQUE
            )
            accelerations = drive.single_wing_dynamics(inputs, self.FLUID_TORQUE)
            return [state[1], accelerations.actuator_acceleration]

        times = np.linspace(0.0, self.DURATION_S, self.SAMPLES + 1)
        start = [
            gear_ratio * joints.linkage_crank_angle_rad(self.START_JOINT_ANGLE_RAD),
            gear_ratio * direction * self.START_JOINT_RATE_RAD,
        ]
        flap_drive_angles = solve_ivp(
            rates,
            (0.0, self.DURATION_S),
            start,
            method="DOP853",
            rtol=1e-13,
            atol=1e-13,
            t_eval=times,
        ).y[0]

        # The robot, held, from the same state, with the fluid torque on the wing.
        dynamics = _robot_dynamics.RobotDynamics(robot)
        dynamics.set_state(
            dynamics.base_qpos,
            np.zeros(6),
            [self.START_JOINT_ANGLE_RAD],
            [self.START_JOINT_RATE_RAD],
        )
        dynamics.set_body_wrenches(
            _fluid_torque_wrench(robot, self.START_JOINT_ANGLE_RAD, self.FLUID_TORQUE)
        )
        steps = int(round(self.DURATION_S / step_s))
        steps_per_sample = steps // self.SAMPLES
        robot_angles = []
        for step in range(steps + 1):
            if step % steps_per_sample == 0:
                robot_angles.append(
                    gear_ratio
                    * joints.linkage_crank_angle_rad(
                        dynamics.gearbox_crank_joint_angles_rad[0]
                    )
                )
            if step == steps:
                break
            # The drive's force along the joint angle: the motor torque times the motor
            # angle's rate per joint angle, held over the step at its midpoint value.
            dynamics.set_drive_forces(
                [motor_torque(dynamics.time + step_s / 2.0) * gear_ratio * direction]
            )
            dynamics.step_held(step_s)
        difference = np.abs(np.array(robot_angles) - flap_drive_angles).max()
        return float(difference / np.ptp(flap_drive_angles))

    def _feedforward_difference(self, linkage_mass: float) -> float:
        """Along a reference motor trajectory with an uneven rate, returns the largest
        difference between the torque the held robot needs (held_drive_forces_for) and
        the FlapDrive's feedforward force, relative to the largest feedforward."""
        robot = _load_robot(linkage_mass)
        joints = robot.drives[0].joints
        gear_ratio = joints.linkage.gear_ratio
        direction = joints.handedness * joints.signs[0]
        # The reference: the motor angle theta(t) = theta0 + W t + A sin(w t), one flap
        # per 0.2 s at 5 Hz with a 8 rad ripple, sampled where the FlapReference's
        # linear interpolation is exact (its own table times).
        start = gear_ratio * joints.linkage_crank_angle_rad(0.2)
        mean_rate = gear_ratio * 2.0 * np.pi * 5.0
        ripple, frequency = 8.0, 2.0 * np.pi * 5.0
        times = np.linspace(0.0, 0.2, 41)
        positions = start + mean_rate * times + ripple * np.sin(frequency * times)
        velocities = mean_rate + ripple * frequency * np.cos(frequency * times)
        accelerations = -ripple * frequency**2 * np.sin(frequency * times)
        drive = flap_drive.FlapDrive(
            [0],
            joints.linkage,
            lambda inputs: 0.0,
            fixtures.ROTOR_INERTIA,
            wing_flap_inertia=_wing_flap_inertia(robot),
            reference=flap_drive.FlapReference(
                times, positions, velocities, accelerations, period=None
            ),
            use_position_lookup=False,
        )
        dynamics = _robot_dynamics.RobotDynamics(robot)
        reference_crank_rad = joints.reference_linkage_crank_angle_rad
        worst, largest = 0.0, 0.0
        for time, position, velocity, acceleration in zip(
            times, positions, velocities, accelerations
        ):
            # The robot on the reference: the motor angle over the gear ratio is the
            # crank angle, and the joint angle is its change from the reference pose,
            # turned by the direction (its own inverse, being plus or minus 1).
            joint_angle = direction * (position / gear_ratio - reference_crank_rad)
            dynamics.set_state(
                dynamics.base_qpos,
                np.zeros(6),
                [joint_angle],
                [direction * velocity / gear_ratio],
            )
            dynamics.set_body_wrenches(
                _fluid_torque_wrench(robot, joint_angle, self.FLUID_TORQUE)
            )
            # A drive force already set mustn't change the answer (the inverse dynamics
            # find the whole force the drive needs).
            dynamics.set_drive_forces([0.5])
            # The robot's force along the joint angle for the reference's acceleration,
            # turned into a motor torque.
            needed = dynamics.held_drive_forces_for(
                [direction * acceleration / gear_ratio]
            )[0] / (gear_ratio * direction)
            # The FlapDrive's feedforward at the same state (on the reference), with the
            # same fluid torque as its measurement.
            feedforward = drive.inverse_dynamics_controller(
                time, position, velocity, self.FLUID_TORQUE
            ).feedforward_force
            worst = max(worst, abs(needed - feedforward))
            largest = max(largest, abs(feedforward))
        return worst / largest

    def test_held_robot_is_the_flap_drive_model(self) -> None:
        """Test that under constant motor and fluid torques, the held robot with a
        nearly massless linkage follows the FlapDrive's motor angle to round off (the
        remaining 1e-10 is the linkage's 1e-9 kg), independent of the step."""
        for step_s in (self.STEP_S, self.STEP_S / 2.0):
            with self.subTest(step_s=step_s):
                self.assertLess(
                    self._difference(self._constant_motor_torque, 1e-9, step_s), 1e-9
                )

    def test_varying_torque_converges_at_second_order(self) -> None:
        """Test that under a varying motor torque, which the robot holds over each step
        at its midpoint, the difference is small and falls 4 times when the step
        halves."""
        coarse = self._difference(self._varying_motor_torque, 1e-9, self.STEP_S)
        fine = self._difference(self._varying_motor_torque, 1e-9, self.STEP_S / 2.0)
        self.assertLess(coarse, 1e-6)
        self.assertAlmostEqual(coarse / fine, 4.0, delta=0.4)

    def test_the_difference_is_the_linkage_inertia(self) -> None:
        """Test that with the linkage's real masses the difference is the linkage's own
        inertia, which FlapDrive leaves out: about 1e-3 at 0.01 kg, and in proportion to
        the linkage's mass."""
        heavy = self._difference(self._constant_motor_torque, 0.01, self.STEP_S)
        light = self._difference(self._constant_motor_torque, 0.001, self.STEP_S)
        self.assertGreater(heavy, 1e-4)
        self.assertAlmostEqual(heavy / light, 10.0, delta=0.5)

    def test_inverse_dynamics_match_the_flap_drive_feedforward(self) -> None:
        """Test that the torque the held robot needs to follow a reference
        (held_drive_forces_for) is the FlapDrive's feedforward force for it, to round
        off with a nearly massless linkage, and differs by the linkage's inertia with
        its real masses: so a controller's feedforward means the same in both paths."""
        self.assertLess(self._feedforward_difference(1e-9), 1e-8)
        self.assertGreater(self._feedforward_difference(0.01), 1e-3)


class TestRobotDynamicsLocked(unittest.TestCase):
    """This class contains methods for testing the locked mode against today's single
    body free flight (MuJoCoModel): with its drives locked the robot is one rigid
    body."""

    # A tumbling start (about every axis, so the rotation's terms that don't commute
    # matter), a velocity, gravity, and the run's length.
    BASE_POSITION = [0.1, -0.2, 0.3]
    BASE_QUAT_WXYZ = [0.9, 0.1, 0.3, -0.2]
    BASE_VELOCITY = [1.0, 0.5, -0.3]
    BASE_OMEGA_RAD = [3.0, -8.0, 5.0]
    GRAVITY = [0.0, 0.0, 9.80665]
    DURATION_S = 0.5

    robot: robot_description.RobotDescription

    @classmethod
    def setUpClass(cls) -> None:
        """Load the fixture robot once."""
        cls.robot = _load_robot(0.01)

    def _run(
        self, step_s: float
    ) -> tuple[_robot_dynamics.RobotDynamics, _mujoco_model.MuJoCoModel]:
        """Runs the locked robot and a MuJoCoModel of its rigid body side by side, from
        the same state, with the same gravity, and returns both at the end."""
        dynamics = _robot_dynamics.RobotDynamics(self.robot)
        dynamics.model.opt.gravity[:] = self.GRAVITY
        quat_wxyz = np.array(self.BASE_QUAT_WXYZ) / np.linalg.norm(self.BASE_QUAT_WXYZ)
        dynamics.set_state(
            np.concatenate([self.BASE_POSITION, quat_wxyz]),
            np.concatenate([self.BASE_VELOCITY, self.BASE_OMEGA_RAD]),
            [0.4],
            [0.0],
        )
        # The locked robot's rigid body: its mass, center of mass, and inertia about it,
        # in the base body's axes (MuJoCoModel's body axes).
        model, data = dynamics.model, dynamics.data
        base = model.body(self.robot.base_body).id
        mass, center, tensor_world = _rigid_body(model, data)
        R_pas_base_to_world = data.xmat[base].reshape(3, 3)
        transform = np.eye(4)
        transform[:3, :3] = R_pas_base_to_world
        # The center of mass's velocity: the base origin's plus omega x r, with omega
        # turned into world axes.
        omega_world = R_pas_base_to_world @ np.array(self.BASE_OMEGA_RAD)
        center_velocity = np.array(self.BASE_VELOCITY) + np.cross(
            omega_world, center - data.xpos[base]
        )
        single = _mujoco_model.MuJoCoModel(
            "robot",
            mass,
            np.rad2deg(self.BASE_OMEGA_RAD),
            transform,
            center_velocity,
            R_pas_base_to_world.T @ tensor_world @ R_pas_base_to_world,
            step_s,
            CgP1_E_Eo=center,
        )
        # MuJoCoModel's gravity is off (free flight applies it as a load), so apply the
        # weight as a constant force at its center of mass.
        single.apply_loads(mass * np.array(self.GRAVITY), np.zeros(3))
        for _ in range(int(round(self.DURATION_S / step_s))):
            dynamics.step_locked(step_s)
            single.step()
        return dynamics, single

    def test_locked_robot_flies_as_its_rigid_body(self) -> None:
        """Test that the locked robot's center of mass follows MuJoCoModel's to fourth
        order and its angular velocity to round off, so the engine's free joint, its
        mass properties, and its gravity agree with today's single body free flight."""
        step_s = 1e-3
        dynamics, single = self._run(step_s)
        _, center, _ = _rigid_body(dynamics.model, dynamics.data)
        state = single.get_state()
        np.testing.assert_allclose(center, state["position_E_Eo"], atol=1e-10)
        np.testing.assert_allclose(
            dynamics.base_qvel[3:], np.deg2rad(state["omegas_BP1__E"]), atol=1e-12
        )
        # The drives stayed locked.
        np.testing.assert_array_equal(dynamics.gearbox_crank_joint_rates_rad, [0.0])

    def test_orientation_differs_by_mujoco_rk4s_second_order(self) -> None:
        """Test that the orientations agree, with a difference that falls 4 times per
        halving of the step: MuJoCo's own RK4 (MuJoCoModel's) advances a free joint's
        orientation by the stages' mean angular velocity, which is second order for a
        tumbling body, while the engine's is fourth order (see
        test_fourth_order_convergence)."""
        differences = []
        for step_s in (1e-3, 5e-4):
            dynamics, single = self._run(step_s)
            base = dynamics.model.body(self.robot.base_body).id
            differences.append(
                np.abs(
                    dynamics.data.xmat[base].reshape(3, 3)
                    - single.get_state()["R_pas_E_to_BP1"].T
                ).max()
            )
        self.assertLess(differences[0], 1e-5)
        self.assertAlmostEqual(differences[0] / differences[1], 4.0, delta=0.4)

    def test_locked_needs_the_drives_still(self) -> None:
        """Test that step_locked raises a ValueError while a drive is turning."""
        dynamics = _robot_dynamics.RobotDynamics(self.robot)
        dynamics.set_state(dynamics.base_qpos, np.zeros(6), [0.0], [1.0])
        with self.assertRaises(ValueError):
            dynamics.step_locked(1e-3)


def _rigid_body(
    model: mujoco.MjModel, data: mujoco.MjData
) -> tuple[float, np.ndarray, np.ndarray]:
    """Returns the whole model's mass, center of mass (in world axes, relative to the
    world origin), and inertia tensor about its center of mass (in world axes), summed
    by hand from each body's."""
    masses = model.body_mass[1:]
    mass = float(masses.sum())
    center = (masses[:, None] * data.xipos[1:]).sum(axis=0) / mass
    tensor = np.zeros((3, 3))
    for body in range(1, model.nbody):
        # Each body's tensor about its own center of mass turned into world axes, plus
        # its parallel axis term about the whole model's center of mass.
        axes = data.ximat[body].reshape(3, 3)
        offset = data.xipos[body] - center
        tensor += axes @ np.diag(model.body_inertia[body]) @ axes.T
        tensor += model.body_mass[body] * (
            (offset @ offset) * np.eye(3) - np.outer(offset, offset)
        )
    return mass, np.asarray(center, dtype=float), tensor


class TestRobotDynamicsJoints(unittest.TestCase):
    """This class contains methods for testing which robots RobotDynamics accepts."""

    def test_unwelded_joint_raises(self) -> None:
        """Test that a joint that is neither the base's nor a drive's (the fixture's
        tail hinge, left unwelded) raises a ValueError naming it."""
        folder = Path(tempfile.mkdtemp())
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                robot = robot_description.RobotDescription(
                    fixtures.write_robot_folder_fixture(
                        folder, overlay_changes={"welded_joints": []}
                    )
                )
            with self.assertRaisesRegex(ValueError, "tail_hinge"):
                _robot_dynamics.RobotDynamics(robot)
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def test_without_rotor_drives_the_gearbox_crank(self) -> None:
        """Test that a drive without a rotor block takes its force on the gearbox crank
        hinge, with the same work."""
        folder = Path(tempfile.mkdtemp())
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                robot = robot_description.RobotDescription(
                    fixtures.write_robot_folder_fixture(folder)
                )
            self.assertIsNone(robot.drives[0].rotor_joint)
            dynamics = _robot_dynamics.RobotDynamics(robot)
            dynamics.set_state(dynamics.base_qpos, np.zeros(6), [0.2], [5.0])
            dynamics.set_drive_forces(np.array([0.01]))
            dynamics.step(1e-4)
            crank_dof = robot.drives[0].joints.dof_indices[0]
            self.assertEqual(dynamics.data.qfrc_applied[crank_dof], 0.01)
            self.assertEqual(
                np.count_nonzero(dynamics.data.qfrc_applied), 1, "only the crank"
            )
        finally:
            shutil.rmtree(folder, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
