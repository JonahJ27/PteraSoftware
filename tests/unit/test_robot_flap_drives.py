"""This module contains classes to test RobotFlapDrives."""

import shutil
import tempfile
import unittest
import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.integrate import solve_ivp

from pterasoftware import (
    _robot_dynamics,
    _robot_flap_drives,
    crank_linkage,
    flap_drive,
    motor_saturation,
)
from pterasoftware import operating_point as ps_operating_point
from pterasoftware import robot_description
from tests.unit.fixtures import robot_description_fixtures as fixtures
from tests.unit.fixtures import robot_flap_drives_fixtures as sided_fixtures

# The run: a motor turning at about 5 flaps a second, the MuJoCo step, and its length.
FLAP_FREQUENCY_HZ = 5.0
STEP_S = 1e-4
DURATION_S = 0.04
# The fluid torque on the wings about the flap axis (N*m, positive raising the flap).
FLUID_TORQUE = -0.01
# The controller's feedback gains, on the motor angle and rate.
POSITION_GAIN = 2e-3
RATE_GAIN = 2e-5


def _load_robot(linkage_mass: float) -> robot_description.RobotDescription:
    """Loads the fixture robot (a rotor, a mirrored wing, and the wing masses) with the
    given mass for each of the linkage's bodies."""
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


def _reference(
    robot: robot_description.RobotDescription,
) -> flap_drive.FlapReference:
    """Returns a reference that turns the motor at a steady FLAP_FREQUENCY_HZ flaps per
    second from the CAD pose's motor angle."""
    linkage = robot.drives[0].joints.linkage
    gear_ratio = linkage.gear_ratio
    start = gear_ratio * robot.drives[0].joints.linkage_crank_angle_rad(0.0)
    rate = gear_ratio * 2.0 * np.pi * FLAP_FREQUENCY_HZ
    times = np.linspace(0.0, 1.0, 11)
    return flap_drive.FlapReference(
        times,
        start + rate * times,
        np.full_like(times, rate),
        np.zeros_like(times),
        period=1.0 / FLAP_FREQUENCY_HZ,
    )


def _tracking_actuator(inputs: flap_drive.FlapDriveInputs) -> float:
    """A controller's actuator: its feedforward plus feedback on the motor angle and
    rate."""
    return float(
        inputs.feedforward_force
        + POSITION_GAIN * (inputs.desired_actuator_position - inputs.actuator_position)
        + RATE_GAIN * (inputs.desired_actuator_velocity - inputs.actuator_velocity)
    )


def _flap_drive(
    robot: robot_description.RobotDescription,
    actuator: Any = _tracking_actuator,
    holders: tuple[Any, ...] = (),
    **options: Any,
) -> flap_drive.FlapDrive:
    """Returns a FlapDrive on the robot's linkage, with the rotor's inertia, a little
    actuator damping, a motor spring, and a shoulder spring and damper, so every term of
    its equation of motion is used."""
    settings: dict[str, Any] = {
        "actuator_inertia": fixtures.ROTOR_INERTIA,
        "actuator_damping": 2e-7,
        "passive_actuator_force_function": lambda angle, rate: -1e-6 * np.sin(angle),
        "passive_wing_torque_function": lambda angle, rate: -0.02 * angle - 1e-4 * rate,
        "wing_flap_inertia": _robot_flap_drives._wing_flap_inertia(
            robot, robot.drives[0]
        ),
    }
    settings.update(options)
    return flap_drive.FlapDrive(
        [0],
        robot.drives[0].joints.linkage,
        actuator,
        settings.pop("actuator_inertia"),
        reference=_reference(robot),
        use_position_lookup=False,
        actuator_state_holders=holders,
        **settings,
    )


def _fluid_wrench(
    robot: robot_description.RobotDescription,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The body wrench that puts FLUID_TORQUE on the wing about its hinge, positive
    raising the flap (a pure moment in the wing body's axes)."""
    import mujoco

    model = robot.model
    data = mujoco.MjData(model)
    mujoco.mj_kinematics(model, data)
    joints = robot.drives[0].joints
    joint = model.joint("wing_hinge").id
    body = int(model.jnt_bodyid[joint])
    index = list(joints.joint_names).index("wing_hinge")
    # Which way the hinge turns as the flap rises (fixed for this linkage).
    rising = np.sign(
        (joints.joint_angles(1e-6)[index] - joints.joint_angles(0.0)[index])
        / (joints.flap_angle_rad(1e-6) - joints.flap_angle_rad(0.0))
    )
    hinge_axis_body = data.xmat[body].reshape(3, 3).T @ data.xaxis[joint]
    return {
        model.body(body).name: (np.zeros(3), FLUID_TORQUE * rising * hinge_axis_body)
    }


def _flap_drive_path(
    drive: flap_drive.FlapDrive, duration_s: float = DURATION_S
) -> np.ndarray:
    """Integrates a FlapDrive's own equation of motion (its controller, actuator, and
    single_wing_dynamics) from its reference's start, under FLUID_TORQUE, and returns
    its motor angle at every MuJoCo step's end."""

    def rates(time: float, state: np.ndarray) -> list[float]:
        inputs = drive.inverse_dynamics_controller(
            time, state[0], state[1], FLUID_TORQUE
        )
        return [
            state[1],
            drive.single_wing_dynamics(inputs, FLUID_TORQUE).actuator_acceleration,
        ]

    position, velocity, _ = drive.reference.evaluate(0.0)
    times = np.linspace(0.0, duration_s, int(round(duration_s / STEP_S)) + 1)
    return np.asarray(
        solve_ivp(
            rates,
            (0.0, duration_s),
            [position, velocity],
            method="DOP853",
            rtol=1e-13,
            atol=1e-13,
            t_eval=times,
        ).y[0],
        dtype=float,
    )


def _robot_path(
    robot: robot_description.RobotDescription,
    drive: flap_drive.FlapDrive,
    control_period_s: float | None = None,
    duration_s: float = DURATION_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Runs the held robot with the FlapDrive's controller and actuator from its
    reference's start, under FLUID_TORQUE (a body wrench, and the controller's
    measurement), and returns its motor angle and actuator force at every MuJoCo step's
    end."""
    dynamics = _robot_dynamics.RobotDynamics(robot)
    drives = _robot_flap_drives.RobotFlapDrives(dynamics, [drive], control_period_s)
    drives.start()
    dynamics.set_body_wrenches(_fluid_wrench(robot))
    drives.set_measured_fluid_torques([FLUID_TORQUE])
    angles, forces = [drives.motor_state(0)[0]], [np.nan]
    for _ in range(int(round(duration_s / STEP_S))):
        drives.step(STEP_S, mode="held")
        angles.append(drives.motor_state(0)[0])
        forces.append(float(drives.last_actuator_forces[0]))
    return np.array(angles), np.array(forces)


class TestRobotFlapDrives(unittest.TestCase):
    """This class contains methods for testing RobotFlapDrives against a FlapDrive's own
    equation of motion, and its conversion, start, timing, and state."""

    light: robot_description.RobotDescription

    @classmethod
    def setUpClass(cls) -> None:
        """Load the fixture robot with a nearly massless linkage (as FlapDrive models
        it)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cls.light = _load_robot(1e-9)

    def test_continuous_control_matches_the_flap_drive(self) -> None:
        """Test that the held robot running a FlapDrive's controller and actuator
        continuously (with feedback, damping, a motor spring, a shoulder spring, and a
        fluid torque) follows the FlapDrive's own motor angle to round off."""
        drive = _flap_drive(self.light)
        expected = _flap_drive_path(drive)
        angles, _ = _robot_path(self.light, drive)
        difference = np.abs(angles - expected).max() / np.ptp(expected)
        self.assertLess(difference, 1e-8)

    def test_matches_through_the_turnarounds(self) -> None:
        """Test that over a whole flap, through both turnarounds (where the flap
        Jacobian J, the flap angle's rate per motor angle, passes through zero, so the
        wings' reflected inertia J^2 I_w vanishes for an instant), the held robot still
        follows the FlapDrive's own motor angle to round off: the wings' reflected
        inertia is carried right across them, with nothing singular."""
        drive = _flap_drive(self.light)
        one_flap_s = 1.0 / FLAP_FREQUENCY_HZ
        expected = _flap_drive_path(drive, one_flap_s)
        angles, _ = _robot_path(self.light, drive, duration_s=one_flap_s)
        # Both turnarounds were passed: J changes sign twice.
        linkage = self.light.drives[0].joints.linkage
        jacobians = np.array([linkage.evaluate_jacobian(angle) for angle in expected])
        self.assertGreaterEqual(
            int(np.sum(np.sign(jacobians[1:]) != np.sign(jacobians[:-1]))), 2
        )
        self.assertLess(np.abs(angles - expected).max() / np.ptp(expected), 1e-8)

    def test_held_control_holds_and_converges(self) -> None:
        """Test that with a control period, the actuator force holds between updates (4
        MuJoCo steps here) and changes at them, and that the run approaches the
        continuous one as the period shrinks."""
        drive = _flap_drive(self.light)
        continuous, _ = _robot_path(self.light, drive)
        angles, forces = _robot_path(self.light, drive, control_period_s=4 * STEP_S)
        # The force at each step's end is the one set at the last update: equal within
        # each group of 4 steps, different between groups.
        groups = forces[1:].reshape(-1, 4)
        np.testing.assert_array_equal(groups, groups[:, :1] * np.ones((1, 4)))
        self.assertTrue(np.all(np.diff(groups[:, 0]) != 0.0))
        coarse = np.abs(angles - continuous).max()
        finer, _ = _robot_path(self.light, drive, control_period_s=2 * STEP_S)
        fine = np.abs(finer - continuous).max()
        self.assertGreater(coarse / fine, 1.5)

    def test_conversion_round_trip_and_start_keep_the_turn_count(self) -> None:
        """Test that the motor angle and the joint angle convert both ways exactly, over
        several motor turns, and that start puts the robot at the FlapDrive's initial
        motor angle three crank turns on, not wrapped back."""
        dynamics = _robot_dynamics.RobotDynamics(self.light)
        drives = _robot_flap_drives.RobotFlapDrives(dynamics, [_flap_drive(self.light)])
        gear_ratio = self.light.drives[0].joints.linkage.gear_ratio
        for motor_angle in (-300.0, 0.0, 17.5, 450.0):
            joint_angle, joint_rate = drives.joint_state(0, motor_angle, 600.0)
            dynamics.set_state(
                dynamics.base_qpos, np.zeros(6), [joint_angle], [joint_rate]
            )
            np.testing.assert_allclose(
                drives.motor_state(0), (motor_angle, 600.0), rtol=0.0, atol=1e-10
            )
        reference_start = _reference(self.light).evaluate(0.0)[0]
        turned = reference_start + 3 * 2.0 * np.pi * gear_ratio
        drives = _robot_flap_drives.RobotFlapDrives(
            dynamics, [_flap_drive(self.light, initial_actuator_position=turned)]
        )
        drives.start()
        self.assertAlmostEqual(drives.motor_state(0)[0], turned, places=9)

    def test_positive_actuator_force_raises_the_motor_angle(self) -> None:
        """Test that a positive actuator force from rest turns the motor's angle up."""
        dynamics = _robot_dynamics.RobotDynamics(self.light)
        drives = _robot_flap_drives.RobotFlapDrives(
            dynamics,
            [
                _flap_drive(
                    self.light,
                    actuator=lambda inputs: 0.002,
                    initial_actuator_velocity=0.0,
                    actuator_damping=0.0,
                    passive_actuator_force_function=None,
                    passive_wing_torque_function=None,
                )
            ],
        )
        drives.start()
        start = drives.motor_state(0)[0]
        for _ in range(50):
            drives.step(STEP_S, mode="held")
        self.assertGreater(drives.motor_state(0)[0], start)
        self.assertGreater(drives.motor_state(0)[1], 0.0)

    def test_save_and_restore_repeat_the_steps(self) -> None:
        """Test that restoring a saved state, with an actuator state holder, repeats the
        steps after it bit for bit."""

        class _Counter:
            # An actuator state holder: a count the actuator advances.
            def __init__(self) -> None:
                self.count = 0

            def save_state(self) -> int:
                return self.count

            def restore_state(self, state: int) -> None:
                self.count = state

        counter = _Counter()

        def counting_actuator(inputs: flap_drive.FlapDriveInputs) -> float:
            counter.count += 1
            return _tracking_actuator(inputs) * (1.0 + 1e-6 * (counter.count % 7))

        dynamics = _robot_dynamics.RobotDynamics(self.light)
        drives = _robot_flap_drives.RobotFlapDrives(
            dynamics, [_flap_drive(self.light, counting_actuator, holders=(counter,))]
        )
        drives.start()
        for _ in range(10):
            drives.step(STEP_S)
        state = drives.save_state()
        count = counter.count
        first = []
        for _ in range(5):
            drives.step(STEP_S)
            first.append(drives.motor_state(0))
        drives.restore_state(state)
        self.assertEqual(counter.count, count)
        second = []
        for _ in range(5):
            drives.step(STEP_S)
            second.append(drives.motor_state(0))
        np.testing.assert_array_equal(np.array(first), np.array(second))

    def test_samples_are_the_flap_drives_terms(self) -> None:
        """Test that the samples give the motor and flap states through the linkage:

        the flap angle at the motor angle, and its rate the Jacobian times the motor's
        rate.
        """
        dynamics = _robot_dynamics.RobotDynamics(self.light)
        drives = _robot_flap_drives.RobotFlapDrives(dynamics, [_flap_drive(self.light)])
        drives.start()
        for _ in range(20):
            drives.step(STEP_S, mode="held")
        samples = drives.samples()
        joints = self.light.drives[0].joints
        self.assertAlmostEqual(
            samples["flap_angle"][0],
            joints.flap_angle_rad(dynamics.gearbox_crank_joint_angles_rad[0]),
            places=12,
        )
        jacobian = joints.linkage.evaluate_jacobian(samples["motor_angle"][0])
        self.assertAlmostEqual(
            samples["flap_rate"][0], jacobian * samples["motor_rate"][0], places=12
        )

    def test_start_evaluates_the_controller(self) -> None:
        """Test that start runs the controller at the start, in both continuous and held
        control, so the start's actuator force is the controller's and the engine
        applied it (not a zero force from before the controller was attached)."""
        for period in (None, 4 * STEP_S):
            with self.subTest(control_period_s=period):
                dynamics = _robot_dynamics.RobotDynamics(self.light)
                drives = _robot_flap_drives.RobotFlapDrives(
                    dynamics, [_flap_drive(self.light)], period
                )
                drives.start()
                self.assertNotEqual(drives.last_actuator_forces[0], 0.0)
                np.testing.assert_allclose(
                    dynamics.applied_drive_forces,
                    drives.drive_forces(
                        dynamics.time,
                        dynamics.gearbox_crank_joint_angles_rad,
                        dynamics.gearbox_crank_joint_rates_rad,
                    ),
                    rtol=1e-14,
                )

    def test_aerodynamic_model_feeds_only_the_feedforward(self) -> None:
        """Test that a FlapDrive's own aerodynamic model (its feedforward_aerodynamic)
        runs on the robot path: it is called with the operating point that
        set_operating_points sets, its prediction changes the controller's feedforward,
        and it never changes the loads the robot feels (with an actuator that ignores
        the feedforward, the motion is the same whatever it predicts)."""
        operating_point = ps_operating_point.OperatingPoint(vCg__E=4.0, alpha=12.0)
        received: list[Any] = []

        def model(predicted_torque: float) -> Any:
            # A stand in aerodynamic model: records its inputs, predicts a constant.
            def predict(inputs: flap_drive.AerodynamicModelInputs) -> float:
                received.append(inputs)
                return predicted_torque

            return predict

        def feedforwards(predicted_torque: float) -> np.ndarray:
            # The feedforward force the controller computes at the start, with this
            # model's prediction.
            seen: list[float] = []

            def actuator(inputs: flap_drive.FlapDriveInputs) -> float:
                seen.append(inputs.feedforward_force)
                return 0.0

            drives = _robot_flap_drives.RobotFlapDrives(
                _robot_dynamics.RobotDynamics(self.light),
                [
                    _flap_drive(
                        self.light,
                        actuator=actuator,
                        feedforward_aerodynamic=model(predicted_torque),
                    )
                ],
            )
            drives.set_operating_points([operating_point])
            drives.start()
            return np.array(seen)

        # It's called, and gets the operating point.
        without = feedforwards(0.0)
        self.assertTrue(received)
        self.assertTrue(
            all(inputs.operating_point is operating_point for inputs in received)
        )
        # Its prediction moves the feedforward: by J times the predicted torque (the
        # feedforward cancels the predicted fluid torque, carried to the motor by J).
        received.clear()
        predicted = -0.02
        with_model = feedforwards(predicted)
        jacobian = received[-1].jacobian
        self.assertAlmostEqual(
            float(with_model[-1] - without[-1]), -jacobian * predicted, places=12
        )

        # With an actuator that ignores the feedforward, the robot's motion doesn't
        # depend on the prediction: the model never changes the real loads.
        def motion(predicted_torque: float) -> np.ndarray:
            drives = _robot_flap_drives.RobotFlapDrives(
                _robot_dynamics.RobotDynamics(self.light),
                [
                    _flap_drive(
                        self.light,
                        actuator=lambda inputs: 0.002,
                        feedforward_aerodynamic=model(predicted_torque),
                    )
                ],
            )
            drives.set_operating_points([operating_point])
            drives.start()
            angles = []
            for _ in range(20):
                drives.step(STEP_S, mode="held")
                angles.append(drives.motor_state(0)[0])
            return np.array(angles)

        np.testing.assert_array_equal(motion(0.0), motion(0.5))

    def test_checks_raise_and_warn(self) -> None:
        """Test that a wrong FlapDrive count, a transmission with other linkage
        parameters, a bad control period, and a bad mode raise a ValueError, and that an
        actuator_inertia unlike the rotor body's warns."""
        dynamics = _robot_dynamics.RobotDynamics(self.light)
        drive = _flap_drive(self.light)
        with self.assertRaises(ValueError):
            _robot_flap_drives.RobotFlapDrives(dynamics, [drive, drive])
        linkage = self.light.drives[0].joints.linkage
        other = crank_linkage.CrankLinkage(
            gearbox_to_shoulder_y=linkage.gearbox_to_shoulder_y,
            gearbox_to_shoulder_z=linkage.gearbox_to_shoulder_z,
            wing_crank_length=linkage.wing_crank_length,
            wing_crank_angle_offset_rad=linkage.wing_crank_angle_offset_rad,
            gearbox_crank_length=linkage.gearbox_crank_length,
            linkage_length=linkage.linkage_length * 1.01,
            gear_ratio=linkage.gear_ratio,
        )
        mismatched = flap_drive.FlapDrive(
            [0],
            other,
            _tracking_actuator,
            fixtures.ROTOR_INERTIA,
            wing_flap_inertia=1e-3,
            reference=_reference(self.light),
            use_position_lookup=False,
        )
        with self.assertRaisesRegex(ValueError, "linkage_length"):
            _robot_flap_drives.RobotFlapDrives(dynamics, [mismatched])
        for period in (0.0, -1e-3, True):
            with self.subTest(period=period):
                with self.assertRaises(ValueError):
                    _robot_flap_drives.RobotFlapDrives(dynamics, [drive], period)
        with self.assertWarnsRegex(UserWarning, "actuator_inertia"):
            _robot_flap_drives.RobotFlapDrives(
                dynamics, [_flap_drive(self.light, actuator_inertia=2e-6)]
            )
        drives = _robot_flap_drives.RobotFlapDrives(dynamics, [drive])
        with self.assertRaises(ValueError):
            drives.step(STEP_S, mode="sideways")
        with self.assertRaises(ValueError):
            drives.set_operating_points([])
        with self.assertRaises(TypeError):
            drives.set_operating_points(["fast"])  # type: ignore[list-item]


def _load_sided(sides: tuple[str, ...]) -> robot_description.RobotDescription:
    """Loads a robot with one drive per given side (sided fixture), its linkage nearly
    massless, in a folder removed afterward."""
    folder = Path(tempfile.mkdtemp())
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return robot_description.RobotDescription(
                sided_fixtures.write_sided_robot_folder_fixture(folder, sides)
            )
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _faav_saturation(gear_ratio: float) -> motor_saturation.MotorSaturationController:
    """Returns the FAAV powertrain's motor saturation (robots/faav's AT2303 file), built
    as the flap examples build it: the torque speed and torque current lines fit to the
    two measured points divided by the test voltage, the torque speed line's intercept
    scaled up to the supply voltage."""
    test_voltage, supply_voltage = 7.2, 16.0
    speeds = np.array([5870.0, 4908.0]) / test_voltage / 60.0 * 2.0 * np.pi
    torques = np.array([0.042, 0.05]) / test_voltage
    currents = np.array([7.06, 8.2]) / test_voltage
    speed_torque = np.polyfit(speeds, torques, 1)
    speed_torque[1] *= supply_voltage
    return motor_saturation.MotorSaturationController(
        speed_torque_coefficients=speed_torque,
        torque_current_coefficients=np.polyfit(currents, torques, 1),
        motor_continuous_torque=0.05938494167,
        motor_peak_duration=0.1,
        esc_peak_current=30.0,
        esc_continuous_current=15.0,
        esc_peak_duration=0.1,
        gearbox_max_torque=20.0,
        gear_ratio=gear_ratio,
        esc_max_brake_current=30.0,
    )


class _Case:
    """One drive's setup, built twice (once for each path) so stateful parts such as a
    saturation are fresh in each: its reference's flap frequency, its fluid torque (a
    constant, or a function of the Ptera step's index), and whether it saturates."""

    def __init__(
        self,
        robot: robot_description.RobotDescription,
        index: int,
        frequency_hz: float,
        saturating: bool = False,
    ) -> None:
        self.robot = robot
        self.index = index
        self.frequency_hz = frequency_hz
        self.saturating = saturating
        # Counts of the actuator's calls and of those it saturated, per build.
        self.calls: list[list[int]] = []

    def flap_drive(self, hold: list[float] | None = None) -> flap_drive.FlapDrive:
        """Builds this drive's FlapDrive: a steady reference turning the motor at the
        flap frequency from the CAD pose, feedback around the feedforward (the FAAV's
        gains with saturation, the gentler test gains without), the FAAV's damping, the
        rotor's inertia, and the robot's wings' inertia.

        With hold, the actuator returns hold[0] instead (the held force a control period
        sets).
        """
        drive = self.robot.drives[self.index]
        linkage = drive.joints.linkage
        gear_ratio = linkage.gear_ratio
        start = gear_ratio * drive.joints.linkage_crank_angle_rad(0.0)
        rate = gear_ratio * 2.0 * np.pi * self.frequency_hz
        times = np.linspace(0.0, 2.0, 21)
        reference = flap_drive.FlapReference(
            times,
            start + rate * times,
            np.full_like(times, rate),
            np.zeros_like(times),
            period=1.0 / self.frequency_hz,
        )
        saturation = _faav_saturation(gear_ratio) if self.saturating else None
        counts = [0, 0]
        self.calls.append(counts)
        gains = (1.0, 0.01) if self.saturating else (POSITION_GAIN, RATE_GAIN)

        def control_law(inputs: flap_drive.FlapDriveInputs) -> float:
            # The feedforward plus feedback, clipped by the saturation if any.
            desired = (
                inputs.feedforward_force
                + gains[0]
                * (inputs.desired_actuator_position - inputs.actuator_position)
                + gains[1]
                * (inputs.desired_actuator_velocity - inputs.actuator_velocity)
            )
            counts[0] += 1
            if saturation is None:
                return float(desired)
            applied, _ = saturation.clip_torque(
                desired, inputs.actuator_velocity, inputs.time
            )
            counts[1] += int(abs(applied - desired) > 1e-12)
            return float(applied)

        actuator: Any = control_law if hold is None else (lambda inputs: hold[0])
        drive_object = flap_drive.FlapDrive(
            [self.index],
            linkage,
            actuator,
            fixtures.ROTOR_INERTIA,
            actuator_damping=4e-6,
            wing_flap_inertia=_robot_flap_drives._wing_flap_inertia(self.robot, drive),
            reference=reference,
            use_position_lookup=False,
            actuator_state_holders=[saturation] if saturation is not None else [],
        )
        # The control law, kept for the held control path.
        drive_object_law = control_law
        self.law = drive_object_law
        return drive_object

    def fluid_wrench(self, torque: float) -> tuple[str, tuple[np.ndarray, np.ndarray]]:
        """This drive's wing body and the wrench that puts a fluid torque on it about
        its hinge, positive raising the flap."""
        import mujoco

        model = self.robot.model
        data = mujoco.MjData(model)
        mujoco.mj_kinematics(model, data)
        joints = self.robot.drives[self.index].joints
        names = list(joints.joint_names)
        joint = model.joint(names[3]).id
        body = int(model.jnt_bodyid[joint])
        rising = np.sign(
            (joints.joint_angles(1e-6)[3] - joints.joint_angles(0.0)[3])
            / (joints.flap_angle_rad(1e-6) - joints.flap_angle_rad(0.0))
        )
        axis_body = data.xmat[body].reshape(3, 3).T @ data.xaxis[joint]
        return model.body(body).name, (np.zeros(3), torque * rising * axis_body)


def _flap_drive_segments(
    drive: flap_drive.FlapDrive,
    segments: list[tuple[float, float, float]],
    hold: list[float] | None = None,
    law: Any = None,
    tick_times: set[float] | None = None,
    step_s: float = STEP_S,
) -> np.ndarray:
    """Integrates a FlapDrive's own equation of motion over consecutive segments (start,
    end, fluid torque), each with its fluid torque held, as
    FlapDrivenAeroelasticUnsteadyProblem integrates a Ptera step, tightly (DOP853, its
    step at most the MuJoCo step).

    With hold and law, the actuator's force is held: at each segment whose start is a
    control tick, hold[0] is set from the control law at the state there. Returns the
    motor angle at each segment's end.
    """
    position, velocity, _ = drive.reference.evaluate(segments[0][0])
    state = np.array([position, velocity], dtype=float)
    angles = []
    for start, end, torque in segments:
        if (
            hold is not None
            and tick_times is not None
            and round(start, 12) in tick_times
        ):
            inputs = drive.inverse_dynamics_controller(
                start, state[0], state[1], torque
            )
            hold[0] = float(law(inputs))

        def rates(time: float, y: np.ndarray, torque: float = torque) -> list[float]:
            inputs = drive.inverse_dynamics_controller(time, y[0], y[1], torque)
            return [
                y[1],
                drive.single_wing_dynamics(inputs, torque).actuator_acceleration,
            ]

        solution = solve_ivp(
            rates,
            (start, end),
            state,
            method="DOP853",
            rtol=1e-12,
            atol=1e-12,
            max_step=step_s,
        )
        state = solution.y[:, -1]
        angles.append(float(state[0]))
    return np.array(angles)


class TestRobotFlapDrivesAgainstFlapDriveCases(unittest.TestCase):
    """This class contains methods for testing RobotFlapDrives against a FlapDrive's own
    integration in the cases a single left side drive under a steady load doesn't cover:

    a right side drive (whose crank turns against its joint angle), two drives at once,
    a saturating motor, Ptera steps of varying length longer than the MuJoCo step with
    the fluid torque held over each, and a controller running at a period between the
    MuJoCo step and the Ptera step.
    """

    def _robot_run(
        self,
        cases: list[_Case],
        drives: list[flap_drive.FlapDrive],
        step_ends: Sequence[float],
        torques: Sequence[Sequence[float]],
        control_period_s: float | None = None,
    ) -> np.ndarray:
        """Runs the held robot with these drives over Ptera steps ending at step_ends,
        each split into equal MuJoCo steps of at most STEP_S, with each drive's fluid
        torque (a body wrench, and its controller's measurement) held over each Ptera
        step.

        Returns each drive's motor angle at each Ptera step's end, (steps, drives).
        """
        robot = cases[0].robot
        dynamics = _robot_dynamics.RobotDynamics(robot)
        runner = _robot_flap_drives.RobotFlapDrives(dynamics, drives, control_period_s)
        # The first Ptera step's fluid torques before start, since in held control start
        # makes the first control update, which reads the measured torques.
        runner.set_measured_fluid_torques(
            [torques[index][0] for index in range(len(cases))]
        )
        runner.start()
        angles = []
        start = 0.0
        for step, end in enumerate(step_ends):
            # This Ptera step's fluid torques: the wrenches and the measurements.
            step_torques = [torques[index][step] for index in range(len(cases))]
            dynamics.set_body_wrenches(
                dict(
                    case.fluid_wrench(torque)
                    for case, torque in zip(cases, step_torques)
                )
            )
            runner.set_measured_fluid_torques(step_torques)
            # The MuJoCo steps: equal, at most STEP_S, filling the Ptera step.
            count = int(np.ceil((end - start) / STEP_S - 1e-9))
            for _ in range(count):
                runner.step((end - start) / count, mode="held")
            angles.append([runner.motor_state(index)[0] for index in range(len(cases))])
            start = end
        return np.array(angles)

    @staticmethod
    def _relative(robot: np.ndarray, expected: np.ndarray) -> float:
        # The largest difference, relative to the motion's range.
        return float(np.abs(robot - expected).max() / np.ptp(expected))

    def test_right_side_drive_matches_its_flap_drive(self) -> None:
        """Test that a right side drive, whose crank turns against its MuJoCo joint
        angle (d = -1), follows its FlapDrive to round off over a whole flap, through
        both turnarounds."""
        robot = _load_sided(("right",))
        joints = robot.drives[0].joints
        self.assertEqual(joints.handedness * joints.signs[0], -1.0)
        case = _Case(robot, 0, FLAP_FREQUENCY_HZ)
        ends = list(np.arange(1, 2001) * STEP_S)
        torques = [[FLUID_TORQUE] * len(ends)]
        expected = _flap_drive_segments(
            case.flap_drive(), [(e - STEP_S, e, FLUID_TORQUE) for e in ends]
        )
        robot_angles = self._robot_run([case], [case.flap_drive()], ends, torques)
        self.assertLess(self._relative(robot_angles[:, 0], expected), 1e-8)

    def test_two_drives_each_match_their_own(self) -> None:
        """Test that a robot with a drive on each side, flapping at different rates
        under different fluid torques, has each drive follow its own FlapDrive to round
        off, and that with the base held one drive's actuator doesn't change the other
        drive's motion."""
        robot = _load_sided(("left", "right"))
        cases = [_Case(robot, 0, 5.0), _Case(robot, 1, 6.5)]
        ends = list(np.arange(1, 1001) * STEP_S)
        torques = [[-0.01] * len(ends), [0.004] * len(ends)]
        expected = [
            _flap_drive_segments(
                case.flap_drive(), [(e - STEP_S, e, torques[i][0]) for e in ends]
            )
            for i, case in enumerate(cases)
        ]
        robot_angles = self._robot_run(
            cases, [case.flap_drive() for case in cases], ends, torques
        )
        for index in range(2):
            with self.subTest(drive=index):
                self.assertLess(
                    self._relative(robot_angles[:, index], expected[index]), 1e-8
                )
        # The right drive's actuator replaced by a constant force: the left drive's
        # motion is unchanged to round off (with the base held the two sides share no
        # body, so their mass matrix block is exactly zero; only floating point
        # summation order differs, about 1e-16 of the motion).
        other = _Case(robot, 1, 6.5)
        other_drive = other.flap_drive(hold=[0.003])
        changed = self._robot_run(
            cases, [cases[0].flap_drive(), other_drive], ends, torques
        )
        self.assertLess(self._relative(changed[:, 0], robot_angles[:, 0]), 1e-14)

    def test_saturating_motor_matches(self) -> None:
        """Test that with the FAAV's motor saturation (its leaky buckets keep state by
        the times they're called, which differ between the two integrators), the robot
        still follows the FlapDrive closely while the motor saturates in a good share of
        the calls."""
        robot = _load_sided(("left",))
        case = _Case(robot, 0, 15.0, saturating=True)
        ends = list(np.arange(1, 3001) * STEP_S)
        torques = [[-0.2] * len(ends)]
        expected = _flap_drive_segments(
            case.flap_drive(), [(e - STEP_S, e, -0.2) for e in ends]
        )
        robot_angles = self._robot_run([case], [case.flap_drive()], ends, torques)
        calls, saturated = case.calls[-1]
        self.assertGreater(saturated / calls, 0.1)
        self.assertLess(self._relative(robot_angles[:, 0], expected), 1e-6)

    def test_variable_ptera_steps_with_held_fluid_torque(self) -> None:
        """Test that over Ptera steps of varying length (each several MuJoCo steps),
        with a fluid torque that changes each step and is held over it, the robot
        matches the FlapDrive integrated one Ptera step at a time with the same held
        torque (as FlapDrivenAeroelasticUnsteadyProblem integrates it), at every step's
        end."""
        robot = _load_sided(("left",))
        case = _Case(robot, 0, FLAP_FREQUENCY_HZ)
        generator = np.random.default_rng(4)
        lengths = generator.uniform(2e-3, 7.4e-3, 40)
        ends = list(np.cumsum(lengths))
        step_torques = [-0.01 + 0.005 * np.sin(1.7 * k) for k in range(len(ends))]
        starts = [0.0] + ends[:-1]
        expected = _flap_drive_segments(
            case.flap_drive(),
            [(s, e, t) for s, e, t in zip(starts, ends, step_torques)],
        )
        robot_angles = self._robot_run(
            [case], [case.flap_drive()], ends, [step_torques]
        )
        self.assertLess(self._relative(robot_angles[:, 0], expected), 1e-8)

    def test_control_period_between_mujoco_and_ptera_steps(self) -> None:
        """Test that with the controller at a period longer than the MuJoCo step but
        shorter than the Ptera step (its force held between updates, the fluid torque
        held over each Ptera step), the robot matches the FlapDrive integrated with the
        same holds at the same instants."""
        robot = _load_sided(("left",))
        case = _Case(robot, 0, FLAP_FREQUENCY_HZ)
        control_period = 3 * STEP_S
        # Ptera steps of 8 to 20 MuJoCo steps, so the control ticks fall at MuJoCo
        # steps' starts and inside the Ptera steps.
        generator = np.random.default_rng(9)
        counts = generator.integers(8, 21, 30)
        ends = list(np.cumsum(counts) * STEP_S)
        step_torques = [-0.01 + 0.005 * np.cos(1.3 * k) for k in range(len(ends))]
        # The FlapDrive side: segments between every Ptera step boundary and control
        # tick, the fluid torque its Ptera step's, the force set at each tick.
        boundaries = sorted(
            set(np.round(np.concatenate([[0.0], ends]), 12))
            | set(np.round(np.arange(0.0, ends[-1], control_period), 12))
        )
        ticks = set(np.round(np.arange(0.0, ends[-1], control_period), 12))
        segments = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            step = int(np.searchsorted(np.round(ends, 12), round(end, 12)))
            segments.append((start, end, step_torques[step]))
        hold = [0.0]
        drive = case.flap_drive(hold=hold)
        reference_drive = case.flap_drive()
        expected_all = _flap_drive_segments(
            drive, segments, hold=hold, law=case.law, tick_times=ticks
        )
        segment_ends = np.round([end for _, end, _ in segments], 12)
        expected = np.array(
            [
                expected_all[int(np.flatnonzero(segment_ends == round(e, 12))[0])]
                for e in ends
            ]
        )
        robot_angles = self._robot_run(
            [case], [reference_drive], ends, [step_torques], control_period
        )
        self.assertLess(self._relative(robot_angles[:, 0], expected), 1e-8)


if __name__ == "__main__":
    unittest.main()
