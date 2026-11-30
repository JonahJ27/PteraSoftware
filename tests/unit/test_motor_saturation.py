"""This module contains classes to test MotorSaturationControllers."""

import unittest
from typing import Any

import numpy as np

import pterasoftware as ps
from pterasoftware import motor_saturation

# These are the MAD M13 EEE KV90 (motor 9) lines at 48 V, built the same way as in the
# blade element theory motor limit simulation.
_MEASURED_TORQUES = np.array([0.0, 8.85]) / 48.0
_SPEED_TORQUE = np.polyfit(
    np.array([4300.0, 3424.0]) / 48.0 / 60.0 * 2.0 * np.pi, _MEASURED_TORQUES, 1
)
_SPEED_TORQUE[1] *= 48.0
_TORQUE_CURRENT = np.polyfit(np.array([4.8, 88.0]) / 48.0, _MEASURED_TORQUES, 1)


def _make_controller(**overrides: Any) -> ps.motor_saturation.MotorSaturationController:
    """Builds the motor 9 controller with an ODrive Pro and a 15:1, 225 N*m gearbox.

    :param overrides: The constructor arguments to replace.
    :return: The MotorSaturationController.
    """
    arguments: dict[str, Any] = {
        "speed_torque_coefficients": _SPEED_TORQUE,
        "torque_current_coefficients": _TORQUE_CURRENT,
        "motor_continuous_torque": 8.8,
        "motor_peak_duration": 0.5,
        "esc_peak_current": 150.0,
        "esc_continuous_current": 100.0,
        "esc_peak_duration": 0.1,
        "gearbox_max_torque": 225.0,
        "gear_ratio": 15.0,
        "esc_max_brake_current": 1000.0,
    }
    arguments.update(overrides)
    return ps.motor_saturation.MotorSaturationController(**arguments)


class TestMotorSaturationController(unittest.TestCase):
    """This is a class with functions to test MotorSaturationControllers."""

    def setUp(self) -> None:
        """Set up a fresh motor 9 controller."""
        self.controller = _make_controller()

    def test_static_limits(self) -> None:
        """Test the limits against the values in the motor limit simulation's notes."""
        no_load_speed = -_SPEED_TORQUE[1] / _SPEED_TORQUE[0]
        self.assertAlmostEqual(no_load_speed, 450.29, places=1)
        self.assertAlmostEqual(self.controller.max_torque_from_speed(0.0), 43.44, 1)
        self.assertEqual(self.controller.max_torque_from_speed(500.0), 0.0)
        self.assertAlmostEqual(self.controller.torque_at_current(30.0), 3.18, places=2)
        self.assertAlmostEqual(self.controller.max_brake_torque(), 106.36, places=1)
        self.assertEqual(self.controller.gearbox_torque_limit(), 15.0)

    def test_no_brake_limit_by_default(self) -> None:
        """Test that the brake current is unlimited unless one is given."""
        controller = _make_controller(esc_max_brake_current=np.inf)
        self.assertEqual(controller.max_brake_torque(), np.inf)

    def test_torque_speed_curve_limits_only_driving(self) -> None:
        """Test that driving above the no-load speed is cut to 0.0 and braking is
        not."""
        driving, info = self.controller.clip_torque(5.0, 500.0, 0.0)
        self.assertEqual(driving, 0.0)
        self.assertIn("motor_torque_speed_curve", info.saturation_active)
        braking, info = self.controller.clip_torque(-5.0, 500.0, 0.0)
        self.assertEqual(braking, -5.0)
        self.assertEqual(info.saturation_active, ())

    def test_brake_current_limits_braking(self) -> None:
        """Test that a braking torque is capped by the brake current."""
        controller = _make_controller(esc_max_brake_current=30.0)
        torque, info = controller.clip_torque(-14.0, 100.0, 0.0)
        self.assertAlmostEqual(torque, -controller.torque_at_current(30.0))
        self.assertIn("max_brake_current", info.saturation_active)

    def test_gearbox_limit(self) -> None:
        """Test that a command above the gearbox's limit at the motor is clipped."""
        torque, info = self.controller.clip_torque(40.0, 0.0, 0.0)
        self.assertEqual(torque, 15.0)
        self.assertEqual(info.saturation_active, ("gearbox_max_torque",))

    def test_controller_lock_windows(self) -> None:
        """Test the controller's lock windows under a constant 14 N*m demand, which the
        motor limit simulation's notes give as 0.1001-0.1501 s, 0.2003-0.2502 s,
        0.3003-0.3503 s, and 0.4004-0.4504 s."""
        times = np.arange(0.0, 0.46, 1e-4)
        locked = np.array(
            [self.controller.clip_torque(14.0, 10.0, t)[1].esc_locked for t in times]
        )
        edges = times[np.flatnonzero(np.diff(locked.astype(int))) + 1]
        expected = [0.1001, 0.1501, 0.2003, 0.2502, 0.3003, 0.3503, 0.4004, 0.4504]
        np.testing.assert_allclose(edges, expected, atol=2e-4)

    def test_locked_controller_holds_continuous_current(self) -> None:
        """Test that a locked controller applies only its continuous current's
        torque."""
        torque = 0.0
        for time in np.arange(0.0, 0.12, 1e-4):
            torque, info = self.controller.clip_torque(14.0, 10.0, time)
        self.assertTrue(info.esc_locked)
        self.assertAlmostEqual(torque, self.controller.torque_at_current(100.0))

    def test_controller_limit_names(self) -> None:
        """Test that the controller's limit is reported as its peak current while it is
        unlocked and as its continuous current while it is locked."""
        controller = _make_controller(gearbox_max_torque=1000.0)
        _, info = controller.clip_torque(20.0, 10.0, 0.0)
        self.assertEqual(info.saturation_active, ("esc_peak_current",))
        self.assertAlmostEqual(info.limits[0], controller.torque_at_current(150.0))
        for time in np.arange(0.0, 0.12, 1e-4):
            _, info = controller.clip_torque(20.0, 10.0, time)
        self.assertTrue(info.esc_locked)
        self.assertEqual(info.saturation_active, ("esc_continuous_current",))
        self.assertAlmostEqual(info.limits[0], controller.torque_at_current(100.0))

    def test_motor_peak_runs_out(self) -> None:
        """Test that the motor is held to its continuous torque after its peak
        allowance, with a demand that the controller can sustain indefinitely."""
        torque = 0.0
        for time in np.arange(0.0, 0.52, 1e-3):
            torque, info = self.controller.clip_torque(10.0, 10.0, time)
        self.assertTrue(info.motor_locked)
        self.assertAlmostEqual(torque, 8.8)

    def test_below_continuous_never_locks(self) -> None:
        """Test that a demand below every continuous limit never uses the allowance."""
        for time in np.arange(0.0, 1.0, 1e-3):
            torque, info = self.controller.clip_torque(5.0, 10.0, time)
            self.assertEqual(torque, 5.0)
        self.assertFalse(info.motor_locked or info.esc_locked)
        self.assertEqual(info.esc_peak_time_elapsed, 0.0)

    def test_repeated_and_earlier_calls_change_nothing(self) -> None:
        """Test that the allowances depend on time stamps, not on how often or in what
        order they are evaluated."""
        once = []
        for time in np.arange(0.0, 0.3, 1e-3):
            once.append(self.controller.clip_torque(14.0, 10.0, time)[0])
        repeated_controller = _make_controller()
        repeated = []
        for time in np.arange(0.0, 0.3, 1e-3):
            for _ in range(7):
                torque = repeated_controller.clip_torque(14.0, 10.0, time)[0]
            repeated_controller.clip_torque(14.0, 10.0, max(0.0, time - 5e-4))
            repeated.append(torque)
        np.testing.assert_allclose(once, repeated)

    def test_reset_state(self) -> None:
        """Test that resetting empties the allowances and forgets the last call."""
        for time in np.arange(0.0, 0.12, 1e-4):
            self.controller.clip_torque(14.0, 10.0, time)
        self.controller.reset_state()
        self.assertIsNone(self.controller.last_info)
        _, info = self.controller.clip_torque(14.0, 10.0, 0.0)
        self.assertFalse(info.esc_locked)
        self.assertEqual(info.esc_peak_time_elapsed, 0.0)

    def test_restore_state_repeats_the_same_calls_bit_for_bit(self) -> None:
        """Test that restoring a saved state and repeating the same calls gives bit for
        bit the same torques and SaturationInfos, across the controller's lock."""
        for time in np.arange(0.0, 0.05, 1e-3):
            self.controller.clip_torque(14.0, 10.0, time)
        saved = self.controller.save_state()
        times = np.arange(0.05, 0.2, 1e-3)
        first = [self.controller.clip_torque(14.0, 10.0, time) for time in times]
        self.assertTrue(any(info.esc_locked for _, info in first))
        self.controller.restore_state(saved)
        second = [self.controller.clip_torque(14.0, 10.0, time) for time in times]
        for (torque_a, info_a), (torque_b, info_b) in zip(first, second):
            _assert_same_float(self, torque_b, torque_a)
            self.assertEqual(info_b, info_a)

    def test_restore_state_goes_back_in_time(self) -> None:
        """Test that a restored controller evaluates an earlier time as it did then,
        where without the restore it would treat it as the latest time seen."""
        before_lock = self.controller.clip_torque(14.0, 10.0, 0.0)
        saved = self.controller.save_state()
        for time in np.arange(0.0, 0.12, 1e-4):
            self.controller.clip_torque(14.0, 10.0, time)
        late = self.controller.clip_torque(14.0, 10.0, 0.0)
        self.assertTrue(late[1].esc_locked)
        self.controller.restore_state(saved)
        again = self.controller.clip_torque(14.0, 10.0, 0.0)
        self.assertFalse(again[1].esc_locked)
        self.assertEqual(again, before_lock)

    def test_saved_state_is_unchanged_by_later_calls(self) -> None:
        """Test that later calls don't change a saved state."""
        self.controller.clip_torque(14.0, 10.0, 0.0)
        saved = self.controller.save_state()
        copy_of_saved = tuple(saved)
        for time in np.arange(0.0, 0.12, 1e-4):
            self.controller.clip_torque(14.0, 10.0, time)
        self.assertEqual(tuple(saved), copy_of_saved)
        self.assertNotEqual(self.controller.save_state(), saved)

    def test_fresh_state_round_trips(self) -> None:
        """Test that a new controller's state (before any call) saves and restores."""
        saved = self.controller.save_state()
        self.assertIsNone(saved.motor_bucket[1])
        self.assertIsNone(saved.last_info)
        self.controller.clip_torque(14.0, 10.0, 0.3)
        self.controller.restore_state(saved)
        self.assertEqual(self.controller.save_state(), saved)
        self.assertEqual(
            self.controller.clip_torque(14.0, 10.0, 0.0),
            _make_controller().clip_torque(14.0, 10.0, 0.0),
        )

    def test_restore_state_rejects_other_types(self) -> None:
        """Test that restore_state accepts only a MotorSaturationState."""
        for bad in (None, (), tuple(self.controller.save_state())):
            with self.assertRaises(TypeError):
                self.controller.restore_state(bad)  # type: ignore[arg-type]

    def test_satisfies_actuator_state_holder(self) -> None:
        """Test that the controller conforms to the FlapDrive's ActuatorStateHolder
        interface."""
        self.assertIsInstance(self.controller, ps.flap_drive.ActuatorStateHolder)

    def test_max_torque_possible_and_continuous(self) -> None:
        """Test the combined limits."""
        self.assertAlmostEqual(
            self.controller.max_torque_possible(0.0, False, False), 15.0
        )
        self.assertAlmostEqual(
            self.controller.max_torque_possible(0.0, True, False), 8.8
        )
        self.assertAlmostEqual(self.controller.max_torque_continuous(0.0), 8.8)
        self.assertEqual(self.controller.max_torque_possible(460.0, False, False), 0.0)

    def test_validation(self) -> None:
        """Test that invalid parameters are rejected."""
        for name in (
            "motor_continuous_torque",
            "motor_peak_duration",
            "esc_peak_current",
            "esc_continuous_current",
            "esc_peak_duration",
            "gearbox_max_torque",
            "gear_ratio",
            "esc_max_brake_current",
        ):
            with self.assertRaises(ValueError):
                _make_controller(**{name: 0.0})
        for bad in ([], [[1.0]], [np.nan]):
            with self.assertRaises(ValueError):
                _make_controller(speed_torque_coefficients=bad)
        with self.assertRaises(ValueError):
            _make_controller(esc_max_brake_current=-np.inf)

    def test_slots(self) -> None:
        """Test that the class has no instance dict and rejects new attributes."""
        self.assertFalse(hasattr(self.controller, "__dict__"))
        with self.assertRaises(AttributeError):
            setattr(self.controller, "new_attribute", 1.0)


def _assert_same_float(
    test_case: unittest.TestCase, actual: float, expected: float
) -> None:
    """Asserts that two floats are bit for bit equal, or are both nan.

    :param test_case: The TestCase making the assertion.
    :param actual: The value to check.
    :param expected: The value it must equal.
    :return: None
    """
    if np.isnan(expected):
        test_case.assertTrue(np.isnan(actual))
        return
    test_case.assertEqual(
        np.float64(actual).tobytes(),
        np.float64(expected).tobytes(),
        f"{actual!r} != {expected!r}",
    )


class TestMotorSaturationControllerMatchesNpPolyval(unittest.TestCase):
    """This is a class with functions to test that _polyval and the limits found once in
    the initialization method give bit for bit the values of the np.polyval code they
    replace."""

    def test_polyval_matches_np_polyval(self) -> None:
        """Test _polyval against np.polyval for polynomials of several degrees, at
        random values, ints, signed zeros, huge values, and infinities."""
        rng = np.random.default_rng(0)
        values = np.concatenate(
            [
                rng.normal(scale=1000.0, size=2000),
                rng.normal(scale=1e-3, size=200),
                (0.0, -0.0, 1.0, -1.0, 1e300, -1e300, np.inf, -np.inf),
            ]
        )
        for degree in (0, 1, 2, 5):
            coefficients = rng.normal(scale=10.0, size=degree + 1)
            coefficient_values = tuple(float(value) for value in coefficients)
            for value in values:
                with self.subTest(degree=degree, value=value):
                    with np.errstate(all="ignore"):
                        expected = float(np.polyval(coefficients, value))
                    _assert_same_float(
                        self,
                        motor_saturation._polyval(coefficient_values, float(value)),
                        expected,
                    )

    def test_limits_match_np_polyval(self) -> None:
        """Test every limit against the np.polyval formula it replaces, with and without
        a brake current limit, at float and int velocities and currents."""
        rng = np.random.default_rng(1)
        velocities = list(rng.uniform(-600.0, 600.0, size=500)) + [0, 3, -450, 0.0]
        currents = list(rng.uniform(-200.0, 2000.0, size=200)) + [0, 30, 150]
        for brake in (1000.0, np.inf):
            controller = _make_controller(esc_max_brake_current=brake)
            speed = controller.speed_torque_coefficients
            current = controller.torque_current_coefficients
            for velocity in velocities:
                with self.subTest(brake=brake, velocity=velocity):
                    old_speed_limit = max(0.0, float(np.polyval(speed, abs(velocity))))
                    _assert_same_float(
                        self,
                        controller.max_torque_from_speed(velocity),
                        old_speed_limit,
                    )
                    for motor_locked in (False, True):
                        for esc_locked in (False, True):
                            esc_current = (
                                controller.esc_continuous_current
                                if esc_locked
                                else controller.esc_peak_current
                            )
                            _assert_same_float(
                                self,
                                controller.max_torque_possible(
                                    velocity, motor_locked, esc_locked
                                ),
                                min(
                                    old_speed_limit,
                                    (
                                        controller.motor_continuous_torque
                                        if motor_locked
                                        else float(np.inf)
                                    ),
                                    float(np.polyval(current, esc_current)),
                                    controller.gearbox_torque_limit(),
                                ),
                            )
                    _assert_same_float(
                        self,
                        controller.max_torque_continuous(velocity),
                        min(
                            old_speed_limit,
                            controller.motor_continuous_torque,
                            float(
                                np.polyval(current, controller.esc_continuous_current)
                            ),
                            controller.gearbox_torque_limit(),
                        ),
                    )
            for value in currents:
                with self.subTest(brake=brake, current=value):
                    _assert_same_float(
                        self,
                        controller.torque_at_current(value),
                        float(np.polyval(current, value)),
                    )
            expected_brake = (
                float(np.inf) if np.isinf(brake) else float(np.polyval(current, brake))
            )
            _assert_same_float(self, controller.max_brake_torque(), expected_brake)

    def test_rejects_invalid_values(self) -> None:
        """Test that torque_at_current and max_torque_from_speed raise a TypeError for a
        value that isn't an int or a float and a ValueError for nan, inf, or -inf, with
        the messages of _parameter_validation.number_in_range_return_float, and accept
        ints, bools, and np.float64s."""
        controller = _make_controller()
        for name, limit in (
            ("current", controller.torque_at_current),
            ("motor_velocity", controller.max_torque_from_speed),
        ):
            invalid_types: tuple[Any, ...] = (
                "1.5",
                None,
                [2.0],
                np.array([3.0]),
                np.bool_(True),
                2.0 + 0.0j,
                np.float32(3.5),
                np.int64(7),
            )
            for value in invalid_types:
                with self.subTest(name=name, value=repr(value)):
                    with self.assertRaisesRegex(
                        TypeError, f"^{name} must be an int or a float.$"
                    ):
                        limit(value)
            for value in (np.nan, np.inf, -np.inf):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(
                        ValueError, f"^{name} can't be nan, inf, or -inf.$"
                    ):
                        limit(value)
            for value in (0, True, np.float64(3.5), 10**20):
                with self.subTest(name=name, value=repr(value)):
                    self.assertIsInstance(limit(value), float)

    def test_clip_torque_applies_the_same_current_limits(self) -> None:
        """Test that clip_torque clips to bit for bit the np.polyval torques at the
        motor controller's peak current and at the brake current when they bind."""
        controller = _make_controller(gearbox_max_torque=1e6)
        current = controller.torque_current_coefficients
        torque, info = controller.clip_torque(1000.0, 0.0, 0.0)
        # The torque-speed curve cuts the command first, and the current limit last.
        self.assertEqual(info.saturation_active[-1], "esc_peak_current")
        _assert_same_float(
            self, torque, float(np.polyval(current, controller.esc_peak_current))
        )

        controller = _make_controller(gearbox_max_torque=1e6, esc_peak_current=2000.0)
        torque, info = controller.clip_torque(-1000.0, 1.0, 0.0)
        self.assertEqual(info.saturation_active, ("max_brake_current",))
        _assert_same_float(
            self,
            torque,
            -float(np.polyval(current, controller.esc_max_brake_current)),
        )


if __name__ == "__main__":
    unittest.main()
