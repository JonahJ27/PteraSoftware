# Multibody Dynamics

This document describes how `FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem` (beta) moves a robot's multibody MuJoCo model and couples it to the UVLM: the equations of motion, where each load enters, what the motor and the airframe feel, how often each part is updated, and what is approximated. The frames and the robot model's conventions are in [MuJoCo Conventions](MUJOCO_CONVENTIONS.md), and the sub-iteration's mathematics in [Strong Coupling](STRONG_COUPLING.md).

The coupling today is option L of the robot model plan: each time step's flap angles are fixed across its sub-iteration's trials. Option S, the target, puts the wings' motion inside the coupling. The [Option S](#option-s-planned) section says what will change, and this document is updated as it is built.

## The Two Wings

Each robot wing exists twice, and they are updated at different rates:

- The MuJoCo wing body carries the wing's mass and inertia. It moves continuously: within a time step it sweeps with the gearbox crank through every MuJoCo step and every RK4 stage.
- The Ptera Software `Wing` carries the aerodynamics: its panels, its wake, and its loads. Its geometry is built once per time step, at the flap angle the seed pass predicts, and the UVLM finds its loads there.

| Quantity | Updated |
|----------|---------|
| The wings' inertia, the linkage's inertial reactions, the centrifugal and Coriolis forces, gravity on every body, the rotor's gyroscopic torque | Every RK4 stage (4 per MuJoCo step, so 120 per FAAV time step at the default 0.25 ms MuJoCo steps) |
| The wings' aerodynamic loads | Once per time step, then held in each wing body's own axes over the pass |
| The wing geometry the UVLM sees | Once per time step, at the seed pass's flap angles |
| The torsional springs' twist | Once per time step, forced by the hinge accelerations the seed pass records |

So the inertial dynamics are exact within a time step, and the aerodynamics are sampled once per time step.

## The Reduced Coordinates

The model's joints are the base body's free joint and each drive's mechanism hinges: its gearbox crank, its link's two hinges, its wing hinges, and its rotor. Every mechanism hinge's angle is a function of its drive's gearbox crank joint angle, phi, through `CrankLinkage`'s closed form loop solution (`MuJoCoCrankLinkageJoints`). So the robot's state is:

- the base's free joint (its position, orientation, linear velocity, and angular velocity), and
- each drive's gearbox crank joint angle and rate.

The reduced velocity `u` is the base's six free joint velocities followed by each drive's crank rate. MuJoCo's full joint velocity is `qvel = T u`, with `T` the velocity map:

- Its six base columns are the identity on the free joint's degrees of freedom. Moving the airframe changes no joint angle.
- Each drive's column holds `J`, every one of its hinges' first derivative with respect to phi: 1.0 for the gearbox crank, `dtheta/dphi` for each wing hinge (the linkage's ratio at that crank angle), the gear ratio for the rotor, and the link hinges' own.

Each hinge's acceleration is `J` times the crank's acceleration plus its second derivative times the crank's rate squared, so the full acceleration is `qacc = T a + b`, with `a` the reduced acceleration and `b` the second derivatives times each drive's rate squared (zero on the base's rows).

## The Equations of Motion

At every evaluation (`RobotDynamics._evaluate`), with every linkage closed exactly at the current pose (`_prepare` sets every mechanism hinge from phi):

- MuJoCo gives the mass matrix `M` (`mj_fullM`) of every body at that pose, and the smooth generalized forces `f` (`qfrc_smooth`): the applied joint torques, the body wrenches mapped through each body's Jacobian, gravity, and minus the Coriolis and centrifugal forces.
- The reduced equations are `T' M T a = T' (f - M b)`.

MuJoCo's own equation is `M qacc = f + (the loop closure torques)`, the torques that hold each linkage together. They do no work along the mechanism's motion, so `T'` times them is zero, and projecting with `T'` removes them exactly. That is why no soft equality constraint is needed: each linkage is rigid by construction.

The system is (6 + the number of drives) square. Its rows split into the base's six and each drive's crank row.

### What the Motor Feels (a Crank's Row)

The crank's entry of `T' f` is the sum of every hinge's generalized force times its `J`, which is the principle of virtual work:

- The motor's torque, applied on the rotor hinge, enters times the gear ratio. The drive's force is applied on the rotor hinge (or the gearbox crank hinge, without a rotor), scaled so its work along the crank is right, so the stator's reaction lands on the airframe through the hinge.
- Each wing's aerodynamic hinge moment enters times `dtheta/dphi`. Near the stroke's ends, where `dtheta/dphi` goes to zero, the crank feels almost none of it, and it feels the most mid stroke. No aerodynamic torque on the motor is computed separately: it is this term.
- Gravity on each wing enters the same way, so the wings' weight loads the motor.

The crank's diagonal of `T' M T` is the inertia the motor accelerates: about the wings' inertia about their hinges times `(dtheta/dphi)^2`, plus the rotor's inertia times the gear ratio squared, plus the link's and the crank's, plus cross terms. It changes through the stroke, because `dtheta/dphi` does. The term `-T' M b` is the torque that keeps the linkage moving at a steady crank speed (the wings decelerating and reversing at the stroke's ends), a pulse twice per flap even at a constant motor speed.

With the airframe held, this row reduces to a `FlapDrive`'s own equation of motion, which is what the held body comparison checks.

### What the Airframe Feels (the Base's Rows)

The base's six rows read `M_bb a_base + M_bphi a_phi = f_b - (M b)_b`:

- `M_bb` is the free joint's block of `M`: the whole robot's mass and inertia about the base's origin at the current pose. With the wings raised it differs from level, so the moving center of mass and the changing inertia are exact. The problem's fixed `I_BP1_CgP1` (the level wing inertia) is only a reference for the sub-iteration's weighting, not used in the dynamics.
- `M_bphi a_phi`, the coupling block times the crank's acceleration, is the push back on the airframe of the wings, the link, and the rotor accelerating: the wings' angular acceleration reacting at the shoulders, and the stator's reaction to the rotor.
- `(M b)_b` is the linkage's inertial reaction at a steady crank speed, which shakes the airframe twice per flap.
- `f_b` holds the aerodynamic wrenches reaching the base through the hinges, gravity on every body (at the current center of mass, so it pitches the robot as the wings move), the swinging wings' centrifugal pull, and the rotor's gyroscopic torque when the airframe rotates.

No hinge reaction force is computed explicitly: the coupling blocks of the one mass matrix carry them, so momentum is conserved exactly with no external loads.

### The Held Mode

In the prescribed phase the airframe is held: its acceleration is zero and its velocity fixed, so it coasts while the wings still feel the fluid (`_evaluate_held`). Only the crank rows are solved. The base rows then give the wrench the holder must supply, which is the wings' shaking load on the airframe (the FAAV's peaks at about 3.08 N at 5 Hz, about the robot's weight).

## Integration

Each Ptera Software time step is split into `n_mj` equal MuJoCo steps, the fewest no longer than `mujoco_step_s` (0.25 ms by default, so 30 for the FAAV's 7.4 ms time step). Each MuJoCo step (`RobotFlapDrives.step`) updates the drives' controllers, at their control rate with a hold, and advances the robot by one step of classical RK4 on the reduced state, in the Runge-Kutta-Munthe-Kaas form for the base's orientation (a rotation vector with the inverse right Jacobian), so it is fourth order. Every linkage is closed exactly at every stage, not only on average.

Measured: at 1 ms MuJoCo steps the wing angle is within 7e-8 deg of a 25 microsecond reference; the held mode's impulse matches the robot's momentum change to 2e-7 (relative) at 1 ms and 7e-10 at 250 microseconds; halving the step cuts the error 16 times.

The controller limits the MuJoCo step. RK4 is explicit, so with continuous control the closed loop of the motor and its controller must be stable at the step. The FAAV's powertrain file has a rate gain of 0.01 N\*m\*s/rad on a 1.089e-6 kg\*m^2 rotor, about 9000 1/s, which needs about 0.31 ms or less, which is why the default is 0.25 ms rather than the 1 ms the dynamics alone allow.

The problem checks this at construction, for each drive with continuous control (`mujoco_step_limits_s`):

1. It probes the drive's controller and actuator at the start state (`RobotFlapDrives.motor_loop_gains`): the actuator's force with the motor's angle and then its rate nudged up and down, so the slopes are the loop's position gain `kp` and rate gain `kd`, wherever they live in the user's actuator function. The `FlapDrive`'s `actuator_damping` is added to `kd`. The state is saved before and restored after, so the probe changes nothing (a saturation's buckets included).
2. It takes the rotor body's inertia as the inertia `I` the motor drives. That is conservative: mid stroke the wings and the linkage add their inertia, reflected through the gear ratio and `dtheta/dphi`, but near the stroke's ends `dtheta/dphi` goes to zero and the motor drives little more than its rotor.
3. The loop, linearized, is `I e'' = -kp e - kd e'` for the motor's angle error `e`, a first order system with `A = [[0, 1], [-kp / I, -kd / I]]`, whose eigenvalues `lambda` are the loop's modes.
4. One RK4 step multiplies each mode by `R(h lambda)`, with `R(z) = 1 + z + z^2 / 2 + z^3 / 6 + z^4 / 24` (the Taylor series of `e^z` to fourth order), so the step is stable while `|R(h lambda)| <= 1` for every mode. For each mode the limit is where its ray `h lambda` leaves RK4's stability region: `-2.785` on the negative real axis, so `h < 2.785 / (kd / I)` for an overdamped loop's fast mode, and `|z|` between 2.62 and 2.96 in other directions in the left half plane. It is found by a scan and bisection along each mode's ray, and the smallest limit over the modes is the drive's (`_rk4_stable_step_s`).
5. If the MuJoCo step is above a drive's limit, the problem warns with the gains, the inertia, and the step to use.

The check is agnostic to the motor's type: it needs only the inertia and the two gains, and the probe measures the gains from the actuator's response whatever law produces them. It assumes the loop's form, second order with the motor a torque source (a `FlapDrive`'s model), so it misses modes outside that form:

- A controller with its own state, such as an integral term (usually a slow mode, which barely moves the limit) or a filter on the measured rate (possibly a fast one, which could).
- Electrical dynamics, an inductance and a current loop, whose mode is often much faster than the mechanical one. Ptera Software's motor model is a direct torque source, so the simulation has no such mode today.
- Gains that change after the start state, where they are probed. Clipping to a fixed torque limit makes the loop softer, which is safe, but clipping to the torque speed line adds the line's slope (the back EMF) as damping and makes it stiffer.

A new motor model or controller with its own dynamics would need its modes added to the check.

A loop with a mode that grows on its own (a negative gain) has no step limit, since no step makes it stable: that is a controller design problem. With a control period the check is skipped, since the controller's force is held between updates and RK4 doesn't integrate the loop's stiffness. Above the limit the motor's command oscillates and, with a `MotorSaturationController`, saturates in most calls (measured on the test robot with those gains: 83% of calls saturated and 0.19 deg of flap angle error at 1 ms, 58% and 0.06 deg at 0.5 ms, and none and 9e-8 deg at 0.25 ms and below). A `FlapDrive` on its own doesn't hit this, since `solve_ivp` adapts its step. A control period (`control_period_s`) isn't expected to make a too stiff loop stable either (untested): a held command updated slower than the loop's time constant is unstable too, which the check above doesn't cover.

A saturation's leaky buckets lock at an exact instant, which RK4 only sees at its next evaluation, so a bucket limited run agrees with a `FlapDrive`'s adaptive integration only to about one MuJoCo step's worth of the lock's timing (6.6e-3 deg of flap angle on the test robot at 0.25 ms). A torque speed limit, which keeps no state, agrees to 2e-5 deg.

## Where the Loads Enter

- The aerodynamic loads: each `Wing`'s force and moment (from the UVLM, in the first `Airplane`'s geometry axes, the moment about CgP1) go to its body in `wing_bodies` (`_robot_wrenches`). The robot is posed, on a scratch `MjData`, at the crank angles the loads' geometry was built at (`_posed_at_geometry`), and `RobotLoads.body_wrenches` moves each moment to its body's center of mass and turns force and moment into the body's own axes. `RobotDynamics.set_body_wrenches` holds them in those axes for the pass, and every evaluation turns them into world axes at the body's current orientation and writes them into `xfrc_applied`. So a wing's load turns with the wing as it sweeps, at a constant size.
- `Wing`s with no robot body (a tail surface) and `external_loads_fn`'s loads go to the base body.
- Gravity: MuJoCo's, set from the `OperatingPoint`'s `g_E` through `RobotWorld`, so it acts on every body at its own center of mass. The parent's one body weight term is never used on this path.
- The motor: each `FlapDrive`'s controller and actuator, run against the robot (`RobotFlapDrives`), with the `FlapDrive`'s damping and passive forces at every evaluation.

## The Coupling With the UVLM (Option L)

One time step, after the solver solves step s:

1. The seed pass (`_advance_flap_drives`): save the robot, run one pass over the interval with step s's loads held, record each drive's hinge accelerations along it and its crank angles at the end, then restore the robot. The crank angles set step s + 1's flap angles, and the accelerations force the torsional springs.
2. The torsional springs and step s + 1's `Airplane`, built at the seed pass's flap angles.
3. The body: in the prescribed phase, one held pass. In free flight, the strongly coupled sub-iteration: each trial restores the robot and its controllers' state, re-solves the aerodynamics on step s + 1's geometry at the trial's state, and reruns the full pass (the airframe and the drives) under those loads. The accepted pass is the robot's state at s + 1.

The accepted pass's crank angles can differ from the seed pass's, which built the geometry, because the trials change the airframe's motion. The difference is recorded in `seed_crank_angle_differences_rad`, and it is exactly zero while the airframe is held.

## Approximations

- The aerodynamic loads are held over the time step, at the geometry the seed pass predicted, in each body's axes. The inertial terms are not approximated.
- The flap angles are fixed across the trials (option L), so the aerodynamics see the seed pass's flap angles, not the accepted pass's.
- The wings are rigid in MuJoCo. Their twist is in the torsional springs, which see each strip's own inertia, but MuJoCo carries each wing's untwisted mass, so the membrane's mass shifting as it twists isn't in `M`.
- The masses and inertias are the CAD's and the wing file's, as the overlay chooses. The inertial loads are as right as they are.

## Option S (Planned)

Option S puts each drive's crank angle and rate into the sub-iteration's state, so the aerodynamics follow the wings within the coupling:

- Each trial re-meshes the `Wing`s at its own flap angles and re-solves their aerodynamics there, so the geometry, the dynamics, and the springs agree at the step's end, with no seed pass and no seed difference.
- The aerodynamic loads are interpolated across the time step, between its start and end loads, in each body's axes, rather than held.
- Added mass preconditioning: a wing's aerodynamic moment depends strongly on its flap acceleration, which can slow or break a partitioned coupling, so the measured added inertia about each hinge goes into the dynamics through `J`, and the aerodynamic load passed to MuJoCo subtracts the same term.
- The relaxation's weighting extends to the cranks' angles and rates.

When each part lands, this document's tables and sections are updated to say what is then updated when.

## Code Map

| What | Where |
|------|-------|
| The problem: the seed pass, the loads, the passes, and the body hooks | `pterasoftware/free_flight_multibody_flap_driven_aeroelastic_unsteady_problem.py` |
| The sub-iteration that calls the hooks | `FreeFlightAeroelasticUnsteadyProblem._advance_strongly_coupled` in `pterasoftware/problems.py` |
| The velocity map, the forces, and the reduced equations | `RobotDynamics._prepare` and `_evaluate` in `pterasoftware/_robot_dynamics.py` |
| The held mode | `RobotDynamics._evaluate_held` |
| RK4 | `RobotDynamics._rk4` |
| The controllers in lockstep | `RobotFlapDrives.step` in `pterasoftware/_robot_flap_drives.py` |
| The body wrenches | `RobotLoads.body_wrenches` in `pterasoftware/_robot_loads.py` |
| Each hinge's angle and its derivatives | `MuJoCoCrankLinkageJoints` in `pterasoftware/_mujoco_crank_linkage_joints.py` |
| Earth axes and MuJoCo's world, gravity | `RobotWorld` in `pterasoftware/_robot_world.py` |
