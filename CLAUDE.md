# Ptera Software Development Guidelines for Claude

## Project Overview

Ptera Software is a fast, easy-to-use, and open-source package for analyzing flapping-wing flight using unsteady and steady vortex lattice methods.

### Key Features

- **Multiple Simulation Methods**: Steady horseshoe VLM, steady ring VLM, and unsteady ring UVLM
- **Customizable Aircraft Geometry**: Multi-wing aircraft with arbitrary wing cross sections and airfoils
- **Time-Dependent Motion**: Custom prescribed flapping motions
- **Formation Flight**: Multi-airplane simulations supported since v2.0.0
- **High-Speed Computing**: JIT compilation via Numba for fast simulations
- **Trim Analysis**: Automatic search for trim operating points
- **Convergence Analysis**: Automatic search for converged parameters
- **Aeroelasticity**: First-order structural wing deformation coupled to the UVLM via a torsional spring-mass-damper model (beta)
- **Free Flight**: Six-degree-of-freedom flight dynamics from UVLM aerodynamics coupled to MuJoCo rigid-body dynamics (beta)
- **Visualization Tools**: 3D mesh visualization and 2D plotting of results
- **Save and Load**: Serialization of solved simulations to `.psz` files (zip archives of JSON members, one per time step) without pickle security risks
- **Extensive Testing**: Comprehensive unit and integration tests for reliability

### Python Version Constraint

Requires Python 3.11, but active development is done in 3.14

### Key Runtime Dependencies

- **NumPy/SciPy**: Core numerical computations
- **Numba**: JIT compilation for performance-critical loops
- **PyVista**: 3D mesh processing and visualization
- **Matplotlib**: 2D plotting and analysis output

## Architecture Overview

### Relevant Directories, Packages, and Files

- `.github/`: Directory with GitHub configuration files: the issue and pull request templates, the label definitions (`labels.yml`), the Dependabot, funding, and code-owner configuration, and the GitHub Actions workflows (`ascii-only.yml`, `ci.yml`, `label-sync.yml`, `pre-commit-hooks.yml`, `publish.yml`, and `zizmor.yml`)
- `.venv/`: Directory for the Python virtual environment, configured for the host machine's OS (not included in version control)
- `.venv-wsl/`: Directory for the Python virtual environment configured for a WSL OS (not included in version control, may be missing if host machine doesn't use WSL for development)
- `experimental/`: Directory with experimental scripts and prototypes (not included in version control)
- `docs/`: Directory with documentation files
    - `examples_expected_output/`: Example output files for verification
    - `hero_graphics/`: Assets for the README hero graphic
    - `private/`: Directory with documentation not included in this repository's version control (may be missing if the private repo hasn't been cloned and linked to this local repo)
        - `katz_plotkin_12_2/`: A recreation of Chapter 12.2, which describes efficiently including the effects of symmetry and ground effect for vortex lattice methods, from the textbook "Low-Speed Aerodynamics" by Katz and Plotkin
        - `katz_plotkin_13_12/`: A recreation of Chapter 13.12, which describes the UVLM, from the textbook "Low-Speed Aerodynamics" by Katz and Plotkin
        - `katz_plotkin_app_d/`: A recreation of Appendix D, which includes example Fortran programs, from the textbook "Low-Speed Aerodynamics" by Katz and Plotkin
        - `lambert_2015_2_3__2_4/`: A recreation of Sections 2.3 and 2.4 from Thomas Lambert's thesis "Modeling of aerodynamic forces in flapping flight with the unsteady vortex lattice method"
    - `website/`: Directory with the source files for generating the documentation website
    - `AI_USE_POLICY.md`: The policy for AI use in commits, issues, pull requests, reviews, and security reports
    - `ANGLE_VECTORS_AND_TRANSFORMATIONS.md`: Conventions and definitions for angle vectors and transformations **READ BEFORE CONTRIBUTING ANY CODE, PARTICIPATING IN DISCUSSIONS REGARDING, OR PLANNING RELATED TO VECTOR-VALUED VARIABLES**
    - `ARRAY_LAYOUTS.md`: Layout conventions for the unsteady solvers' array path (`run(use_arrays=True)`): the per run plans, the per time step parameters, the global Panel order, and the edge flags. **READ BEFORE CONTRIBUTING CODE TO THE ARRAY PATH**
    - `AXES_POINTS_AND_FRAMES.md`: Conventions and definitions for axis systems, points, and reference points: **READ BEFORE CONTRIBUTING ANY CODE, PARTICIPATING IN DISCUSSIONS REGARDING, OR PLANNING RELATED TO VECTOR-VALUED VARIABLES**
    - `CLASSES_AND_IMMUTABILITY.md`: Description of class structure and attribute immutability
    - `CODE_STYLE.md`: Code style guidelines: **READ BEFORE CONTRIBUTING ANY CODE**
    - `FLAP_DRIVE.md`: The flap drive feature: the actuator, transmission, and controller that flap a `Wing`, and how they couple to the aeroelastic UVLM at each time step
    - `FLAP_DRIVE_TODO.md`: The flap drive feature's known issues, compromises, and planned reworks
    - `MUJOCO_CONVENTIONS.md`: Definitive interpretation of MuJoCo state variables and their mapping to Ptera Software's axes, points, frames, and transformations
    - `MULTIBODY_DYNAMICS.md`: How the multibody free flight problem moves a robot's MuJoCo model and couples it to the UVLM: the reduced equations of motion, where each load enters, what the motor and the airframe feel, how often each part is updated, and what option S will change. **UPDATE IT AS OPTION S IS BUILT**
    - `RUNNING_TESTS_AND_TYPE_CHECKS.md`: Instructions for running tests and type checks **READ BEFORE RUNNING TESTS OR TYPE CHECKS LOCALLY**
    - `STRONG_COUPLING.md`: Mathematical framework for the strongly coupled free-flight UVLM-MuJoCo solver: the fixed-point sub-iteration, Aitken relaxation, the weighting matrix, and the convergence tolerances
    - `TYPE_HINT_AND_DOCSTRING_STYLE.md`: Guidelines for type hinting and docstring formatting: **READ BEFORE CONTRIBUTING ANY CODE OR WRITING ANY DOCSTRINGS**
    - `WRITING_STYLE.md`: Guidelines for writing style in comments and documentation: **READ BEFORE WRITING ANY DOCUMENTATION, DOCSTRINGS, OR COMMENTS**
- `examples/`: Directory with example scripts for users
- `pterasoftware/`: Main package with modular solver architecture
    - `geometry/`: Package with aircraft geometry classes
        - `_airfoils/`: Directory containing data files with airfoil coordinates
        - `_meshing.py`: Wing mesh generation
        - `_symmetry.py`: Determines a Wing's symmetry type from its symmetry settings, angles, and leading edge root point (shared by `Airplane` symmetry processing and the movements' per time step symmetry check)
        - `airfoil.py`: `Airfoil` class with coordinate generation
        - `airplane.py`: `Airplane` class with coordinate transformations
        - `wing.py`: `Wing` class with symmetry processing
        - `wing_cross_section.py`: `WingCrossSection` class with validation
    - `movements/`: Package with movement classes (definitions for time-dependent motion)
        - `aeroelastic_airplane_movement.py`: `AeroelasticAirplaneMovement` class
        - `aeroelastic_movement.py`: `AeroelasticMovement` class
        - `aeroelastic_wing_cross_section_movement.py`: `AeroelasticWingCrossSectionMovement` class
        - `aeroelastic_wing_movement.py`: `AeroelasticWingMovement` class
        - `airplane_movement.py`: `AirplaneMovement` class
        - `flap_driven_aeroelastic_wing_movement.py`: `FlapDrivenAeroelasticWingMovement` class
        - `free_flight_movement.py`: `FreeFlightMovement` class
        - `free_flight_operating_point_movement.py`: `FreeFlightOperatingPointMovement` class
        - `movement.py`: `Movement` class
        - `operating_point_movement.py`: `OperatingPointMovement` class
        - `wing_cross_section_movement.py`: `WingCrossSectionMovement` class
        - `wing_movement.py`: `WingMovement` class
    - `_colormap_data/`: Directory containing data files with the vendored color map and color palette colors, along with their licenses
    - `_aerodynamics_functions.py`: Induced velocity functions
    - `_colormaps.py`: Color maps and color palettes used by the visualization functions
    - `_convergence_cache.py`: JSON solve and memo cache for convergence analysis
    - `_convergence_meshing.py`: Mesh building and refinement for convergence iterations
    - `_core.py`: Core classes for the movement and problem hierarchies
    - `_coupled_unsteady_ring_vortex_lattice_method.py`: Coupled unsteady UVLM solver subclass with step-by-step geometry
    - `_fixed_point_relaxation.py`: Pure fixed-point relaxation helpers (weighted norm, convergence test, Aitken relaxation factor) for the strong-coupling sub-iteration
    - `_functions.py`: Shared utility functions
    - `_gpu.py`: Finds and prepares the optional GPU libraries (CuPy and numba-cuda, from `requirements_gpu.txt`), which are imported only when GPU support is used
    - `_gpu_influences.cu`: The CUDA C++ source of the GPU's float64 Wing Wing influence kernel, which gives the influence coefficients bit for bit as the CPU does, read and compiled at run time by `_gpu_kernels.py` (shipped through `MANIFEST.in`)
    - `_gpu_kernels.cu`: The CUDA C++ source of the mixed precision kernel's GPU passes, read and compiled at run time by `_gpu_kernels.py` (shipped through `MANIFEST.in`)
    - `_gpu_kernels.py`: The GPU's mixed precision collapsed ring vortex kernel (float32 except the point and leg pairs within the near distance, which stay float64) and its near distance law, used when a free flight problem's `Approximations` sets `kernel_precision="mixed"`
    - `_loads_arrays.py`: The unsteady solvers' array path's loads: the parts of both force methods that used to walk the Panels, each Airplane's and Wing's totals and coefficients (`StepLoads`), and the aeroelastic strip leading edge moments
    - `_logging.py`: Contains the function for setting up logging
    - `_mesh_arrays.py`: Array meshing for the unsteady solvers' array path: each Wing's per run `MeshPlan` and `mesh_wing_arrays`, which meshes a Wing from its `WingStepParameters` into a `WingMesh` (its Panel corners, span, and z axis) without building any objects
    - `_mujoco_crank_linkage_joints.py`: `MuJoCoCrankLinkageJoints` class, which poses every MuJoCo joint of a robot model's crank linkage (the gearbox crank, the link, the wings, and the rotor) from its gearbox crank's joint angle, with their derivatives, so the linkage is exact rather than held by MuJoCo's soft constraints
    - `_mujoco_model.py`: Contains the `MuJoCoModel` class
    - `_oscillation.py`: Oscillation functions for movement classes
    - `_output_plotting.py`: Matplotlib figure drawing for the visualization functions
    - `_output_rendering.py`: PyVista styling, geometry building, and scene assembly for the visualization functions
    - `_panel.py`: `Panel` class for discretized mesh elements
    - `_parameter_validation.py`: Input validation functions
    - `_private_access.py`: Registration pattern that grants cross-module access to private attributes, currently a `FreeFlightUnsteadyProblem`'s `MuJoCoModel` for the rendering layer
    - `_robot_dynamics.py`: `RobotDynamics` class, which steps a `RobotDescription`'s MuJoCo model with every crank linkage exact: fourth order RK4 on the reduced state (the base's free joint and each drive's gearbox crank), with the drives' forces, body wrenches held in each body's axes, and a held mode for the prescribed phase
    - `_robot_flap_drives.py`: `RobotFlapDrives` class, which runs a robot's `FlapDrive`s (their controllers, actuators, damping, and passive forces) against its `RobotDynamics`, continuously or at a control rate with a hold, and is the one place a `FlapDrive`'s motor angle and MuJoCo's gearbox crank joint angle are converted
    - `_robot_loads.py`: `RobotLoads` class, which puts the first `Airplane`'s `Wing`s' aerodynamic loads on a `RobotDescription`'s bodies (each `Wing`'s force and its moment moved from CgP1 to its body's center of mass, in the body's axes, for `RobotDynamics`), and checks each `Wing` against its robot wing's root frame and hinge
    - `_robot_world.py`: `RobotWorld` class, which maps a `RobotDescription`'s state between Earth axes and MuJoCo's world axes during a run (x north, y west, z up, `R_pas_E_to_world` = diag(1, -1, -1)): the base's free joint state from the first `Airplane`'s (and back), gravity, and the GPS's and the IMU's world readings, with the base body's turn against the body axes measured at the reference pose
    - `_serialization.py`: Serialization and deserialization (save/load) to and from `.psz` files, which are zip archives of JSON members chunked by time step
    - `_springs_arrays.py`: The unsteady solvers' array path's torsional spring inputs: each aeroelastic Wing's Panel areas and strip widths from the time step's step geometry, the Panels' masses, and the strips' torsional and flapping axis inertias, which replace the reads of the current time step's Wings in the aeroelastic problems' spring solve
    - `_step_geometry.py`: The unsteady solvers' array path's per time step geometry: the per run `LayoutPlan` (global Panel order and edge flags), and each time step's `StepGeometry` (every per Panel quantity and the bound ring vortex corners) and what the solvers' collapse derives from it
    - `_step_parameters.py`: The per time step parameter records (`WingCrossSectionStepParameters`, `WingStepParameters`, `AirplaneStepParameters`) the movement classes evaluate their motion into, which their object builders and the array path both use, and their validation, which raises the same errors as the objects' constructors
    - `_transformations.py`: Coordinate transformations and rotations
    - `_wake_arrays.py`: The unsteady solvers' array path's wake update: each Wing's new wake row, its convected and truncated wake point grid, and the next time step's wake ring vortices
    - `aeroelastic_unsteady_ring_vortex_lattice_method.py`: Aeroelastic UVLM solver subclass with first-order structural deformation
    - `approximations.py`: `Approximations` class, the opt in approximations (off by default) that make the free flight sub-iteration faster in exchange for small, measured changes to the results
    - `convergence.py`: Convergence analysis tools
    - `crank_linkage.py`: `CrankLinkage` class, a motor, gearbox, and crank linkage powertrain that a `FlapDrive` can use as its transmission, with analytical derivatives
    - `flap_drive.py`: `FlapDrive` class, the `Transmission` interface it drives Wings through, and the records and helpers it uses
    - `flap_driven_aeroelastic_unsteady_problem.py`: `FlapDrivenAeroelasticUnsteadyProblem` class
    - `free_flight_aeroelastic_unsteady_ring_vortex_lattice_method.py`: Free flight aeroelastic UVLM solver subclass
    - `free_flight_flap_driven_aeroelastic_unsteady_problem.py`: `FreeFlightFlapDrivenAeroelasticUnsteadyProblem` class
    - `free_flight_multibody_flap_driven_aeroelastic_unsteady_problem.py`: `FreeFlightMultibodyFlapDrivenAeroelasticUnsteadyProblem` class, which flies a `RobotDescription`'s multibody MuJoCo model in free flight (beta: the flap angles fixed across each time step's sub-iteration, from a seed pass)
    - `free_flight_unsteady_ring_vortex_lattice_method.py`: Free flight UVLM solver subclass with six-DOF MuJoCo coupling
    - `motor_saturation.py`: `MotorSaturationController` class, which limits the torque a motor, its controller, and its gearbox can apply
    - `multibody_airplane.py`: `MultibodyAirplane` class and `build_multibody_airplane`, which build a robot's Airplane for the multibody free flight problem, its Wings placed on the robot's root frames with every plane of symmetry at the robot's centerline, and `outline_wing_cross_sections`, which meshes a wing file's outline (beta)
    - `operating_point.py`: `OperatingPoint` class
    - `output.py`: Visualization and results processing
    - `problems.py`: `SteadyProblem` and `UnsteadyProblem` classes
    - `run_checks.py`: `RunChecks` class, the thresholds at which a free flight run warns that it is outside the UVLM's normal operating range (`OperatingRangeWarning`) and stops because its solve has broken down (`RunStoppedError` and its subclasses), with each time step's checked values kept on the problem
    - `robot_description.py`: `RobotDescription`, `RobotDrive`, `RobotSensor`, and `RobotSensorNoise` classes, which load a robot's multibody MuJoCo model from its CAD export and Ptera Software's overlay (the exact linkages, the rotors, the wing masses, CgP1, the datum, and the sensors) and add the sensors' noise
    - `steady_horseshoe_vortex_lattice_method.py`: Steady horseshoe VLM solver
    - `steady_ring_vortex_lattice_method.py`: Steady ring VLM solver
    - `trim.py`: Trim analysis functionality
    - `unsteady_ring_vortex_lattice_method.py`: Unsteady ring UVLM solver
- `robots/`: Directory with one folder per robot (`faav/`, `pterosaur/`), each holding its hardware parameters and its MuJoCo robot model's files. Each robot's `cad/` subfolder holds its CAD export (MJCF, URDF, and meshes) and is not included in version control
    - `*_crank_linkage.json`, `*_powertrain.json`: The crank linkage's geometry and the powertrain's motor, controller, gearbox, and gains, which the flap driven examples and the robot model load
    - `*_wing.json` (for example `faav_small_wing.json`): A full wing (outline, airfoil, meshing, masses, and torsional springs) for the flap driven examples without the robot model
    - `*_mujoco_wings.json` (for example `faav_mujoco_wings.json`): The robot model's wings, which the overlay's `wings_path` names: each drive's wings (their airfoil and meshing, sliced from the CAD, and their part masses, flap inertias, membrane density, and torsional springs, which `RobotDescription` reads) and the surfaces on the airframe (a tail's, by name, with each surface's outboard side, hinge, airfoil, and meshing), which `multibody_airplane.build_multibody_airplane` reads. It holds no CAD names
    - `*_mujoco_overlay.json`: Ptera Software's overlay for the robot's MuJoCo model, which `RobotDescription` reads (format in `robot_description.py`'s module docstring). It names every CAD body the robot model uses (the base, the drives' joints and wing parts, and the surfaces')
    - `*_sensors.json`: The robot's sensors and their placements (offsets from the parts they're mounted on), which the overlay points to
- `scripts/`: Directory with maintenance and tooling scripts
    - `hero_generation/`: Scripts for creating and finalizing the README hero graphic
        - `create_solve_and_save_hero.py`: Creates, solves, and saves the hero simulation
        - `finalize_and_save_hero.py`: Renames preview hero graphics to their permanent names
        - `load_and_visualize_hero.py`: Loads the saved hero simulation and generates preview graphics
    - `analyze_webp.py`: Renders WebP frames to PNG files for inspection (backs the `analyze-webp` slash command)
    - `check_ascii_only.py`: Pre-commit hook script that flags non-ASCII characters in text files
    - `check_pinned_versions.py`: Pre-commit hook script that verifies the active environment holds the exact versions pinned in `requirements_dev.txt`
    - `execute_tutorials.py`: Executes all tutorial notebooks (or a single named notebook) in `tutorials/` and stores their outputs in the notebook files for the documentation site to render
    - `find_unused_fixtures.py`: Finds and optionally deletes unused fixtures and dead `setUp` attributes across the test suite (backs the `delete-unused-fixtures` slash command)
    - `regenerate_example_outputs.py`: Runs all example scripts (or a single named example) and collects their outputs into `docs/examples_expected_output/`, re-rendering oversized WebP files at lower quality
    - `regenerate_movement_reference.py`: Regenerates `tests/references/movement_reference.npz`, the stored movement geometry that `tests/unit/test_movement_reference.py` compares against (run only for a change meant to move that geometry)
- `tests/`: Directory with unit and integration tests
    - `integration/`: Integration tests for combined functionality, with shared fixtures in a `fixtures/` subpackage. There is one test module per solver configuration worth exercising end-to-end (each solver, plus its surface-effect, wake-truncation, multiple-wing, and variable-geometry variants), along with modules for convergence, trim, output, and serialized output
    - `unit/`: Unit tests for individual classes and functions, with shared fixtures in a `fixtures/` subpackage. The test modules mirror the package's modules one-to-one (for example, `test_wing.py` tests `geometry/wing.py`), plus a few suite-level modules such as `test_package_init.py`, `test_slots.py`, and `test_test_environment.py`. Fixture modules are named after the test modules they serve
    - `_test_environment.py`: Configures the test process to quiet known sources of test run noise (the serialization dirty-tree warnings, tqdm progress bars, and the headless-Linux VTK warning). It is imported as the first line of `tests/__init__.py` so the suppressions are in place before any `pterasoftware`, `pyvista`, or `tqdm` module loads
- `validation/`: Directory with the experimental validation study: `validation_study.py` simulates a flapping test stand from Yeo et al., 2011 and compares the UVLM results against the paper's published pressure measurements, which are stored as CSV files extracted from the paper in the `experimental_data/` subdirectory, along with the accompanying report (`validation_paper.pdf`), the study's convergence cache, and its tracked outputs (the rendered mesh and the lift comparison plot)
- `.codespell-ignore.txt`: File listing words to ignore in spell checking
- `.gitignore`: Git ignore file
- `.pre-commit-config.yaml`: Pre-commit configuration file
- `.readthedocs.yaml`: Read the Docs build configuration
- `CITATION.cff`: Citation metadata for the project (powers GitHub's cite-this-repository feature and the Zenodo release record)
- `codecov.yml`: Codecov configuration for test coverage reporting
- `CONTRIBUTING.md`: Contribution guidelines for developers
- `MANIFEST.in`: Manifest file for packaging
- `mypy.ini`: MyPy configuration file
- `pyproject.toml`: Project configuration file
- `README.md`: Project overview and installation instructions for developers
- `requirements.txt`: Full list of runtime dependencies with version constraints
- `requirements_dev.txt`: Full list of development dependencies with version constraints
- `requirements_gpu.txt`: The optional GPU libraries (CuPy and numba-cuda for CUDA 12), installed into the same environment
- `requirements_min.txt`: Minimum-version runtime dependencies
- `setup.cfg`: Setup configuration file

## Git Command Permissions

The project's `.claude/settings.json` restricts which shell commands Claude Code may run. For git specifically, the subcommands fall into three tiers:

- Denied (cannot run at all): `git am`, `git apply`, `git bisect`, `git branch`, `git cherry-pick`, `git clean`, `git clone`, `git config`, `git fetch`, `git init`, `git lfs`, `git merge`, `git mv`, `git pull`, `git push`, `git rebase`, `git remote`, `git reset`, `git revert`, `git rm`, `git sparse-checkout`, `git stash`, `git submodule`, `git switch`, `git tag`, and `git worktree`.
- Ask (prompt for approval each time): `git add`, `git checkout`, `git commit`, and `git restore`.
- Allowed (run without a prompt): `git diff`, `git grep`, `git log`, `git ls-files`, `git show`, and `git status`.

The practical consequences are worth internalizing before planning any git workflow:

- `git push` is denied, so Claude cannot push. When a workflow needs the branch on the remote (for example, before opening a pull request), the user must push it manually.
- `git branch` is denied even for read-only listing, so use `git status` or `git log` to determine the current branch instead.
- A compound command fails if any single part is denied. For example, `git branch --show-current && git status` is rejected because `git branch` is denied, even though `git status` on its own is allowed. Split such commands into separately allowed invocations.

## Common Mistakes

- Forgetting to read `RUNNING_TESTS_AND_TYPE_CHECKS.md` before running tests and trying to use pytest (Ptera Software uses unittest)
- Forgetting to read `CODE_STYLE.md` before contributing code
- Forgetting to read `TYPE_HINT_AND_DOCSTRING_STYLE.md` before writing docstrings
- Forgetting to read `ANGLE_VECTORS_AND_TRANSFORMATIONS.md` and `AXES_POINTS_AND_FRAMES.md` before working with vector-valued variables. If in doubt, before writing code, read both of these documents
- Forgetting to read `WRITING_STYLE.md` before writing documentation, docstrings, or comments
