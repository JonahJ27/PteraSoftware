"""This module contains functions to create MuJoCo models of crank linkages, and their
MuJoCoCrankLinkageJoints, for use in tests."""

import mujoco
import numpy as np

import pterasoftware as ps

# noinspection PyProtectedMember
from pterasoftware import _mujoco_crank_linkage_joints

# The test linkage's parameters, in CrankLinkage's flap plane (meters and radians), and
# its reference linkage crank angle (CrankLinkage's crank angle at the model's reference
# pose).
GEARBOX_TO_SHOULDER_Y = 0.025
GEARBOX_TO_SHOULDER_Z = 0.0
GEARBOX_CRANK_LENGTH = 0.005
WING_CRANK_LENGTH = 0.01
LINK_LENGTH = 0.024
WING_CRANK_ANGLE_OFFSET_RAD = np.deg2rad(100.0)
GEAR_RATIO = 23.04
REFERENCE_LINKAGE_CRANK_ANGLE_RAD = np.deg2rad(30.0)
# Where the gearbox axis sits in the model's flap plane (the world yz plane), in meters.
GEARBOX_AXIS_IN_MODEL = np.array([0.012, -0.013], dtype=float)


def make_crank_linkage_fixture(
    gearbox_to_shoulder_y: float = GEARBOX_TO_SHOULDER_Y,
) -> ps.crank_linkage.CrankLinkage:
    """This method makes a fixture that is the test linkage's CrankLinkage.

    :param gearbox_to_shoulder_y: The shoulder's y offset from the gearbox, in meters.
        The default is GEARBOX_TO_SHOULDER_Y.
    :return crank_linkage_fixture: The CrankLinkage.
    """
    return ps.crank_linkage.CrankLinkage(
        gearbox_to_shoulder_y=gearbox_to_shoulder_y,
        gearbox_to_shoulder_z=GEARBOX_TO_SHOULDER_Z,
        wing_crank_length=WING_CRANK_LENGTH,
        wing_crank_angle_offset_rad=WING_CRANK_ANGLE_OFFSET_RAD,
        gearbox_crank_length=GEARBOX_CRANK_LENGTH,
        linkage_length=LINK_LENGTH,
        gear_ratio=GEAR_RATIO,
    )


def linkage_to_model_matrix(rotation_deg: float, reflected: bool) -> np.ndarray:
    """Returns the matrix that carries the CrankLinkage's flap plane into the model's.

    :param rotation_deg: The rotation, in degrees.
    :param reflected: Whether the model's flap plane is reflected (applied before the
        rotation).
    :return: A (2,2) ndarray of floats representing the matrix.
    """
    angle_rad = np.deg2rad(rotation_deg)
    c, s = np.cos(angle_rad), np.sin(angle_rad)
    rotation = np.array([[c, -s], [s, c]], dtype=float)
    reflection = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=float)
    return rotation @ reflection if reflected else rotation


def directions(
    rotation_deg: float = 180.0, reflected: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """Returns the world outboard and up directions (CrankLinkage's flap plane's y and z
    axes) of a model made with make_model_fixture's map.

    :param rotation_deg: The rotation, in degrees. The default is 180.0.
    :param reflected: Whether the map is reflected. The default is False.
    :return: A tuple of two (3,) ndarrays of floats: the outboard and up directions.
    """
    matrix = linkage_to_model_matrix(rotation_deg, reflected)
    outboard = np.array([0.0, matrix[0, 0], matrix[1, 0]], dtype=float)
    up = np.array([0.0, matrix[0, 1], matrix[1, 1]], dtype=float)
    return outboard, up


def _vector(values: np.ndarray | list[float]) -> str:
    """Returns a vector's values as an MJCF attribute string."""
    return " ".join(f"{float(v):.17g}" for v in values)


def make_model_fixture(
    rotation_deg: float = 180.0,
    reflected: bool = False,
    wing_axis_sign: float = -1.0,
    include_mirrored_wing: bool = True,
    include_rotor: bool = True,
    tilted_link_axis: bool = False,
    other_branch: bool = False,
) -> mujoco.MjModel:
    """This method makes a fixture that is a compiled MuJoCo model of the test linkage,
    with every hinge's axis along the world x axis (so the flap plane is the world yz
    plane), placed by carrying CrankLinkage's flap plane into the model's.

    :param rotation_deg: The rotation from CrankLinkage's flap plane to the model's, in
        degrees. The default is 180.0 (the FAAV's).
    :param reflected: Whether the model's flap plane is a reflection of CrankLinkage's.
        The default is False.
    :param wing_axis_sign: The sign of the wing hinge's axis along x. The default is
        -1.0.
    :param include_mirrored_wing: Whether to include the mirrored wing's hinge. The
        default is True.
    :param include_rotor: Whether to include the rotor's hinge. The default is True.
    :param tilted_link_axis: Whether to tilt the link's wing crank hinge off the x axis.
        The default is False.
    :param other_branch: Whether to put the link on the linkage's other branch (the wing
        crank mirrored across the shoulder to gearbox crank tip line). The default is
        False.
    :return model_fixture: The compiled MjModel.
    """
    linkage = make_crank_linkage_fixture()
    shoulder = np.array([GEARBOX_TO_SHOULDER_Y, GEARBOX_TO_SHOULDER_Z], dtype=float)
    gearbox_crank_tip = GEARBOX_CRANK_LENGTH * np.array(
        [
            np.cos(REFERENCE_LINKAGE_CRANK_ANGLE_RAD),
            np.sin(REFERENCE_LINKAGE_CRANK_ANGLE_RAD),
        ],
        dtype=float,
    )
    wing_crank_angle_rad = (
        float(linkage.wing_angle(REFERENCE_LINKAGE_CRANK_ANGLE_RAD))
        + WING_CRANK_ANGLE_OFFSET_RAD
    )
    wing_crank_tip = shoulder + WING_CRANK_LENGTH * np.array(
        [np.cos(wing_crank_angle_rad), np.sin(wing_crank_angle_rad)], dtype=float
    )
    if other_branch:
        # Mirror the wing crank's tip across the shoulder to gearbox crank tip line.
        line = (gearbox_crank_tip - shoulder) / np.linalg.norm(
            gearbox_crank_tip - shoulder
        )
        relative = wing_crank_tip - shoulder
        wing_crank_tip = shoulder + 2.0 * (relative @ line) * line - relative

    matrix = linkage_to_model_matrix(rotation_deg, reflected)

    def to_model(point: np.ndarray, x: float = 0.0) -> np.ndarray:
        yz = GEARBOX_AXIS_IN_MODEL + matrix @ point
        return np.array([x, yz[0], yz[1]], dtype=float)

    mirrored_shoulder = -shoulder
    link_axis = [-1.0, 0.0, 0.1] if tilted_link_axis else [-1.0, 0.0, 0.0]
    inertial = '<inertial pos="0 0 0" mass="0.01" diaginertia="1e-6 1e-6 1e-6"/>'
    mirrored = ""
    if include_mirrored_wing:
        mirrored = (
            f'<body name="mirrored_wing" pos="{_vector(to_model(mirrored_shoulder))}">'
            f"{inertial}"
            '<joint name="mirrored_wing_hinge" type="hinge" axis="-1 0 0"/>'
            "</body>"
        )
    rotor = ""
    if include_rotor:
        rotor = (
            f'<body name="rotor" pos="{_vector(to_model(np.zeros(2), -0.02))}">'
            f"{inertial}"
            '<joint name="rotor_hinge" type="hinge" axis="1 0 0"/>'
            "</body>"
        )
    wing_axis = _vector([wing_axis_sign, 0.0, 0.0])
    xml = (
        "<mujoco><worldbody>"
        '<body name="base">'
        f"{inertial}"
        f'<body name="gearbox_crank" pos="{_vector(to_model(np.zeros(2)))}">'
        f"{inertial}"
        '<joint name="gearbox_crank_hinge" type="hinge" axis="1 0 0"/>'
        "</body>"
        f'<body name="wing" pos="{_vector(to_model(shoulder))}">'
        f"{inertial}"
        f'<joint name="wing_hinge" type="hinge" axis="{wing_axis}"/>'
        f'<body name="link" pos="{_vector(to_model(wing_crank_tip) - to_model(shoulder))}">'
        f"{inertial}"
        f'<joint name="link_on_wing_crank_hinge" type="hinge" axis="{_vector(link_axis)}"/>'
        f'<body name="link_end" pos="{_vector(to_model(gearbox_crank_tip) - to_model(wing_crank_tip))}">'
        f"{inertial}"
        '<joint name="link_on_gearbox_crank_hinge" type="hinge" axis="1 0 0"/>'
        "</body></body></body>"
        f"{mirrored}{rotor}"
        "</body></worldbody></mujoco>"
    )
    return mujoco.MjModel.from_xml_string(xml)


def make_mujoco_crank_linkage_joints_fixture(
    model: mujoco.MjModel | None = None,
    linkage: ps.crank_linkage.CrankLinkage | None = None,
    rotation_deg: float = 180.0,
    reflected: bool = False,
) -> _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints:
    """This method makes a fixture that is the test linkage's MuJoCoCrankLinkageJoints,
    with the mirrored wing and the rotor.

    :param model: The model to read, or None for make_model_fixture's default. The
        default is None.
    :param linkage: The CrankLinkage, or None for make_crank_linkage_fixture's. The
        default is None.
    :param rotation_deg: The map's rotation, for the stated directions. The default is
        180.0.
    :param reflected: Whether the map is reflected. The default is False.
    :return mujoco_crank_linkage_joints_fixture: The MuJoCoCrankLinkageJoints.
    """
    if model is None:
        model = make_model_fixture()
    if linkage is None:
        linkage = make_crank_linkage_fixture()
    outboard, up = directions(rotation_deg, reflected)
    return _mujoco_crank_linkage_joints.MuJoCoCrankLinkageJoints(
        model,
        linkage,
        gearbox_crank_joint="gearbox_crank_hinge",
        link_on_wing_crank_joint="link_on_wing_crank_hinge",
        link_on_gearbox_crank_joint="link_on_gearbox_crank_hinge",
        wing_joint="wing_hinge",
        outboard_direction=outboard,
        up_direction=up,
        mirrored_wing_joint="mirrored_wing_hinge",
        rotor_joint="rotor_hinge",
    )
