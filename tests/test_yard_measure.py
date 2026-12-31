"""Measuring a cut face: the commercial rule, the marker's plane, the shape, and what is refused."""

from __future__ import annotations

import math

import cv2
import numpy as np
from PIL import Image
import pytest

from src.tally_compare import girth_cft
from src.yard.calibration import Lens, error_per_cm, lens_name, load_lens
from src.yard.commercial import HOPPUS, EndSize, Rule, choose_diameter, volume
from src.yard.face import Outline, outline_by_hand, size_of
from src.yard.measure import Camera as PhoneCamera
from src.yard.measure import EndReading, camera_of, read_end
from tests.yard_scenes import Camera, ColourSam, ellipse, empty_photo, end_photo, put_face, put_marker


def read(photo: np.ndarray, **more):
    return read_end(photo, ColourSam(), marker_cm=15.0, marker_ids=[0, 1], **more)


def codes(reading: EndReading, severity: str = "retake") -> set[str]:
    return {check.code for check in reading.checks if check.severity == severity}


def size(area: float, narrow: float | None = None, tape: float | None = None) -> EndSize:
    return EndSize(area_cm=area, tape_cm=tape or area, narrowest_cm=narrow or area, widest_cm=area * 1.1)


# --- what a log is paid by ---------------------------------------------------------------------------------------


def test_the_lower_end_counts_by_default():
    chosen = choose_diameter({"A": size(41.2), "B": size(38.7)}, Rule())
    assert (chosen.diameter_cm, chosen.end) == (38.7, "B")


def test_one_end_alone_gives_no_diameter():
    assert choose_diameter({"A": size(41.2)}, Rule()) is None
    assert choose_diameter({}, Rule()) is None


def test_the_rule_can_use_the_narrowest_width_the_tape_or_the_average():
    ends = {"A": size(40, narrow=33, tape=41), "B": size(38, narrow=36, tape=39)}
    assert choose_diameter(ends, Rule(basis="narrowest")).model_dump() == {"diameter_cm": 33, "end": "A"}
    assert choose_diameter(ends, Rule(basis="tape")).diameter_cm == 39
    assert choose_diameter(ends, Rule(end="average")).model_dump() == {"diameter_cm": 39, "end": None}


def test_volume_is_the_tally_sheets_quarter_girth():
    # 20 cm across is 62.83 cm round, 63 on the tape. 63 x 63 x 3 / 160000 = 0.07441875 cubic metres.
    v = volume(20.0, 3.0)
    assert v.girth_cm == 63
    assert v.icbm == pytest.approx(0.07441875)
    assert v.cft == pytest.approx(0.07441875 * 35.315) == pytest.approx(girth_cft(63, 3.0))
    assert v.jas_cbm == pytest.approx(0.07441875 / 0.7854)


def test_quarter_girth_is_less_than_the_cylinder():
    """The commercial figure must not drift into the true volume of a cylinder, which is 27% more."""
    cylinder = math.pi * 0.15**2 * 4 * 35.315
    assert volume(30.0, 4.0).cft / cylinder == pytest.approx(math.pi / 4, rel=0.01)


@pytest.mark.parametrize("girth, expected", [(62.49, 62), (62.5, 63), (63.49, 63)])
def test_the_girth_is_rounded_to_the_nearest_centimetre(girth, expected):
    assert volume(girth / math.pi + 1e-9, 1.0).girth_cm == expected


def test_a_factor_scales_the_volume_and_nothing_else():
    assert volume(30, 4, factor=0.96).cft == pytest.approx(0.96 * volume(30, 4).cft)
    assert volume(30, 4, factor=0.96).girth_cm == volume(30, 4).girth_cm


@pytest.mark.parametrize("diameter, length, factor", [(0, 3, 1), (30, -1, 1), (30, float("nan"), 1), (30, 3, 0)])
def test_impossible_sizes_are_refused(diameter, length, factor):
    with pytest.raises(ValueError):
        volume(diameter, length, factor)


def test_an_unknown_formula_is_refused_and_the_present_one_is_named():
    with pytest.raises(ValueError):
        volume(30, 3, formula="guess/9")
    assert HOPPUS == "hoppus-whole-girth/1"


# --- the shape of a face -----------------------------------------------------------------------------------------


def test_the_diameters_of_an_oval():
    s = size_of(ellipse(30, 20))
    assert s.area_cm == pytest.approx(math.sqrt(30 * 20), rel=0.002)
    assert s.narrowest_cm == pytest.approx(20, rel=0.002)
    assert s.widest_cm == pytest.approx(30, rel=0.002)
    assert s.tape_cm == pytest.approx(79.33 / math.pi, rel=0.002)


def test_a_tape_bridges_a_hollow_but_the_area_does_not():
    whole = ellipse(40, 40)
    hollow = whole.copy()
    hollow[100:120] *= 0.75
    assert size_of(hollow).area_cm < size_of(whole).area_cm - 0.3
    assert size_of(hollow).tape_cm == pytest.approx(size_of(whole).tape_cm, rel=0.02)


def test_an_outline_by_hand_follows_the_taps():
    turn = np.linspace(0, 2 * math.pi, 10, endpoint=False)
    drawn = outline_by_hand(np.column_stack([500 + 200 * np.cos(turn), 500 + 200 * np.sin(turn)]))
    assert drawn.diameter == pytest.approx(400, rel=0.01)


@pytest.mark.parametrize("points", [[(0, 0), (9, 0), (9, 9)], [(0, 0), (200, 200)] * 5])
def test_taps_that_do_not_go_round_a_face_are_refused(points):
    with pytest.raises(ValueError):
        outline_by_hand(points)


def test_a_tail_on_the_outline_shows_as_misfit():
    round_face = Outline(ellipse(300, 280, bumps=0.02))
    with_tail = round_face.points.copy()
    with_tail[30:60] = np.linspace(with_tail[30], (150, 190), 30)
    assert round_face.misfit < 0.08 < 0.15 < Outline(with_tail).misfit


# --- one photo ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("tilt, pitch, roll", [(0, 0, 0), (7, 0, 0), (0, -32, 5), (0, 25, 0), (10, -20, 8)])
def test_a_face_is_measured_right_from_a_slant(tilt, pitch, roll):
    """Looking down at a log on the ground is the usual slant. The marker's plane takes it out."""
    shape = ellipse(44, 37, bumps=0.02, seed=5)
    result = read(end_photo(shape, camera=Camera(tilt=tilt, pitch=pitch, roll=roll), marker_at=(33, 4, 0)))
    truth = size_of(shape)
    assert result.reading.accepted, result.reading.checks
    assert result.reading.size.area_cm == pytest.approx(truth.area_cm, rel=0.012)
    assert result.reading.size.narrowest_cm == pytest.approx(truth.narrowest_cm, rel=0.02)
    assert result.reading.size.widest_cm == pytest.approx(truth.widest_cm, rel=0.02)
    assert 0 < result.reading.error_cm < 1.5  # a slant leaves some doubt, and the reading says so


def test_a_photo_without_a_marker_gives_no_size_but_still_a_face():
    result = read(end_photo(marker_at=None))
    assert codes(result.reading) == {"marker_missing"}
    assert result.reading.size is None and not result.reading.accepted
    assert result.closeup is not None  # the face can still be recognised


def test_only_our_own_markers_count():
    assert "marker_missing" in codes(read(end_photo(marker_id=7)).reading)


def test_a_marker_lying_on_the_ground_is_refused():
    flat_on_ground = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])  # turned to face the sky
    photo = end_photo(camera=Camera(pitch=-35, distance_cm=160), marker_at=(0, 27, -6), own_turn=flat_on_ground)
    reading = read(photo).reading
    assert not reading.accepted
    assert codes(reading) & {"marker_tilted", "marker_not_level", "marker_missing"}


def test_a_marker_turned_away_from_the_face_is_refused():
    turn = math.radians(30)
    turned = np.array([[math.cos(turn), 0, math.sin(turn)], [0, 1, 0], [-math.sin(turn), 0, math.cos(turn)]])
    reading = read(end_photo(ellipse(40, 40), marker_at=(33, 0, 0), own_turn=turned)).reading
    assert "marker_not_level" in codes(reading)
    assert reading.size.area_cm > 46  # what it would have given, for a log of 40 cm


def test_a_photo_from_the_side_needs_a_marker_on_each_side():
    """One marker cannot tell a slanted photo from a slanted marker. Two, left and right, can."""
    camera = Camera(tilt=24)
    photo = empty_photo(camera)
    put_face(photo, camera, ellipse(40, 38), 3)
    put_marker(photo, camera, (32, 0, 0), 0)
    assert "marker_not_level" in codes(read(photo).reading)
    put_marker(photo, camera, (-32, 0, 0), 1)
    both = read(photo).reading
    assert both.accepted, both.checks
    assert both.size.area_cm == pytest.approx(math.sqrt(40 * 38), rel=0.012)


def test_too_strong_a_slant_is_refused():
    assert "marker_tilted" in codes(read(end_photo(camera=Camera(tilt=52))).reading)


def test_a_marker_far_from_the_face_or_far_from_the_camera_is_refused():
    wide = Camera(distance_cm=260, size=(2400, 1500))
    assert "marker_far" in codes(read(end_photo(ellipse(24, 24), camera=wide, marker_at=(62, 0, 0))).reading)
    assert "marker_small" in codes(read(end_photo(camera=Camera(distance_cm=900))).reading)


def test_two_markers_that_disagree_are_refused():
    camera = Camera()
    photo = empty_photo(camera)
    put_face(photo, camera, ellipse(40, 38), 3)
    put_marker(photo, camera, (32, 0, 0), 0)
    put_marker(photo, camera, (-30, 0, -25), 1)  # held 25 cm nearer to the phone
    reading = read(photo).reading
    assert "markers_disagree" in codes(reading) and len(reading.markers) == 2


def test_two_markers_that_agree_are_both_kept():
    camera = Camera(tilt=10)
    photo = empty_photo(camera)
    put_face(photo, camera, ellipse(40, 38), 3)
    put_marker(photo, camera, (32, 0, 0), 0)
    put_marker(photo, camera, (-32, 2, 0), 1)
    reading = read(photo).reading
    assert reading.accepted and [m.marker_id for m in reading.markers] == [0, 1]


def test_a_face_that_runs_out_of_the_photo_is_refused():
    camera = Camera()
    photo = empty_photo(camera)
    put_face(photo, camera, ellipse(60, 60), 3, at=(-45, 0, 0))
    put_marker(photo, camera, (0, 0, 0))
    assert "face_cut_off" in codes(read(photo).reading)


def test_a_partly_hidden_face_is_refused():
    photo = end_photo(ellipse(44, 44), marker_at=(34, 0, 0))
    cv2.rectangle(photo, (870, 590), (1020, 910), (96, 112, 100), -1)
    assert codes(read(photo).reading) & {"face_hidden", "outline_odd"}
    cv2.rectangle(photo, (690, 700), (1020, 1100), (96, 112, 100), -1)
    assert not read(photo).reading.accepted


def test_blurred_and_dark_photos_are_refused():
    photo = end_photo()
    assert "blurry" not in codes(read(photo).reading)
    assert "blurry" in codes(read(cv2.GaussianBlur(photo, (0, 0), 7)).reading)
    assert "too_dark" in codes(read((photo * 0.16).astype(np.uint8), tap=(750, 750)).reading) or "no_face" in codes(
        read((photo * 0.16).astype(np.uint8)).reading
    )


def test_a_small_face_is_refused():
    camera = Camera(distance_cm=300, focal_px=1000, size=(900, 900))
    assert "face_small" in codes(read(end_photo(ellipse(20, 20), camera=camera, marker_at=(21, 0, 0))).reading)


def test_an_empty_photo_has_no_face():
    camera = Camera()
    photo = empty_photo(camera)
    put_marker(photo, camera, (0, 0, 0))
    reading = read(photo).reading
    assert codes(reading) == {"no_face"} and reading.source == "none" and reading.size is None


def test_a_tap_picks_the_face_and_a_drawn_outline_is_measured_as_drawn():
    camera = Camera(size=(2100, 1500))
    photo = empty_photo(camera)
    put_face(photo, camera, ellipse(40, 40), 3, at=(-26, 0, 0))
    put_marker(photo, camera, (4, 0, 0))
    put_face(photo, camera, ellipse(26, 26), 4, at=(28, 0, 0))
    left, right = (1050 - 26 * 12, 750), (1050 + 28 * 12, 750)
    assert read(photo, tap=left).reading.size.area_cm == pytest.approx(40, rel=0.012)
    assert read(photo, tap=right).reading.size.area_cm == pytest.approx(26, rel=0.012)
    turn = np.linspace(0, 2 * math.pi, 12, endpoint=False)
    drawn = np.column_stack([right[0] + 13 * 12 * np.cos(turn), right[1] + 13 * 12 * np.sin(turn)])
    by_hand = read(photo, drawn=drawn.tolist()).reading
    assert by_hand.source == "drawn" and by_hand.size.area_cm == pytest.approx(26, rel=0.012)


def test_a_reading_survives_saving():
    reading = read(end_photo()).reading
    assert EndReading.model_validate_json(reading.model_dump_json()) == reading


# --- the phone ---------------------------------------------------------------------------------------------------


def test_a_known_lens_takes_the_bend_out():
    size_px = (1500, 1500)
    matrix = np.array([[1500.0, 0, 750], [0, 1500.0, 750], [0, 0, 1]])
    bend = np.array([0.18, 0.0, 0.0, 0.0, 0.0])
    camera = Camera(focal_px=1500, distance_cm=130)
    flat = end_photo(ellipse(60, 60), camera=camera, marker_at=(41, 0, 0))
    y, x = np.mgrid[0:1500, 0:1500].astype(np.float32)
    back = cv2.undistortPoints(np.stack([x.ravel(), y.ravel()], 1).reshape(-1, 1, 2), matrix, bend, P=matrix).reshape(1500, 1500, 2)
    bent = cv2.remap(flat, back[:, :, 0].astype(np.float32), back[:, :, 1].astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    lens = Lens("test", matrix, bend, size_px)
    without, with_lens = read(bent).reading.size.area_cm, read(bent, lens=lens).reading.size.area_cm
    assert abs(with_lens - 60) < 0.7 < abs(without - 60)


def test_a_lens_file_is_used_only_for_photos_of_its_shape(tmp_path):
    (tmp_path / "acme-x1-24mm.json").write_text('{"matrix": [[1,0,1],[0,1,1],[0,0,1]], "bend": [0,0,0,0,0], "size": [4000, 3000]}')
    (tmp_path / "broken.json").write_text("{")
    assert load_lens(tmp_path, "acme-x1-24mm", (2000, 1500)) is not None
    assert load_lens(tmp_path, "acme-x1-24mm", (1600, 900)) is None
    assert load_lens(tmp_path, "broken", (4000, 3000)) is None and load_lens(tmp_path, "unknown", (4000, 3000)) is None


def test_the_phone_is_read_from_the_photo(tmp_path):
    exif = Image.Exif()
    exif[0x010F], exif[0x0110] = "Acme", "X 1/Pro"
    exif.get_ifd(0x8769).update({0xA405: 24, 0x9003: "2026:12:20 09:15:30"})
    Image.new("RGB", (40, 30)).save(tmp_path / "a.jpg", exif=exif)
    camera = camera_of(tmp_path / "a.jpg")
    assert (camera.lens, camera.taken_at) == ("acme-x-1-pro-24mm", "2026-12-20T09:15:30")
    Image.new("RGB", (40, 30)).save(tmp_path / "b.jpg")
    assert camera_of(tmp_path / "b.jpg") == PhoneCamera() and lens_name("", "", None) == "unknown"
    (tmp_path / "c.jpg").write_bytes(b"not a photo")
    assert camera_of(tmp_path / "c.jpg") == PhoneCamera()


def test_standing_close_is_pointed_out():
    near = Camera(distance_cm=70, focal_px=1100, size=(1500, 1500))
    reading = read(end_photo(camera=near), camera=PhoneCamera("a", "b", 1100 * 36 / 1500)).reading
    assert "too_close" in codes(reading, "note") and reading.accepted
    assert error_per_cm(200) == 0.5
