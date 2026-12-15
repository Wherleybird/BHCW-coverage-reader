import cv2
import numpy as np
import pytest

from src.video.camera import (FIELD_W, HASH_LEFT, HASH_RIGHT, fit_homography, line_fix, parse_label, project,
                              reprojection_error)


def test_parse_label_own_and_opponent_half():
    # Offense LAC moving left on screen: the top of the screen is the offense's right (low y)
    assert parse_label("LAC 10 top", "LAC", "left") == (20.0, HASH_RIGHT)
    assert parse_label("own 10 bottom", "LAC", "left") == (20.0, HASH_LEFT)
    assert parse_label("BUF 30 top", "LAC", "left") == (80.0, HASH_RIGHT)
    assert parse_label("50 bottom sideline", "LAC", "left") == (60.0, FIELD_W)
    assert parse_label("LAC goal top", "LAC", "left") == (10.0, HASH_RIGHT)


def test_parse_label_direction_flips_top_and_bottom():
    assert parse_label("LAC 10 top", "LAC", "right")[1] == HASH_LEFT
    assert parse_label("LAC 10 top sideline", "LAC", "right")[1] == FIELD_W


@pytest.mark.parametrize("bad", ["", "LAC 10", "LAC 60 top", "10 top", "LAC ten top"])
def test_parse_label_rejects_bad_labels(bad):
    with pytest.raises(ValueError):
        parse_label(bad, "LAC", "left")


def synthetic_field(H, shape=(360, 640)):
    """Green frame with white yard lines, hash marks and sidelines painted through H."""
    img = np.full((*shape, 3), (40, 110, 50), np.uint8)
    for x in range(10, 111, 5):
        a, b = project(H, [(x, 0), (x, FIELD_W)])
        cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), (255, 255, 255), 2, cv2.LINE_AA)
    for hy in (0.0, FIELD_W):
        a, b = project(H, [(0, hy), (120, hy)])
        cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), (255, 255, 255), 2, cv2.LINE_AA)
    for x in range(11, 110):
        if x % 5:
            for hy in (HASH_RIGHT, HASH_LEFT):
                a, b = project(H, [(x - 0.3, hy), (x + 0.3, hy)])
                cv2.line(img, tuple(np.int32(a)), tuple(np.int32(b)), (255, 255, 255), 2, cv2.LINE_AA)
    return img


def true_H():
    field = [(15, HASH_RIGHT), (35, HASH_RIGHT), (15, HASH_LEFT), (35, HASH_LEFT)]
    pix = [(520, 140), (150, 180), (570, 200), (190, 245)]
    return fit_homography(field, pix)


def test_fit_homography_reprojects_its_points():
    field = [(15, HASH_RIGHT), (35, HASH_RIGHT), (15, HASH_LEFT), (35, HASH_LEFT), (25, HASH_RIGHT)]
    H = true_H()
    pix = project(H, field)
    assert reprojection_error(fit_homography(field, pix), field, pix) < 1e-3


def test_line_fix_recovers_camera_from_a_rough_guess():
    H = true_H()
    frame = synthetic_field(H)
    # Rough guess: the true camera shifted 6 px right and 4 px down
    guess = np.array([[1, 0, 6], [0, 1, 4], [0, 0, 1]], float) @ H
    fixed = line_fix(frame, guess)
    assert fixed is not None
    probe = [(20, 26.7), (30, 10), (25, 45)]
    assert np.abs(project(fixed, probe) - project(H, probe)).max() < 1.5
