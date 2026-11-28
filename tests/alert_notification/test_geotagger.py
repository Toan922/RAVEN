"""alert_notification/geotagger.py: ground position of detected people (FR-08, FR-09)."""
import math

from raven.alert_notification.alert import LocationStatus
from raven.alert_notification.duplicate_suppressor import distance_m
from raven.alert_notification.geotagger import Geotagger
from raven.pipeline.entities import Detection

TELEMETRY = {"latitude": 47.411, "longitude": 10.282, "altitude_agl_m": 85.0, "heading_deg": 0.0,
             "camera_depression_deg": 50.0}


def person(xyxy, confidence=0.9):
    return Detection.from_xyxy(xyxy, confidence)


def test_geotagger_estimates_ground_position_ahead_of_the_drone():
    location = Geotagger().locate(TELEMETRY, person([310, 246, 330, 266]), 640, 512)   # the middle of the frame
    assert location.status == LocationStatus.ESTIMATED
    north = (location.latitude - TELEMETRY["latitude"]) * 111_320
    assert math.isclose(north, 85 / math.tan(math.radians(50)), rel_tol=0.02)
    assert abs(location.longitude - TELEMETRY["longitude"]) < 1e-6
    assert location.to_decimal_degrees() == f"{location.latitude:.5f}, {location.longitude:.5f}"   # NFR-06


def test_geotagger_falls_back_to_drone_position_then_unavailable():
    geotagger = Geotagger()
    position_only = geotagger.locate({"latitude": 1.0, "longitude": 2.0}, person([0, 0, 10, 10]), 640, 512)
    assert (position_only.coordinates(), position_only.status) == ({"latitude": 1.0, "longitude": 2.0},
                                                                   LocationStatus.APPROXIMATE)
    level_camera = dict(TELEMETRY, camera_depression_deg=0.0)     # the ray never reaches the ground nearby
    assert geotagger.locate(level_camera, person([310, 0, 330, 20]), 640, 512).status == LocationStatus.APPROXIMATE
    assert geotagger.locate(TELEMETRY, person([0, 0, 10, 10]), 0, 0).status == LocationStatus.APPROXIMATE   # no size
    missing = geotagger.locate(None, person([0, 0, 10, 10]), 640, 512)
    assert (missing.coordinates(), missing.status, missing.to_decimal_degrees()) == (
        None, LocationStatus.UNAVAILABLE, "unavailable")


def test_a_still_person_keeps_their_position_while_the_drone_moves():
    # FR-12 tells people apart by these positions, so a still person must keep about the same one
    # while the drone flies toward them (here 5 m north, one frame at 5 m/s).
    vfov = 2 * math.atan(math.tan(math.radians(22.5)) * 512 / 640)

    def row_for(forward_m):   # the frame row where a person forward_m ahead of the drone appears
        down = math.atan(85 / forward_m) - math.radians(50)
        return (math.tan(down) / math.tan(vfov / 2) + 1) * 256

    seen = []
    for drone_north in (0.0, 5.0):
        telemetry = dict(TELEMETRY, latitude=TELEMETRY["latitude"] + drone_north / 111_320)
        y = row_for(80.0 - drone_north)
        location = Geotagger().locate(telemetry, person([310, y - 8, 330, y + 8]), 640, 512)
        assert location.status == LocationStatus.ESTIMATED
        seen.append(location.coordinates())
    assert distance_m(*seen) < 1.0
