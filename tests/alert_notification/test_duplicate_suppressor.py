"""alert_notification/duplicate_suppressor.py: box matching (scenes_are_similar), the FR-12 fallback."""

from raven.alert_notification.alert import Alert, GeoLocation, LocationStatus
from raven.alert_notification.duplicate_suppressor import (COOLDOWN_SECONDS, MATCH_RADIUS_M, WINDOW_SEC,
                                                           DuplicateSuppressor, scenes_are_similar)
from raven.pipeline.entities import Detection


def box(x, y=0, width=20, height=40, confidence=0.9):
    return {"box_xyxy": [x, y, x + width, y + height], "confidence": confidence}


def test_five_people_with_jitter_and_reordered_detections_are_similar():
    previous = [box(x, y) for x, y in [(0, 0), (40, 0), (80, 0), (0, 80), (40, 80)]]
    current = [box(x + 1, y - 1, confidence=0.6)
               for x, y in [(40, 80), (0, 0), (0, 80), (80, 0), (40, 0)]]

    assert scenes_are_similar(current, previous)
    assert scenes_are_similar(previous, current)


def test_one_moved_person_or_changed_count_is_a_new_scene():
    previous = [box(0), box(40), box(80), box(120), box(160)]

    assert not scenes_are_similar(previous[:-1] + [box(240)], previous)
    assert not scenes_are_similar(previous[:-1], previous)
    assert not scenes_are_similar(previous + [box(240)], previous)


def test_each_person_requires_a_separate_match():
    assert not scenes_are_similar([box(0), box(0)], [box(0), box(60)])


def test_crowded_boxes_find_a_full_match_instead_of_greedy_pairing():
    # The first current box can match either previous box. The second can only
    # match the first previous box, so a greedy first-choice match would fail.
    previous = [box(0, width=10, height=10), box(4, width=10, height=10)]
    current = [box(2, width=10, height=10), box(0, width=10, height=10)]

    assert scenes_are_similar(current, previous)
    assert scenes_are_similar(previous, current)


def test_empty_scenes_and_iou_threshold_boundary():
    assert scenes_are_similar([], [])
    assert not scenes_are_similar([], [box(0)])
    assert not scenes_are_similar([box(0)], [])

    previous = [box(0, width=30)]
    current = [box(10, width=30)]  # Intersection / union is exactly 0.5.
    assert scenes_are_similar(current, previous, iou_threshold=0.5)
    assert not scenes_are_similar(current, previous, iou_threshold=0.51)
    assert scenes_are_similar(previous, previous, iou_threshold=1.0)


def test_invalid_iou_thresholds_are_rejected():
    for threshold in (0, -0.1, 1.01):
        try:
            scenes_are_similar([box(0)], [box(0)], iou_threshold=threshold)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Accepted invalid IoU threshold {threshold}")



# ---------------------------------------------------------------- DuplicateSuppressor (FR-12)

def make_alert(timestamp, people, drone=""):
    """people: (pixel x, metres north of a start point or None when the person has no ground position)."""
    detections, locations = [], []
    for x, north in people:
        detections.append(Detection.from_xyxy([x, 0, x + 30, 40], 0.9))
        if north is None:
            locations.append(GeoLocation(None, None, LocationStatus.UNAVAILABLE))
        else:
            locations.append(GeoLocation(32.0 + north / 111_320, -96.0, LocationStatus.ESTIMATED))
    return Alert(alert_id=f"{drone}{timestamp}", session_id="", frame_path="x.jpg", detected_at=timestamp,
                 confidence=0.9, detections=detections, locations=locations, drone=drone)


def unplaced(timestamp, positions=(0,), drone=""):
    return make_alert(timestamp, [(x, None) for x in positions], drone)


def placed(timestamp, people, drone=""):
    return make_alert(timestamp, people, drone)


def run(suppressor, alerts):
    """Feed alerts in order like AlertNotifier does; returns the times of the ones queued."""
    queued = []
    for alert in alerts:
        if not suppressor.is_duplicate(alert):
            suppressor.record(alert)
            queued.append((alert.drone, alert.detected_at) if alert.drone else alert.detected_at)
    return queued


def test_design_constants():
    assert (WINDOW_SEC, MATCH_RADIUS_M) == (10, 25.0)


def test_continuously_observed_scene_stays_suppressed_after_the_window():
    alerts = [unplaced(t, (0, 60, 120, 180, 240)) for t in range(3 * WINDOW_SEC + 1)]
    assert run(DuplicateSuppressor(), alerts) == [0]


def test_scene_seen_during_the_window_can_alert_once_it_expires():
    alerts = [unplaced(0), unplaced(1, (100,)), unplaced(WINDOW_SEC, (100,))]
    assert run(DuplicateSuppressor(), alerts) == [0, WINDOW_SEC]


def test_gradual_movement_is_compared_with_the_last_alert():
    # adjacent frames overlap strongly, but movement away from the alert's position eventually passes 0.5 IoU
    assert run(DuplicateSuppressor(), [unplaced(t, (t,)) for t in range(0, 15, 2)]) == [0, 12]


def test_changed_person_count_alerts_after_the_window():
    assert run(DuplicateSuppressor(), [unplaced(0), unplaced(WINDOW_SEC, (0, 60))]) == [0, WINDOW_SEC]


def test_quiet_gap_rearms_the_scene_but_the_exact_boundary_does_not():
    returning = 3 * WINDOW_SEC + 1
    alerts = [unplaced(0), unplaced(WINDOW_SEC), unplaced(2 * WINDOW_SEC), unplaced(returning)]
    assert run(DuplicateSuppressor(), alerts) == [0, returning]


def test_drones_keep_separate_scenes():
    # drone B isn't compared with drone A's alert, and A detecting nonstop doesn't keep B's scene from re-arming
    returning = 3 * WINDOW_SEC + 1
    alerts = [unplaced(0, drone="A"), unplaced(0, drone="B")]
    alerts += [unplaced(t, drone="A") for t in range(1, 3 * WINDOW_SEC + 1)]
    alerts.append(unplaced(returning, drone="B"))
    assert run(DuplicateSuppressor(), alerts) == [("A", 0), ("B", 0), ("B", returning)]


def test_same_person_alerts_once_while_the_drone_flies_over():
    # the box moves ~45 px a frame (drone at 5 m/s), but the ground position only wobbles by a few metres
    alerts = [placed(t, [(20 + 45 * t, (-1) ** t * 3)]) for t in range(14)]
    assert run(DuplicateSuppressor(), alerts) == [0]


def test_tc32_new_person_alerts_once_the_short_cooldown_passes():
    # person B shows up 1 s after A's alert: held back by the 2 s cooldown, then alerted on the next frame
    alerts = [placed(t, [(300, 0)] + ([(100, 200)] if t >= 1 else [])) for t in range(6)]
    assert run(DuplicateSuppressor(), alerts) == [0, COOLDOWN_SECONDS]


def test_people_standing_together_are_counted_separately():
    alerts = [placed(0, [(300, 0)]), placed(COOLDOWN_SECONDS, [(300, 0), (320, 3)])]
    assert run(DuplicateSuppressor(), alerts) == [0, COOLDOWN_SECONDS]


def test_person_is_forgotten_only_after_the_window_unseen():
    returning = 3 * WINDOW_SEC + 1
    alerts = [placed(0, [(300, 0)]), placed(WINDOW_SEC, [(300, 0)]), placed(2 * WINDOW_SEC, [(300, 0)]),
              placed(returning, [(300, 0)])]
    assert run(DuplicateSuppressor(), alerts) == [0, returning]


def test_frame_without_ground_positions_falls_back_to_the_window():
    alerts = [placed(0, [(300, 0)]), unplaced(COOLDOWN_SECONDS, (100,)), unplaced(WINDOW_SEC, (100,))]
    assert run(DuplicateSuppressor(), alerts) == [0, WINDOW_SEC]


def test_a_duplicate_never_records_anything():
    suppressor = DuplicateSuppressor()
    run(suppressor, [placed(0, [(300, 0)])])
    assert suppressor.is_duplicate(placed(1, [(300, 0)]))
    assert suppressor._new_people == {}
