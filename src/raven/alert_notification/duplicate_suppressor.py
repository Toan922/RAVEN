"""
DuplicateSuppressor (detailed design Figure 8): Suppress Duplicate Alerts (FR-12). Tells whether an alert shows
people already alerted, without inspecting or loading frame images.

- RecentPeople: by each person's estimated ground position (from the Geotagger). Works while the drone moves.
- scenes_are_similar: by person boxes in the image. The fallback when some person has no estimated ground position
  (e.g. no telemetry), since boxes shift with the camera and only match while the drone hovers.
"""

import math

from raven.alert_notification.alert import LocationStatus
from raven.alert_notification.geotagger import METRES_PER_DEGREE

# Each person's box must overlap a previous box by at least this intersection-over-union.
# Lower values tolerate more movement; higher values require closer matches.
DEFAULT_IOU_THRESHOLD = 0.5

# FR-12: a person already alerted isn't alerted again while they stay in view; they're forgotten once unseen
# for this long. Without ground positions it's also the minimum time between two alerts from a drone.
WINDOW_SEC = 10

# Two ground positions this close are taken as the same person. Covers geotag error and telemetry up to
# 2 s old (FR-06); people this close together are still told apart by count, since each match is one-to-one.
MATCH_RADIUS_M = 25.0

# default minimum seconds between two alerts from one drone when people can be told apart by ground position:
# only protects the Discord channel from bursts, so a new person waits at most this long (NFR-03: 5 s)
COOLDOWN_SECONDS = 2


def _one_to_one(candidates):
    """
    candidates[i] lists the previous items that current item i may be. Return {previous index: current index}
    pairing as many current items as possible, each previous item at most once.
    """
    matched = {}

    def find_match(index, visited):
        for previous_index in candidates[index]:
            if previous_index in visited:
                continue
            visited.add(previous_index)
            # Reassign an earlier match if needed, so crowded items are order-independent.
            if previous_index not in matched or find_match(matched[previous_index], visited):
                matched[previous_index] = index
                return True
        return False

    for index in range(len(candidates)):
        find_match(index, set())
    return matched


def box_iou(box, previous_box):
    """Return intersection area / union area for two [x1, y1, x2, y2] boxes."""
    x1, y1, x2, y2 = box
    px1, py1, px2, py2 = previous_box
    intersection = max(0, min(x2, px2) - max(x1, px1)) * max(
        0, min(y2, py2) - max(y1, py1)
    )
    area = max(0, x2 - x1) * max(0, y2 - y1)
    previous_area = max(0, px2 - px1) * max(0, py2 - py1)
    union = area + previous_area - intersection
    return intersection / union if union > 0 else 0.0


def scenes_are_similar(boxes, previous_boxes, iou_threshold=DEFAULT_IOU_THRESHOLD):
    """
    Require the same person count and a distinct overlapping match for every box.
    Boxes use the HumanDetected.bounding_boxes format. Order and confidence are ignored.
    Empty scenes match each other; a zero-area box never matches.
    """
    if not 0 < iou_threshold <= 1:
        raise ValueError("iou_threshold must be greater than 0 and at most 1")
    if len(boxes) != len(previous_boxes):
        return False

    candidates = [
        [
            j for j, previous in enumerate(previous_boxes)
            if box_iou(box["box_xyxy"], previous["box_xyxy"]) >= iou_threshold
        ]
        for box in boxes
    ]
    return len(_one_to_one(candidates)) == len(boxes)


def distance_m(location, other):
    """Metres between two {"latitude", "longitude"} points (flat-earth approximation, fine within a few km)."""
    north = (location["latitude"] - other["latitude"]) * METRES_PER_DEGREE
    east = (location["longitude"] - other["longitude"]) * METRES_PER_DEGREE * math.cos(math.radians(location["latitude"]))
    return math.hypot(north, east)


class RecentPeople:
    """
    People already alerted for one drone, by ground position. A person is forgotten once they go unseen for
    window_s; every sighting restarts their window, so someone in view the whole time is never alerted twice.
    """

    def __init__(self, window_s, radius_m=MATCH_RADIUS_M):
        self.window_s = window_s
        self.radius_m = radius_m
        self._people = []   # {"location": {"latitude", "longitude"}, "seen": time last seen}

    def new_people(self, locations, now):
        """
        Return the locations that aren't a known person. Known people found in locations are marked seen at now.
        """
        self._people = [person for person in self._people if now - person["seen"] <= self.window_s]
        candidates = [
            [j for j, person in enumerate(self._people) if distance_m(location, person["location"]) <= self.radius_m]
            for location in locations
        ]
        matched = _one_to_one(candidates)
        for j in matched:
            self._people[j]["seen"] = now
        known = set(matched.values())
        return [location for i, location in enumerate(locations) if i not in known]

    def remember(self, locations, now):
        """Add people who were just alerted."""
        self._people += [{"location": dict(location), "seen": now} for location in locations]


class DuplicateSuppressor:
    """
    Decides which alerts are duplicates (FR-12). Each drone has its own state (alerts from a single feed all
    have drone ""), so one busy drone can't hide another drone's sightings.

    - Every person has an estimated ground position: the alert is a duplicate when every person is a known
      one (RecentPeople), or a new person comes within the cooldown since the drone's last alert; the next
      frame then alerts for them.
    - Otherwise: WINDOW_SEC (or the cooldown, if longer) must pass since the drone's last alert, and after it only
      a scene that changed from the last alert (scenes_are_similar) alerts. A gap of more than WINDOW_SEC
      between the drone's detections re-arms the comparison.

    Call is_duplicate(alert) for every alert, in time order, then record(alert) once a non-duplicate is queued.
    """

    def __init__(self, cooldown=COOLDOWN_SECONDS):
        self.cooldown = cooldown
        # per drone: the people already alerted, when the last alert was queued, its boxes, and the last detection
        self.recent: dict[str, RecentPeople] = {}
        self.last_alert_times: dict[str, float] = {}
        self.last_alert_boxes: dict[str, list] = {}
        self.last_detection_times: dict[str, float] = {}
        # the new people found by is_duplicate, remembered by record
        self._new_people: dict[str, list] = {}

    def is_duplicate(self, alert) -> bool:
        drone, now = alert.drone, alert.detected_at

        # a gap in this drone's detections re-arms the box comparison, so people returning to the same
        # positions can trigger another alert
        last_detection = self.last_detection_times.get(drone)
        if last_detection is not None and now - last_detection > WINDOW_SEC:
            self.last_alert_boxes.pop(drone, None)
        self.last_detection_times[drone] = now

        if alert.locations and all(l.status == LocationStatus.ESTIMATED for l in alert.locations):
            people = self.recent.setdefault(drone, RecentPeople(WINDOW_SEC))
            new = people.new_people([l.coordinates() for l in alert.locations], now)
            # a new person held back by the cooldown stays new, so the next frame alerts for them
            if not new or not self._cooled_down(drone, now, self.cooldown):
                return True
            self._new_people[alert.alert_id] = new
            return False

        if not self._cooled_down(drone, now, max(self.cooldown, WINDOW_SEC)):
            return True
        previous = self.last_alert_boxes.get(drone)
        return previous is not None and scenes_are_similar(_boxes(alert), previous)

    def record(self, alert):
        """The alert was queued: remember its people, start the cooldown, and keep its boxes for comparison."""
        drone, now = alert.drone, alert.detected_at
        new = self._new_people.pop(alert.alert_id, None)
        if new:
            self.recent.setdefault(drone, RecentPeople(WINDOW_SEC)).remember(new, now)
        # the cooldown starts when queued, not when sent, or every frame during an outage would queue another alert
        self.last_alert_times[drone] = now
        self.last_alert_boxes[drone] = _boxes(alert)

    def _cooled_down(self, drone, now, cooldown) -> bool:
        last = self.last_alert_times.get(drone)
        return last is None or now - last >= cooldown


def _boxes(alert) -> list[dict]:
    return [{"box_xyxy": d.box.as_list()} for d in alert.detections]
