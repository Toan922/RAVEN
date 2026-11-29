"""
Detections for the geotag and Discord test cases: a drone at 85 m with its camera 50 degrees down, and people
standing at fixed ground positions, seen in a 640x512 frame as the drone hovers or flies north.
"""
import math

import numpy as np

from raven.console import vault
from raven.event_bus.events import HumanDetected
from raven.pipeline.entities import Detection

WIDTH, HEIGHT = 640, 512
DRONE = {"latitude": 32.98, "longitude": -96.75, "altitude_agl_m": 85.0, "heading_deg": 0.0,
         "camera_depression_deg": 50.0}
METRES_PER_DEGREE = 111_320.0
VFOV = 2 * math.atan(math.tan(math.radians(22.5)) * HEIGHT / WIDTH)


def frame_file(folder):
    """A saved frame for the alerts to show (the Discord message attaches it)."""
    path = folder / "frame.jpg"
    if not path.exists():
        vault.write_image(path, np.full((HEIGHT, WIDTH, 3), 60, np.uint8))
    return str(path)


def box_for(forward_m, x=320):
    """The 16 px box of a person forward_m ahead of the drone, centred at column x (straight ahead at 320)."""
    down = math.atan(DRONE["altitude_agl_m"] / forward_m) - math.radians(DRONE["camera_depression_deg"])
    y = (math.tan(down) / math.tan(VFOV / 2) + 1) * HEIGHT / 2
    return [x - 8, y - 8, x + 8, y + 8]


def seen(folder, t, people, drone_north_m=0.0, telemetry=True, drone="Drone 1"):
    """
    A HumanDetected at time t for people given as ground metres north of the drone's start point (all on its
    centre line), seen by the drone after flying drone_north_m north.
    """
    row = dict(DRONE, latitude=DRONE["latitude"] + drone_north_m / METRES_PER_DEGREE) if telemetry else None
    detections = [Detection.from_xyxy(box_for(north - drone_north_m), 0.9) for north in people]
    return HumanDetected(session_id="s1", frame_path=frame_file(folder), frame_index=int(t * 10), timestamp=t,
                         telemetry=row, detections=detections, drone=drone, frame_width=WIDTH, frame_height=HEIGHT)
