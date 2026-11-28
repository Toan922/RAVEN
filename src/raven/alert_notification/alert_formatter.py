"""
AlertFormatter (detailed design Figure 8): turns an Alert into the Discord message (FR-10.2, NFR-07).
One class controls the alert layout: person count (with the drone's name when several share the channel), the time,
one line per person with their confidence and their own location in decimal degrees (NFR-06) with a map link,
and the frame with each detection boxed in red.
"""

import io
import time
from dataclasses import dataclass

import discord
from PIL import Image, ImageDraw

from raven.alert_notification.alert import LocationStatus

# people listed in one alert: Discord rejects embeds over 25 fields, and a rejected alert would retry forever
MAX_PEOPLE_LISTED = 10


@dataclass
class DiscordMessage:
    embed: discord.Embed
    file: discord.File | None = None


def alert_people(alert) -> list[dict]:
    """
    The people in an alert, numbered from 1 by confidence (highest first), so the numbers in the embed match.
    Each: {"number", "box": [x1, y1, x2, y2], "confidence", "location": {"latitude", "longitude"} or None,
    "status": "estimated" | "approximate" | "unavailable"} (FR-08, FR-09).
    """
    pairs = sorted(zip(alert.detections, alert.locations), key=lambda pair: pair[0].confidence, reverse=True)
    return [{
        "number": number,
        "box": detection.box.as_list(),
        "confidence": detection.confidence,
        "location": location.coordinates(),
        "status": location.status.value,
    } for number, (detection, location) in enumerate(pairs, start=1)]


class AlertFormatter:
    def format(self, alert) -> DiscordMessage:
        """The embed and the frame image with the boxes drawn (FR-10.2). Raises if the frame can't be read."""
        buffer = io.BytesIO()
        self.render_boxes(alert).save(buffer, "PNG")
        buffer.seek(0)
        return DiscordMessage(embed=self.embed(alert), file=discord.File(fp=buffer, filename="image.png"))

    @staticmethod
    def render_boxes(alert):
        """The saved frame with a red box around each person. Frames saved encrypted are decrypted in memory."""
        from raven.backend.vault import read_bytes

        image = Image.open(io.BytesIO(read_bytes(alert.frame_path))).convert("RGB")
        draw = ImageDraw.Draw(image)
        for detection in alert.detections:
            draw.rectangle(detection.box.as_list(), outline="red", width=max(3, image.width // 400))
        return image

    @staticmethod
    def embed(alert) -> discord.Embed:
        title = f"{len(alert.detections)} Human(s) Detected"
        if alert.drone:
            title = f"{alert.drone}: {title}"
        embed = discord.Embed(
            title=title,
            description=f"At Time: {time.strftime('%H:%M:%S', time.localtime(alert.detected_at))}",
            color=discord.Color.red(),
        )
        people = alert_people(alert)
        for person in people[:MAX_PEOPLE_LISTED]:
            location = person["location"]
            if location is None:
                value = "Location unavailable"
            else:
                latitude, longitude = location["latitude"], location["longitude"]
                maps_url = f"https://www.google.com/maps/search/?api=1&query={latitude},{longitude}"
                value = f"{latitude:.5f}, {longitude:.5f} · [Open in Google Maps]({maps_url})"
                if person["status"] == LocationStatus.APPROXIMATE.value:
                    value = f"Approximate (drone position): {value}"
            embed.add_field(name=f"Person {person['number']} · Human · {person['confidence']:.2f}", value=value,
                            inline=False)
        if len(people) > MAX_PEOPLE_LISTED:
            embed.add_field(name="More people", value=f"+{len(people) - MAX_PEOPLE_LISTED} more in the image",
                            inline=False)
        embed.set_image(url="attachment://image.png")
        return embed
