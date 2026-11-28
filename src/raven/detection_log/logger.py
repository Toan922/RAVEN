"""
DetectionLogger (detailed design Figures 9 and 13): the Detection Log subscriber on the Detection Event Bus
(architecture §2.2). Records every HumanDetected and PipelineStatus in the DetectionRepository, from its own queue,
so a slow disk never holds up the bus or the pipeline.
"""

from raven.event_bus.events import HumanDetected, PipelineStatus
from raven.event_bus.subscriber import QueuedSubscriber


class DetectionLogger(QueuedSubscriber):
    def __init__(self, repository=None):
        super().__init__()
        self.repository = repository

    def set_repository(self, repository):
        """Log to another database from now on (the console's frames folder changed). Call on the bus thread."""
        old, self.repository = self.repository, repository
        if old is not None and old is not repository:
            old.close()

    def handle(self, event):
        if self.repository is None:
            return
        if isinstance(event, HumanDetected):
            self.repository.save_detection(event)
        elif isinstance(event, PipelineStatus):
            self.repository.save_status(event)
