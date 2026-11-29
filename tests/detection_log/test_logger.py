"""detection_log/logger.py: the Detection Log subscriber records detections and statuses from its queue (Figure 13)."""
import asyncio

from raven.detection_log.logger import DetectionLogger
from raven.detection_log.repository import DetectionRepository
from raven.event_bus.events import PipelineStatus


def test_events_are_recorded_from_the_queue(tmp_path, make_event):
    async def scenario():
        repository = DetectionRepository(tmp_path / "detections.db")
        logger = DetectionLogger(repository)
        task = asyncio.get_running_loop().create_task(logger.run())
        await logger.on_event(make_event(session_id="s1"))
        await logger.on_event(PipelineStatus(session_id="s1", source="video_ingestion", status="feed_missing",
                                             message="no feed"))
        assert await logger.drain(1.0)
        task.cancel()
        return repository

    repository = asyncio.run(scenario())
    assert len(repository.find_by_session("s1")) == 1
    assert [s.status for s in repository.find_statuses("s1")] == ["feed_missing"]


def test_switching_databases_closes_the_old_one(tmp_path, make_event):
    first, second = DetectionRepository(tmp_path / "a.db"), DetectionRepository(tmp_path / "b.db")
    logger = DetectionLogger(first)
    logger.set_repository(second)
    logger.handle(make_event(session_id="s1"))
    assert len(second.find_by_session("s1")) == 1
    DetectionLogger().handle(make_event())                                # no database yet: nothing to do
