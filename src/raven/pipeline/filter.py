"""The Filter interface of the pipe-and-filter pipeline (architecture §2.1, detailed design Figure 6)."""

from abc import ABC, abstractmethod


class Filter(ABC):
    @abstractmethod
    def process(self, items):
        """Take an iterable of items from the previous filter and yield the items for the next one."""
