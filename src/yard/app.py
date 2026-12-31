"""The yard put together: database, photos, background work, the enrolled faces, the logs and the trucks."""

from __future__ import annotations

import logging
from pathlib import Path
import threading
from typing import Any, Callable

from src.schemas import AppConfig
from src.storage import RecordStore
from src.yard.database import YardDatabase
from src.yard.dispatch import Dispatch
from src.yard.gallery import Gallery
from src.yard.inventory import Inventory
from src.yard.jobs import Jobs
from src.yard.photos import PhotoStore
from src.yard.reports import Reports
from src.yard.study import Study

logger = logging.getLogger(__name__)


class Yard:
    """One per app. Nothing is opened or loaded until it is first used."""

    def __init__(self, config: AppConfig, store: RecordStore, detector: Callable[[], Any], root: Path) -> None:
        self.db = YardDatabase(store)
        self.photos = PhotoStore(root / config.paths.outputs_dir / config.yard.photos_dir)
        self.jobs = Jobs(self.db, before=self.ready)
        self.gallery = Gallery(lambda fingerprint_id: self.inventory.fetch(fingerprint_id))
        self.inventory = Inventory(config, self.db, self.photos, self.jobs, self.gallery, detector, root)
        self.dispatch = Dispatch(self.inventory)
        self.reports = Reports(self.db)
        self.study = Study(self.inventory)
        self._start = threading.Lock()
        self._started = False

    def ready(self) -> "Yard":
        """Load the enrolled faces, once."""
        with self._start:
            if not self._started:
                count = self.inventory.load_gallery()
                logger.info("The yard is ready with %d enrolled faces", count)
                self._started = True
        return self

    def start(self) -> None:
        """Start the background work. It waits by itself when the database is not there yet."""
        self.jobs.start()

    def stop(self) -> None:
        self.jobs.stop()
