# get from https://github.com/D2I-Group/awesome-vision-time-series/blob/main/src/time2img/utils/plotter.py

#!/usr/bin/env python
from abc import ABC, abstractmethod

class TimeSeriesPlotter(ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def plot(self, x, **kwargs):
        pass