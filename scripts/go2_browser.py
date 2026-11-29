"""Shared Viser velocity controls for Go2 playback."""

from threading import Lock

import numpy as np
import viser


COMMAND_LIMITS = np.array([[-2.0, 2.0], [-1.0, 1.0], [-2.0, 2.0]])


class BrowserCommandController:
  def __init__(self, label: str = "Go2 CTS", port: int = 8080) -> None:
    self.server = viser.ViserServer(label=label, port=port)
    self._lock = Lock()
    labels = ("Forward speed (m/s)", "Lateral speed (m/s)", "Turn speed (rad/s)")
    with self.server.gui.add_folder("Go2 Control"):
      self._sliders = [
        self.server.gui.add_slider(
          axis, min=float(lo), max=float(hi), step=0.05, initial_value=0.0
        )
        for axis, (lo, hi) in zip(labels, COMMAND_LIMITS, strict=True)
      ]
      stop_button = self.server.gui.add_button("Stop")

    @stop_button.on_click
    def _(_) -> None:
      self.stop()

  def stop(self) -> None:
    with self._lock:
      for slider in self._sliders:
        slider.value = 0.0

  def read(self) -> np.ndarray:
    with self._lock:
      command = np.array([slider.value for slider in self._sliders], dtype=np.float32)
    np.nan_to_num(command, copy=False, nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(command, COMMAND_LIMITS[:, 0], COMMAND_LIMITS[:, 1], out=command)

  def close(self) -> None:
    self.server.stop()
