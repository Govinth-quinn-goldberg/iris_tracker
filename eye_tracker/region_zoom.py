"""
Fixed-Quadrant Desktop Zoom Module for Iris Tracker
====================================================
Uses the native Windows Magnification API (Magnification.dll) via ctypes to
magnify a locked screen quadrant (2.0x) to fill the entire monitor.

States:
  - NORMAL      : Original desktop, 4 fixed logical quadrants, normal cursor.
  - ZOOM_ACTIVE : Selected quadrant fills the monitor (fixed, no auto-pan),
                  gaze coordinates mapped to actual desktop coordinates.
  - ZOOM_EXIT   : Restores original desktop (1.0x) and normal cursor mapping,
                  then returns to NORMAL.
"""

import ctypes
from ctypes import wintypes
import sys
import time

import numpy as np


# Fixed 4-Quadrant Region IDs
REGION_TOP_LEFT = 1
REGION_TOP_RIGHT = 2
REGION_BOTTOM_LEFT = 3
REGION_BOTTOM_RIGHT = 4

REGION_NAMES = {
    REGION_TOP_LEFT: "Top-Left",
    REGION_TOP_RIGHT: "Top-Right",
    REGION_BOTTOM_LEFT: "Bottom-Left",
    REGION_BOTTOM_RIGHT: "Bottom-Right",
}

# Zoom States
STATE_NORMAL = "NORMAL"
STATE_ZOOM_LEVEL_1 = "ZOOM_LEVEL_1"
STATE_ZOOM_LEVEL_2 = "ZOOM_LEVEL_2"
STATE_EXIT = "EXIT"

# Two predefined zoom levels:
#   Level 1 (2.0x): Exactly 1/4 of the screen (full quadrant)
#   Level 2 (3.0x): Enhanced sub-quadrant zoom clamped inside the locked quadrant
ZOOM_LEVEL_1_FACTOR = 2.0
ZOOM_LEVEL_2_FACTOR = 3.0


class RegionDetector:
    """
    Divides the monitor into four fixed logical quadrants:
      Region 1: (0, 0)     to (W/2, H/2)
      Region 2: (W/2, 0)   to (W, H/2)
      Region 3: (0, H/2)   to (W/2, H)
      Region 4: (W/2, H/2) to (W, H)
    Uses spatial hysteresis and a brief dwell threshold to prevent boundary jitter.
    """

    def __init__(self, screen_w, screen_h, hysteresis_px=35.0, dwell_sec=0.15):
        self.screen_w = max(1, int(screen_w))
        self.screen_h = max(1, int(screen_h))
        self.hysteresis_px = float(hysteresis_px)
        self.dwell_sec = float(dwell_sec)

        self.current_region = REGION_TOP_LEFT
        self._candidate_region = None
        self._candidate_since = 0.0

    def update_resolution(self, screen_w, screen_h):
        """Update screen dimensions if display resolution changes."""
        self.screen_w = max(1, int(screen_w))
        self.screen_h = max(1, int(screen_h))

    def get_quadrant_bounds(self, region_id):
        """Return (x0, y0, x1, y1) desktop pixel bounds for the given quadrant."""
        mid_x = self.screen_w // 2
        mid_y = self.screen_h // 2
        if region_id == REGION_TOP_LEFT:
            return (0, 0, mid_x, mid_y)
        if region_id == REGION_TOP_RIGHT:
            return (mid_x, 0, self.screen_w, mid_y)
        if region_id == REGION_BOTTOM_LEFT:
            return (0, mid_y, mid_x, self.screen_h)
        return (mid_x, mid_y, self.screen_w, self.screen_h)

    def get_quadrant_origin(self, region_id):
        """Return the top-left desktop (xOffset, yOffset) for the given quadrant."""
        x0, y0, _, _ = self.get_quadrant_bounds(region_id)
        return (x0, y0)

    def _classify_with_hysteresis(self, x, y):
        mid_x = self.screen_w * 0.5
        mid_y = self.screen_h * 0.5
        hyst = self.hysteresis_px

        was_right = self.current_region in (REGION_TOP_RIGHT, REGION_BOTTOM_RIGHT)
        was_bottom = self.current_region in (REGION_BOTTOM_LEFT, REGION_BOTTOM_RIGHT)

        is_right = (x >= (mid_x - hyst)) if was_right else (x > (mid_x + hyst))
        is_bottom = (y >= (mid_y - hyst)) if was_bottom else (y > (mid_y + hyst))

        if not is_bottom and not is_right:
            return REGION_TOP_LEFT
        if not is_bottom and is_right:
            return REGION_TOP_RIGHT
        if is_bottom and not is_right:
            return REGION_BOTTOM_LEFT
        return REGION_BOTTOM_RIGHT

    def update(self, x, y, now=None):
        """Update current quadrant from cursor coordinates (x, y)."""
        if now is None:
            now = time.monotonic()

        raw_region = self._classify_with_hysteresis(float(x), float(y))
        if raw_region == self.current_region:
            self._candidate_region = None
            return self.current_region

        if self._candidate_region != raw_region:
            self._candidate_region = raw_region
            self._candidate_since = now
            return self.current_region

        if (now - self._candidate_since) >= self.dwell_sec:
            self.current_region = raw_region
            self._candidate_region = None

        return self.current_region


class WindowsMagnifierController:
    """
    Native Windows Magnification API wrapper (Magnification.dll via ctypes)
    for hardware-accelerated full-screen desktop magnification.
    """

    def __init__(self):
        self._mag = None
        self._initialized = False
        if sys.platform == "win32":
            try:
                mag = ctypes.windll.Magnification
                mag.MagInitialize.argtypes = []
                mag.MagInitialize.restype = wintypes.BOOL
                mag.MagUninitialize.argtypes = []
                mag.MagUninitialize.restype = wintypes.BOOL
                mag.MagSetFullscreenTransform.argtypes = [
                    ctypes.c_float,
                    ctypes.c_int,
                    ctypes.c_int,
                ]
                mag.MagSetFullscreenTransform.restype = wintypes.BOOL
                self._mag = mag
            except Exception as e:
                print(f"  [ZOOM WARNING] Could not load Magnification.dll: {e}")
                self._mag = None

    def is_available(self):
        return self._mag is not None

    def apply_fullscreen_zoom(self, mag_level, x_offset, y_offset):
        """Initialize Magnification API if needed and apply fullscreen transform."""
        if self._mag is None:
            return False
        if not self._initialized:
            if not self._mag.MagInitialize():
                return False
            self._initialized = True
        ok = bool(
            self._mag.MagSetFullscreenTransform(
                float(mag_level), int(x_offset), int(y_offset)
            )
        )
        return ok

    def reset_and_uninitialize(self):
        """Restore 1.0x desktop view and uninitialize Magnification API."""
        if self._mag is None or not self._initialized:
            return True
        try:
            self._mag.MagSetFullscreenTransform(1.0, 0, 0)
        except Exception:
            pass
        try:
            self._mag.MagUninitialize()
        except Exception:
            pass
        self._initialized = False
        return True


class RegionZoomManager:
    """
    Manages two-level fixed-quadrant desktop zoom states:
      NORMAL -> ZOOM_LEVEL_1 (2.0x full quadrant) <-> ZOOM_LEVEL_2 (3.0x enhanced) -> EXIT -> NORMAL
    and maps gaze coordinates between the magnified monitor and actual desktop.
    """

    def __init__(self, screen_w, screen_h, click_cooldown_sec=0.45):
        self.detector = RegionDetector(screen_w, screen_h)
        self.magnifier = WindowsMagnifierController()
        self.click_cooldown_sec = float(click_cooldown_sec)

        self.state = STATE_NORMAL
        self.locked_region = None
        self.locked_offset = (0, 0)
        self.zoom_factor = ZOOM_LEVEL_1_FACTOR
        self._last_transition_t = 0.0

    def is_zoom_active(self):
        return self.state in (STATE_ZOOM_LEVEL_1, STATE_ZOOM_LEVEL_2)

    def update_resolution(self, screen_w, screen_h):
        self.detector.update_resolution(screen_w, screen_h)

    def update_region(self, cursor_x, cursor_y, screen_w, screen_h):
        """
        Update detected quadrant ONLY when in NORMAL state.
        While zoom is active, eye movement never changes the locked quadrant.
        """
        if screen_w != self.detector.screen_w or screen_h != self.detector.screen_h:
            self.detector.update_resolution(screen_w, screen_h)

        if self.state == STATE_NORMAL and cursor_x is not None and cursor_y is not None:
            self.detector.update(cursor_x, cursor_y)

    def _compute_level2_offset(self, region_id, center_x, center_y):
        """
        Compute Level 2 (ox, oy) centered around (center_x, center_y) and clamped
        strictly inside the locked quadrant bounds.
        """
        qx0, qy0, qx1, qy1 = self.detector.get_quadrant_bounds(region_id)
        src_w = self.detector.screen_w / ZOOM_LEVEL_2_FACTOR
        src_h = self.detector.screen_h / ZOOM_LEVEL_2_FACTOR

        if center_x is None or center_y is None:
            cx = (qx0 + qx1) * 0.5
            cy = (qy0 + qy1) * 0.5
        else:
            cx = float(np.clip(center_x, qx0, qx1))
            cy = float(np.clip(center_y, qy0, qy1))

        ox = int(round(cx - src_w * 0.5))
        oy = int(round(cy - src_h * 0.5))

        max_ox = max(qx0, int(round(qx1 - src_w)))
        max_oy = max(qy0, int(round(qy1 - src_h)))

        ox = max(qx0, min(ox, max_ox))
        oy = max(qy0, min(oy, max_oy))
        return (ox, oy)

    def toggle_zoom(self):
        """
        Command-based zoom toggle (triggered by 'Z'):
          - NORMAL -> ZOOM_LEVEL_1 (always resets to Level 1 on entry)
          - ZOOM_LEVEL_1 / ZOOM_LEVEL_2 -> EXIT -> NORMAL
        """
        if self.state == STATE_NORMAL:
            region_id = self.detector.current_region
            ox, oy = self.detector.get_quadrant_origin(region_id)
            if self.magnifier.apply_fullscreen_zoom(ZOOM_LEVEL_1_FACTOR, ox, oy):
                self.locked_region = region_id
                self.locked_offset = (ox, oy)
                self.zoom_factor = ZOOM_LEVEL_1_FACTOR
                self.state = STATE_ZOOM_LEVEL_1
                self._last_transition_t = time.monotonic()
                print(
                    f"  [ZOOM] ZOOM_LEVEL_1 -> Locked Region R{region_id} "
                    f"({REGION_NAMES[region_id]}) at ({ox}, {oy}), {ZOOM_LEVEL_1_FACTOR:.1f}x"
                )
                return True
            print("  [ZOOM WARNING] Windows Magnification API failed to activate.")
            return False

        self.exit_zoom()
        return False

    def zoom_in(self, cursor_x=None, cursor_y=None):
        """
        Switch from ZOOM_LEVEL_1 to ZOOM_LEVEL_2 ('+' / '=' key).
        Only works when zoom mode is active; no-op at ZOOM_LEVEL_2 or NORMAL.
        """
        if self.state != STATE_ZOOM_LEVEL_1 or self.locked_region is None:
            return False

        ox, oy = self._compute_level2_offset(self.locked_region, cursor_x, cursor_y)
        if self.magnifier.apply_fullscreen_zoom(ZOOM_LEVEL_2_FACTOR, ox, oy):
            self.locked_offset = (ox, oy)
            self.zoom_factor = ZOOM_LEVEL_2_FACTOR
            self.state = STATE_ZOOM_LEVEL_2
            self._last_transition_t = time.monotonic()
            print(
                f"  [ZOOM] ZOOM_LEVEL_2 -> Enhanced zoom on R{self.locked_region} "
                f"({REGION_NAMES[self.locked_region]}) at ({ox}, {oy}), {ZOOM_LEVEL_2_FACTOR:.1f}x"
            )
            return True
        return False

    def zoom_out(self):
        """
        Switch from ZOOM_LEVEL_2 back to ZOOM_LEVEL_1 ('-' / '_' key).
        Only works when zoom mode is active; no-op at ZOOM_LEVEL_1 or NORMAL.
        """
        if self.state != STATE_ZOOM_LEVEL_2 or self.locked_region is None:
            return False

        ox, oy = self.detector.get_quadrant_origin(self.locked_region)
        if self.magnifier.apply_fullscreen_zoom(ZOOM_LEVEL_1_FACTOR, ox, oy):
            self.locked_offset = (ox, oy)
            self.zoom_factor = ZOOM_LEVEL_1_FACTOR
            self.state = STATE_ZOOM_LEVEL_1
            self._last_transition_t = time.monotonic()
            print(
                f"  [ZOOM] ZOOM_LEVEL_1 -> Returned to quadrant view on R{self.locked_region} "
                f"({REGION_NAMES[self.locked_region]}) at ({ox}, {oy}), {ZOOM_LEVEL_1_FACTOR:.1f}x"
            )
            return True
        return False

    def exit_zoom(self):
        """Transition through EXIT to restore the normal desktop and mapping."""
        if self.state == STATE_NORMAL:
            return
        self.state = STATE_EXIT
        self.magnifier.reset_and_uninitialize()
        self.locked_region = None
        self.locked_offset = (0, 0)
        self.zoom_factor = ZOOM_LEVEL_1_FACTOR
        self.state = STATE_NORMAL
        self._last_transition_t = time.monotonic()
        print("  [ZOOM] EXIT -> Restored NORMAL desktop view.")

    def map_gaze_to_desktop(self, gaze_x, gaze_y):
        """
        Map calibrated monitor gaze coordinates (gaze_x, gaze_y) to actual
        desktop coordinates.
        """
        if gaze_x is None or gaze_y is None:
            return gaze_x, gaze_y

        if not self.is_zoom_active():
            return gaze_x, gaze_y

        ox, oy = self.locked_offset
        w = self.detector.screen_w
        h = self.detector.screen_h

        gx = float(np.clip(gaze_x, 0.0, float(w)))
        gy = float(np.clip(gaze_y, 0.0, float(h)))

        desktop_x = ox + (gx / self.zoom_factor)
        desktop_y = oy + (gy / self.zoom_factor)
        return desktop_x, desktop_y

    def is_click_suppressed(self):
        """Prevent accidental clicks immediately after entering, switching, or exiting zoom."""
        return (time.monotonic() - self._last_transition_t) < self.click_cooldown_sec

    def stop(self):
        """Ensure desktop magnification is always restored on shutdown."""
        self.exit_zoom()
        self.magnifier.reset_and_uninitialize()

    def get_status(self):
        active_id = (
            self.locked_region
            if self.is_zoom_active() and self.locked_region is not None
            else self.detector.current_region
        )
        return {
            "state": self.state,
            "region_id": active_id,
            "region_name": REGION_NAMES.get(active_id, f"R{active_id}"),
            "zoom_factor": self.zoom_factor if self.is_zoom_active() else 1.0,
            "offset": self.locked_offset,
        }
