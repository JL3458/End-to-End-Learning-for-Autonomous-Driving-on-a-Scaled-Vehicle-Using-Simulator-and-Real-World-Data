import os
import time
import csv
import mmap
import struct
from datetime import datetime, timedelta
from threading import Thread, Event
import mss  # Ultra-fast screen capture using OS-level APIs
import cv2  # For resizing and saving images
import numpy as np  # Required for frame transformations


class DataCollectorPipeline:
    def __init__(self, base_dir="data_collection", start_delay=30, trim_end=30):
        session_id = datetime.now().strftime("session_%Y%m%d_%H%M%S")
        self.output_dir = os.path.join(base_dir, session_id)
        self.image_dir = os.path.join(self.output_dir, "images")
        self.csv_path = os.path.join(self.output_dir, "driving_log.csv")
        self.stop_event = Event()

        self.start_delay = start_delay  # Countdown delay in seconds
        self.trim_end = trim_end        # Seconds to remove from the end on stop

        os.makedirs(self.image_dir, exist_ok=True)
        print(f"[INFO] Initialized workspace at: {self.output_dir}")

    def open_shared_memory(self):
        """Maps to the Official Assetto Corsa EVO Shared Memory Tag."""
        shm_tag = "Local\\acevo_pmf_physics"
        try:
            shm = mmap.mmap(-1, 256, shm_tag, access=mmap.ACCESS_READ)
            print(f"[INFO] Connected successfully to AC EVO Physics Shared Memory ({shm_tag})")
            return shm
        except FileNotFoundError:
            print(f"[CRITICAL] Assetto Corsa EVO is not running or Shared Memory ({shm_tag}) is unavailable.")
            return None

    def countdown(self):
        """Displays a live countdown in terminal so you can get settled in your seat."""
        print(f"\n[GET READY] Recording will start in {self.start_delay} seconds...")
        for remaining in range(self.start_delay, 0, -1):
            if self.stop_event.is_set():
                return False
            print(f"--> Starting in {remaining}s...", end="\r")
            time.sleep(1)
        print("\n[LIVE] RECORDING STARTED! Drive safely.\n")
        return True

    def capture_loop(self):
        shm = self.open_shared_memory()
        if not shm:
            return

        if not self.countdown():
            return

        with open(self.csv_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(["Timestamp", "Image_Path", "Steering_Angle", "Throttle"])

            with mss.mss() as sct:
                # Target Monitor 2 (TV/Secondary Display)
                try:
                    target_monitor = sct.monitors[2]
                    print(f"[INFO] Capturing Monitor 2: {target_monitor['width']}x{target_monitor['height']}")
                except IndexError:
                    print("[WARNING] Monitor 2 not found! Falling back to Monitor 1.")
                    target_monitor = sct.monitors[1]

                target_dt = 1.0 / 30.0  # Target 30 Hz capture rate
                print(f"[INFO] Logging active at 30 Hz. Press Ctrl+C to stop safely.")

                while not self.stop_event.is_set():
                    t_start = time.perf_counter()

                    now_dt = datetime.now()
                    timestamp_str = now_dt.strftime("%Y%m%d_%H%M%S_%f")
                    img_filename = f"frame_{timestamp_str}.jpg"
                    img_path = os.path.join(self.image_dir, img_filename)

                    # Capture frame
                    sct_img = sct.grab(target_monitor)
                    frame = cv2.cvtColor(np.array(sct_img), cv2.COLOR_BGRA2BGR)

                    # Resize to PilotNet standard (200x66)
                    frame_resized = cv2.resize(frame, (200, 66))
                    cv2.imwrite(img_path, frame_resized)

                    # Read raw bytes directly from AC EVO Physics Memory Space
                    shm.seek(0)
                    raw_bytes = shm.read(64)

                    # from ACE_SharedFileOut_Documentation_v1.pdf:
                    # 4 = gas (float)
                    # 40 = steer_angle (float) [after speedKmh and velocity float[3]]
                    throttle = struct.unpack_from('<f', raw_bytes, 4)[0]
                    steering = struct.unpack_from('<f', raw_bytes, 40)[0]

                    # Print telemetry to terminal line to verify live non-zero steering values
                    print(f"Steer Angle: {steering:7.4f} | Throttle: {throttle:4.2f}", end="\r")

                    writer.writerow([timestamp_str, img_filename, steering, throttle])

                    # Maintain 30 Hz frequency
                    t_elapsed = time.perf_counter() - t_start
                    sleep_time = target_dt - t_elapsed
                    if sleep_time > 0:
                        time.sleep(sleep_time)

    def cleanup_tail(self):
        """Deletes frames and log entries from the last N seconds."""
        if not os.path.exists(self.csv_path):
            return

        print(f"\n[CLEANUP] Trimming the last {self.trim_end} seconds of data...")

        rows_to_keep = []
        deleted_count = 0
        cutoff_time = datetime.now() - timedelta(seconds=self.trim_end)

        with open(self.csv_path, mode="r", newline="") as file:
            reader = csv.reader(file)
            header = next(reader)
            rows_to_keep.append(header)

            for row in reader:
                timestamp_str = row[0]
                img_filename = row[1]

                try:
                    frame_time = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S_%f")
                except ValueError:
                    continue

                if frame_time < cutoff_time:
                    rows_to_keep.append(row)
                else:
                    img_path = os.path.join(self.image_dir, img_filename)
                    if os.path.exists(img_path):
                        os.remove(img_path)
                    deleted_count += 1

        with open(self.csv_path, mode="w", newline="") as file:
            writer = csv.writer(file)
            writer.writerows(rows_to_keep)

        print(f"[CLEANUP] Successfully removed {deleted_count} frames/entries.")

    def start(self):
        self.worker_thread = Thread(target=self.capture_loop)
        self.worker_thread.start()

    def stop(self):
        self.stop_event.set()
        self.worker_thread.join()
        self.cleanup_tail()
        print("[INFO] Telemetry pipeline closed safely. Clean dataset preserved.")


if __name__ == "__main__":
    collector = DataCollectorPipeline(start_delay=15, trim_end=15)
    try:
        collector.start()
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        collector.stop()