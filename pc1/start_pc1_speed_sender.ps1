param(
    [string]$LocalIp = "192.168.0.8",
    [string]$D3gIp = "192.168.0.101",
    [int]$D3gPort = 5015,
    [double]$SendHz = 5.0,

    [string]$TelemetryUrl = "http://127.0.0.1:25555/api/ets2/telemetry",
    [int]$JoystickIndex = 0,
    [int]$ButtonAuto = 7,

    [switch]$ListJoysticks,
    [switch]$NoGui
)

# start_pc1_speed_sender_single.ps1
#
# Single-file PC1 ETS2 speed sender + Autonomous Driving overlay.
#
# Internally this runs a temporary Python script because the known-working
# collection sender uses pygame for joystick/HID reading. PowerShell WinMM
# joyGetPosEx can fail with the RP2040 CircuitPython HID joystick.
#
# AUTO source:
#   RP2040 code.py sends AUTO switch as HID Button 8.
#   pygame button index is 0-based, so joy.cpl Button 8 => ButtonAuto=7.
#
# UDP payload to D3G:
#   {"speed_kmh": ...}

$ErrorActionPreference = "Stop"

$PyCode = @'
#!/usr/bin/env python3
import argparse
import json
import socket
import threading
import time
import tkinter as tk
import urllib.request
from dataclasses import dataclass

import pygame


@dataclass
class SharedState:
    seq: int = 0
    auto_on: bool = False
    button_now: bool = False

    speed_kmh: float = 0.0
    target_speed_kmh: float | None = None
    rpm: int = 0
    gear: int = 0
    paused: bool = False

    telemetry_ok: bool = False
    telemetry_error: str = ""

    status: str = "starting"
    joystick_name: str = ""
    button_count: int = 0
    error: str = ""


def to_float(v, default=0.0):
    try:
        if v is None:
            return default
        return float(v)
    except Exception:
        return default


def to_int(v, default=0):
    try:
        if v is None:
            return default
        return int(v)
    except Exception:
        return default


def get_nested(d, path, default=None):
    cur = d
    for key in path:
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def parse_args():
    p = argparse.ArgumentParser(description="PC1 Autonomous Driving speed sender + AUTO overlay")
    p.add_argument("--local-ip", default="192.168.0.8")
    p.add_argument("--d3g-ip", default="192.168.0.101")
    p.add_argument("--d3g-port", type=int, default=5015)
    p.add_argument("--send-hz", type=float, default=5.0)

    p.add_argument("--joystick-index", type=int, default=0)
    p.add_argument("--button-auto", type=int, default=7)

    p.add_argument("--telemetry-url", default="http://127.0.0.1:25555/api/ets2/telemetry")
    p.add_argument("--telemetry-hz", type=float, default=20.0)
    p.add_argument("--telemetry-timeout-sec", type=float, default=0.2)
    p.add_argument("--disable-ets2-telemetry", action="store_true")

    p.add_argument("--list-joysticks", action="store_true")
    p.add_argument("--no-gui", action="store_true")
    return p.parse_args()


def read_ets2_telemetry_once(url, timeout_sec):
    with urllib.request.urlopen(url, timeout=timeout_sec) as resp:
        raw = resp.read()
    return json.loads(raw.decode("utf-8", errors="replace"))


def extract_ets2_values(data):
    speed = get_nested(data, ["truck", "speed"], None)
    if speed is None:
        speed = get_nested(data, ["truck", "speedKmh"], None)
    if speed is None and isinstance(data, dict):
        speed = data.get("speed_kmh", data.get("speed", 0.0))

    rpm = get_nested(data, ["truck", "engineRpm"], None)
    if rpm is None:
        rpm = get_nested(data, ["truck", "rpm"], None)
    if rpm is None and isinstance(data, dict):
        rpm = data.get("rpm", 0)

    gear = get_nested(data, ["truck", "gear"], None)
    if gear is None and isinstance(data, dict):
        gear = data.get("gear", 0)

    paused = get_nested(data, ["game", "paused"], None)
    if paused is None and isinstance(data, dict):
        paused = data.get("paused", False)

    return {
        "speed_kmh": abs(to_float(speed, 0.0)),
        "rpm": to_int(rpm, 0),
        "gear": to_int(gear, 0),
        "paused": bool(paused),
    }


def telemetry_loop(args, state, lock, stop_event):
    if args.disable_ets2_telemetry:
        with lock:
            state.telemetry_ok = False
            state.telemetry_error = "disabled"
        return

    period = 1.0 / args.telemetry_hz
    print(f"[ets2] telemetry url: {args.telemetry_url}")

    while not stop_event.is_set():
        start = time.perf_counter()

        try:
            data = read_ets2_telemetry_once(args.telemetry_url, args.telemetry_timeout_sec)
            values = extract_ets2_values(data)

            with lock:
                state.speed_kmh = values["speed_kmh"]
                state.rpm = values["rpm"]
                state.gear = values["gear"]
                state.paused = values["paused"]
                state.telemetry_ok = True
                state.telemetry_error = ""

        except Exception as e:
            with lock:
                state.telemetry_ok = False
                state.telemetry_error = str(e)

        sleep_sec = period - (time.perf_counter() - start)
        if sleep_sec > 0:
            time.sleep(sleep_sec)


def list_joysticks_and_exit():
    pygame.init()
    pygame.joystick.init()

    count = pygame.joystick.get_count()
    print(f"[pygame] joystick count={count}")

    for i in range(count):
        js = pygame.joystick.Joystick(i)
        js.init()
        print(
            f"[pygame] id={i} name={js.get_name()} "
            f"axes={js.get_numaxes()} buttons={js.get_numbuttons()} hats={js.get_numhats()}"
        )

    pygame.quit()


def sender_loop(args, state, lock, stop_event):
    sock = None

    try:
        pygame.init()
        pygame.joystick.init()

        count = pygame.joystick.get_count()
        if count <= 0:
            raise RuntimeError("No joystick found. Check joy.cpl and RP2040 HID connection.")

        if args.joystick_index >= count:
            raise RuntimeError(f"joystick-index={args.joystick_index} out of range. joystick count={count}")

        js = pygame.joystick.Joystick(args.joystick_index)
        js.init()

        button_count = js.get_numbuttons()
        if args.button_auto >= button_count:
            raise RuntimeError(f"button-auto={args.button_auto} out of range. button count={button_count}")

        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((args.local_ip, 0))
        addr = (args.d3g_ip, args.d3g_port)

        with lock:
            state.status = "running"
            state.joystick_name = js.get_name()
            state.button_count = button_count

        print("[pc1] joystick found")
        print(f"[pc1] name: {js.get_name()}")
        print(f"[pc1] buttons: {button_count}")
        print(f"[pc1] AUTO button pygame_index={args.button_auto} (joy.cpl Button {args.button_auto + 1})")
        print(f"[pc1] sending speed to {args.d3g_ip}:{args.d3g_port}")
        print("[pc1] Ctrl+C or close GUI to stop")

        seq = 0
        period = 1.0 / args.send_hz
        last_print = 0.0
        prev_auto_on = False
        target_speed_kmh = None

        while not stop_event.is_set():
            start = time.perf_counter()

            pygame.event.pump()
            button_now = bool(js.get_button(args.button_auto))
            auto_on = button_now

            with lock:
                speed_kmh = state.speed_kmh
                rpm = state.rpm
                gear = state.gear
                paused = state.paused
                telemetry_ok = state.telemetry_ok
                telemetry_error = state.telemetry_error

            # PC1-side target display:
            # latch the current speed at AUTO OFF -> ON transition.
            # The real speed target is controlled in RP2040; if RP2040 Speed Up/Down
            # buttons are used, this display will not know those button changes.
            if auto_on and not prev_auto_on:
                target_speed_kmh = speed_kmh
            elif not auto_on:
                target_speed_kmh = None
            prev_auto_on = auto_on

            seq += 1

            packet = {
                "speed_kmh": speed_kmh,
            }
            sock.sendto(json.dumps(packet, separators=(",", ":")).encode("utf-8"), addr)

            with lock:
                state.seq = seq
                state.auto_on = auto_on
                state.button_now = button_now
                state.target_speed_kmh = target_speed_kmh

            now = time.time()
            if now - last_print >= 1.0:
                btn_bits = []
                for bi in range(min(button_count, 16)):
                    btn_bits.append(str(int(js.get_button(bi))))

                print(
                    f"[pc1] seq={seq} "
                    f"auto_on={auto_on} "
                    f"speed={speed_kmh:.1f} "
                    f"target={(target_speed_kmh if target_speed_kmh is not None else 0.0):.1f} "
                    f"rpm={rpm} "
                    f"gear={gear} "
                    f"paused={paused} "
                    f"telemetry_ok={telemetry_ok} "
                    f"buttons={''.join(btn_bits)}"
                )
                if not telemetry_ok and telemetry_error:
                    print(f"[pc1] telemetry_error={telemetry_error}")
                last_print = now

            sleep_sec = period - (time.perf_counter() - start)
            if sleep_sec > 0:
                time.sleep(sleep_sec)

    except Exception as e:
        with lock:
            state.status = "error"
            state.error = str(e)
        print(f"[pc1][ERROR] {e}")

    finally:
        if sock is not None:
            sock.close()
        try:
            pygame.quit()
        except Exception:
            pass


def run_gui(state, lock, stop_event):
    root = tk.Tk()
    root.title("Autonomous Driving")
    root.geometry("380x180+40+40")
    root.attributes("-topmost", True)
    root.resizable(False, False)

    tk.Label(root, text="Autonomous Driving", font=("Segoe UI", 14, "bold")).pack(pady=(6, 3))

    status_label = tk.Label(
        root,
        text="STARTING",
        font=("Segoe UI", 24, "bold"),
        fg="white",
        bg="gray",
        width=12,
        height=1,
    )
    status_label.pack(padx=12, fill="x")

    speed_label = tk.Label(root, text="Speed 0.0 km/h", font=("Segoe UI", 19, "bold"))
    speed_label.pack(pady=(5, 0))

    target_label = tk.Label(root, text="Target --.- km/h", font=("Segoe UI", 14, "bold"), fg="#333333")
    target_label.pack(pady=(1, 4))

    def on_close():
        stop_event.set()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", on_close)

    def refresh():
        with lock:
            auto_on = state.auto_on
            speed = state.speed_kmh
            target = state.target_speed_kmh
            status = state.status
            error = state.error

        if status == "error":
            status_label.config(text="ERROR", fg="white", bg="red")
            speed_label.config(text=error[:24])
            target_label.config(text="Target --.- km/h")
        elif auto_on:
            status_label.config(text="AUTO ON", fg="white", bg="#22aa22")
            speed_label.config(text=f"Speed {speed:.1f} km/h")
            if target is None:
                target_label.config(text="Target --.- km/h")
            else:
                target_label.config(text=f"Target {target:.1f} km/h")
        else:
            status_label.config(text="AUTO OFF", fg="white", bg="#888888")
            speed_label.config(text=f"Speed {speed:.1f} km/h")
            target_label.config(text="Target --.- km/h")

        if not stop_event.is_set():
            root.after(100, refresh)

    refresh()
    root.mainloop()


def main():
    args = parse_args()

    if args.list_joysticks:
        list_joysticks_and_exit()
        return

    print("============================================================")
    print("[PC1 ETS2 speed sender / Autonomous Driving overlay]")
    print(f"Local IP      = {args.local_ip}")
    print(f"D3G target    = {args.d3g_ip}:{args.d3g_port}")
    print(f"Telemetry URL = {args.telemetry_url}")
    print(f"Send Hz       = {args.send_hz}")
    print(f"GUI           = {not args.no_gui}")
    print(f"Joystick      = id {args.joystick_index}, AUTO button index {args.button_auto} (joy.cpl Button {args.button_auto + 1})")
    print("============================================================")

    state = SharedState()
    lock = threading.Lock()
    stop_event = threading.Event()

    th_tel = threading.Thread(target=telemetry_loop, args=(args, state, lock, stop_event), daemon=True)
    th_sender = threading.Thread(target=sender_loop, args=(args, state, lock, stop_event), daemon=True)

    th_tel.start()
    th_sender.start()

    try:
        if args.no_gui:
            while th_sender.is_alive():
                time.sleep(0.2)
        else:
            run_gui(state, lock, stop_event)
    except KeyboardInterrupt:
        print("\n[pc1] stopped by Ctrl+C")
    finally:
        stop_event.set()
        th_sender.join(timeout=2.0)
        th_tel.join(timeout=2.0)


if __name__ == "__main__":
    main()
'@

$TempDir = Join-Path $env:TEMP "autonomous_driving_overlay"
New-Item -ItemType Directory -Force -Path $TempDir | Out-Null

$PyScript = Join-Path $TempDir "pc1_speed_sender_autonomous_driving_embedded.py"
Set-Content -Path $PyScript -Value $PyCode -Encoding UTF8

$pyExe = "python"
try {
    $null = & $pyExe --version 2>$null
}
catch {
    $pyExe = "py"
}

$argsList = @(
    $PyScript,
    "--local-ip", $LocalIp,
    "--d3g-ip", $D3gIp,
    "--d3g-port", "$D3gPort",
    "--send-hz", "$SendHz",
    "--telemetry-url", $TelemetryUrl,
    "--joystick-index", "$JoystickIndex",
    "--button-auto", "$ButtonAuto"
)

if ($ListJoysticks) {
    $argsList += "--list-joysticks"
}

if ($NoGui) {
    $argsList += "--no-gui"
}

Write-Host "============================================================"
Write-Host "[start_pc1_autonomous_driving.ps1 - single file]"
Write-Host "Embedded Python script = $PyScript"
Write-Host "Local IP               = $LocalIp"
Write-Host "D3G target             = ${D3gIp}:$D3gPort"
Write-Host "Telemetry URL          = $TelemetryUrl"
Write-Host "Joystick index         = $JoystickIndex"
Write-Host "AUTO button            = pygame index $ButtonAuto / joy.cpl Button $($ButtonAuto + 1)"
Write-Host "============================================================"
Write-Host ""

& $pyExe @argsList
