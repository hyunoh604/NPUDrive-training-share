#!/usr/bin/env python3
import argparse
import json
import socket
import time
import os
import termios
import select
import sys


class SerialWriter:
    def __init__(self, port, baud):
        self.fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)

        attrs = termios.tcgetattr(self.fd)

        baud_map = {
            9600: termios.B9600,
            19200: termios.B19200,
            38400: termios.B38400,
            57600: termios.B57600,
            115200: termios.B115200,
        }

        if baud not in baud_map:
            raise ValueError(f"unsupported baud rate: {baud}")

        attrs[4] = baud_map[baud]
        attrs[5] = baud_map[baud]

        attrs[0] = 0
        attrs[1] = 0
        attrs[2] = attrs[2] | termios.CLOCAL | termios.CREAD
        attrs[2] = attrs[2] & ~termios.CSIZE
        attrs[2] = attrs[2] | termios.CS8
        attrs[2] = attrs[2] & ~termios.PARENB
        attrs[2] = attrs[2] & ~termios.CSTOPB
        attrs[2] = attrs[2] & ~termios.CRTSCTS
        attrs[3] = 0

        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0

        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)

    def write(self, data):
        os.write(self.fd, data)


def clamp(v, lo, hi):
    return max(lo, min(hi, v))


def parse_telemetry(line):
    """
    PC1 telemetry 입력 허용 형식:
      {"speed_kmh":60.0}
      {"speed":60.0}
      60.0
    """
    line = line.strip()
    if not line:
        return None

    try:
        if line.startswith("{"):
            d = json.loads(line)
            if "speed_kmh" in d:
                return float(d["speed_kmh"])
            if "speed" in d:
                return float(d["speed"])
            return None
        return float(line.split(",")[0])
    except Exception:
        return None


def send_state_to_aig(sock, aig_ip, aig_state_port, speed_kmh):
    """D3G -> AIG: 모델의 현재 속도 입력 생성에 필요한 speed_kmh 전송."""
    msg = {
        "speed_kmh": float(speed_kmh),
    }
    sock.sendto(json.dumps(msg).encode("utf-8"), (aig_ip, aig_state_port))


def connect_aig_json(aig_ip, aig_json_port, timeout_sec):
    s = socket.create_connection((aig_ip, aig_json_port), timeout=timeout_sec)
    s.settimeout(1.0)
    return s, s.makefile("r")


def close_aig_json(sock, fileobj):
    try:
        if fileobj is not None:
            fileobj.close()
    except Exception:
        pass

    try:
        if sock is not None:
            sock.close()
    except Exception:
        pass


def try_connect_aig_json(args):
    try:
        sock, fileobj = connect_aig_json(
            args.aig_ip,
            args.aig_json_port,
            args.aig_connect_timeout,
        )
        print(f"[d3g] connected to AIG JSON {args.aig_ip}:{args.aig_json_port}")
        return sock, fileobj
    except Exception as e:
        print(f"[d3g] AIG JSON connect failed: {e}")
        return None, None


def interpolate(value, start, end, value_start, value_end):
    """start~end 구간에서 value_start~value_end로 선형 보간."""
    if end <= start:
        return value_end

    ratio = clamp(
        (value - start) / (end - start),
        0.0,
        1.0,
    )

    return value_start + ratio * (value_end - value_start)


def get_speed_control_profile(args, speed_kmh):
    """
    속도별 조향 후처리 파라미터.

    저속:
      조향 크기를 줄여 과도한 핸들 입력을 억제한다.

    고속:
      조향 gain은 소폭만 높이고,
      smoothing alpha와 max_step을 높여 응답 지연을 줄인다.
    """
    speed = clamp(speed_kmh, 0.0, 120.0)

    # 기본값
    speed_gain = 1.0
    smooth_alpha = args.smooth_alpha
    max_step = args.max_step

    # 저속 조향 억제
    if speed <= args.low_speed_full:
        speed_gain = args.low_speed_gain

    elif speed < args.low_speed_release:
        speed_gain = interpolate(
            speed,
            args.low_speed_full,
            args.low_speed_release,
            args.low_speed_gain,
            1.0,
        )

    # 조향 크기는 20 km/h부터 점진적으로 증가
    if speed > args.low_speed_release:
        speed_gain = interpolate(
            speed,
            args.low_speed_release,
            args.high_speed_full,
            1.0,
            args.high_speed_gain,
        )

    # 조향 응답 속도는 50 km/h부터 향상
    if speed > args.high_speed_start:
        smooth_alpha = interpolate(
            speed,
            args.high_speed_start,
            args.high_speed_full,
            args.smooth_alpha,
            args.high_speed_smooth_alpha,
        )

        max_step = interpolate(
            speed,
            args.high_speed_start,
            args.high_speed_full,
            args.max_step,
            args.high_speed_max_step,
        )

    return speed_gain, smooth_alpha, max_step


def apply_steering_update(args, steering, speed_kmh, smooth_x):
    speed_gain, smooth_alpha, max_step = (
        get_speed_control_profile(args, speed_kmh)
    )

    target_x = clamp(
        steering * args.steering_scale * speed_gain
        + args.steering_bias,
        -args.max_x,
        args.max_x,
    )

    # Optional straight-road diagnostic: bound only abrupt right commands.
    # Keep the filter after speed gain and before smoothing/serial output.
    # With the option omitted, the original controller is unchanged.
    if args.positive_x_cap is not None:
        target_x = min(target_x, args.positive_x_cap)

    if speed_kmh < args.min_control_speed:
        joystick_x = 0.0
        return target_x, smooth_x, joystick_x

    raw_x = target_x

    # 속도 가변 EMA smoothing
    desired_x = (
        smooth_x
        + smooth_alpha * (raw_x - smooth_x)
    )

    # 속도 가변 rate limit
    delta_x = desired_x - smooth_x

    if delta_x > max_step:
        delta_x = max_step

    elif delta_x < -max_step:
        delta_x = -max_step

    smooth_x = clamp(
        smooth_x + delta_x,
        -args.max_x,
        args.max_x,
    )

    if abs(smooth_x) < args.output_deadzone:
        joystick_x = 0.0
    else:
        joystick_x = smooth_x

    return target_x, smooth_x, joystick_x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aig-ip", default="192.168.0.100")
    ap.add_argument("--aig-json-port", type=int, default=9998)
    ap.add_argument("--aig-state-port", type=int, default=9997)
    ap.add_argument("--telemetry-port", type=int, default=7777)
    ap.add_argument(
        "--telemetry-stale-timeout",
        type=float,
        default=1.0,
        help="PC1 speed telemetry가 이 시간 동안 없으면 speed_kmh를 0으로 복귀. 0 이하는 비활성화.",
    )
    ap.add_argument("--serial-port", default="")
    ap.add_argument("--serial-baud", type=int, default=115200)
    ap.add_argument("--max-x", type=float, default=127.0)
    ap.add_argument("--steering-scale", type=float, default=1.0)
    ap.add_argument("--steering-bias", type=float, default=0.0)
    ap.add_argument("--positive-x-cap", type=float,
                    help="Optional cap on rightward target X after speed gain; "
                         "for short straight-road diagnostic runs")

    # 기본 조향 응답
    ap.add_argument("--smooth-alpha", type=float, default=0.20)
    ap.add_argument("--max-step", type=float, default=3.0)

    # 저속 조향 억제
    ap.add_argument(
        "--low-speed-gain",
        type=float,
        default=0.60,
    )
    ap.add_argument(
        "--low-speed-full",
        type=float,
        default=10.0,
    )
    ap.add_argument(
        "--low-speed-release",
        type=float,
        default=20.0,
    )

    # 고속 조향 응답 향상
    ap.add_argument(
        "--high-speed-start",
        type=float,
        default=50.0,
    )
    ap.add_argument(
        "--high-speed-full",
        type=float,
        default=80.0,
    )
    ap.add_argument(
        "--high-speed-gain",
        type=float,
        default=1.10,
    )
    ap.add_argument(
        "--high-speed-smooth-alpha",
        type=float,
        default=0.28,
    )
    ap.add_argument(
        "--high-speed-max-step",
        type=float,
        default=4.50,
    )
    ap.add_argument("--output-deadzone", type=float, default=2.0)
    ap.add_argument("--joystick-x-sign", type=int, choices=[-1, 1], default=1,
                    help="Joystick X output sign. 1 sends joystick_x as-is, -1 inverts HID X direction.")
    ap.add_argument("--manual-aig-x", action="store_true",
                    help="Disable AIG JSON and use terminal input as simulated AIG steering X.")
    ap.add_argument("--min-control-speed", type=float, default=0.0)
    ap.add_argument("--send-period", type=float, default=0.02)
    ap.add_argument("--auto", action="store_true")

    # Robust AIG reconnect options
    ap.add_argument("--aig-connect-timeout", type=float, default=1.0,
                    help="TCP connection timeout for AIG JSON reconnect attempts.")
    ap.add_argument("--aig-reconnect-interval", type=float, default=1.0,
                    help="Seconds between AIG JSON reconnect attempts.")
    ap.add_argument("--aig-stale-timeout", type=float, default=1.0,
                    help="If no AIG steering JSON is received for this long, send steering X=0.")
    ap.add_argument("--aig-stale-reconnect-timeout", type=float, default=2.0,
                    help="If AIG JSON remains stale for this long, close the old TCP socket and reconnect.")
    args = ap.parse_args()

    if not (
        0.0 <= args.low_speed_full
        < args.low_speed_release
        <= args.high_speed_start
        < args.high_speed_full
    ):
        ap.error(
            "speed thresholds must satisfy: "
            "0 <= low_speed_full < low_speed_release "
            "<= high_speed_start < high_speed_full"
        )

    if args.low_speed_gain <= 0.0:
        ap.error("--low-speed-gain must be positive")

    if args.high_speed_gain <= 0.0:
        ap.error("--high-speed-gain must be positive")

    if not 0.0 < args.smooth_alpha <= 1.0:
        ap.error("--smooth-alpha must be in (0, 1]")

    if not 0.0 < args.high_speed_smooth_alpha <= 1.0:
        ap.error(
            "--high-speed-smooth-alpha must be in (0, 1]"
        )

    if args.max_step <= 0.0:
        ap.error("--max-step must be positive")

    if args.high_speed_max_step <= 0.0:
        ap.error("--high-speed-max-step must be positive")

    if args.positive_x_cap is not None and not (0 < args.positive_x_cap <= args.max_x):
        ap.error("--positive-x-cap must be within (0, --max-x]")

    speed_kmh = 0.0
    joystick_x = 0.0
    smooth_x = 0.0
    steering = 0.0
    last_state_send = 0.0
    last_serial_send = 0.0
    last_serial_debug = 0.0
    target_x = 0.0

    # PC1 speed telemetry 상태
    last_telemetry_rx = -999.0
    telemetry_stale_reported = False

    # AIG connection state
    aig_json_sock = None
    aig_json_file = None
    aig_connected = False
    last_aig_rx = -999.0
    last_aig_connect_try = -999.0
    last_aig_status_print = -999.0

    # PC1 telemetry UDP receiver
    tel_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    tel_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    tel_sock.bind(("0.0.0.0", args.telemetry_port))
    tel_sock.setblocking(False)

    # D3G -> AIG state UDP sender
    aig_state_sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    # D3G -> RP2040 serial
    ser = None
    if args.serial_port:
        ser = SerialWriter(args.serial_port, args.serial_baud)

    print(f"[d3g] telemetry UDP listening on 0.0.0.0:{args.telemetry_port}")
    print(f"[d3g] telemetry stale timeout={args.telemetry_stale_timeout:.1f}s "
          f"(<=0 disables timeout)")
    print(f"[d3g] AIG JSON {args.aig_ip}:{args.aig_json_port}")
    print(f"[d3g] AIG state UDP {args.aig_ip}:{args.aig_state_port}")
    print(f"[d3g] positive X cap={args.positive_x_cap if args.positive_x_cap is not None else 'disabled'}")
    print(f"[d3g] AIG reconnect interval={args.aig_reconnect_interval:.1f}s "
          f"connect_timeout={args.aig_connect_timeout:.1f}s "
          f"stale_timeout={args.aig_stale_timeout:.1f}s "
          f"stale_reconnect_timeout={args.aig_stale_reconnect_timeout:.1f}s")
    if ser is not None:
        print(f"[d3g] serial {args.serial_port} baud={args.serial_baud}")
    else:
        print("[d3g] serial disabled")
    print("[d3g] RP2040 receives joy_x + speed_kmh; AIG receives speed_kmh for the top bar")

    manual_x = 0.0
    last_manual_update = 0.0

    if args.manual_aig_x:
        print("[d3g] MANUAL AIG X MODE")
        print("[d3g] AIG JSON disabled; PC1 speed telemetry is optional")
        print("[d3g] enter a number to set simulated AIG X; q/quit/exit to stop")
        print(f"[manual] AIG X current={manual_x:.3f}; input> ", end="", flush=True)
    else:
        # Do not terminate if AIG is not ready at startup.
        last_aig_connect_try = time.time()
        aig_json_sock, aig_json_file = try_connect_aig_json(args)
        aig_connected = aig_json_sock is not None
        if aig_connected:
            last_aig_rx = time.time()
        else:
            print("[d3g] start without AIG JSON; will keep retrying")

    while True:
        now = time.time()

        # 1) PC1 telemetry speed 수신
        try:
            while True:
                data, _ = tel_sock.recvfrom(2048)
                spd = parse_telemetry(data.decode("utf-8", errors="ignore"))
                if spd is not None:
                    speed_kmh = clamp(spd, 0.0, 120.0)
                    last_telemetry_rx = now
                    telemetry_stale_reported = False
        except BlockingIOError:
            pass

        # Telemetry가 끊겼는데 마지막 속도를 계속 유지하면 AIG Speed Top-Bar가
        # 잘못된 값으로 고정된다. Timeout 이후에는 안전하게 0 km/h로 복귀한다.
        if (
            args.telemetry_stale_timeout > 0.0
            and last_telemetry_rx > 0.0
            and (now - last_telemetry_rx) > args.telemetry_stale_timeout
        ):
            if not telemetry_stale_reported:
                print(
                    f"[d3g] speed telemetry stale for "
                    f"{now - last_telemetry_rx:.2f}s -> speed_kmh=0"
                )
                telemetry_stale_reported = True
            speed_kmh = 0.0

        # 2) AIG JSON steering 수신 또는 manual 입력
        if args.manual_aig_x:
            try:
                r, _, _ = select.select([sys.stdin], [], [], 0.0)
                if r:
                    line = sys.stdin.readline()
                    if line == "":
                        print()
                        print("[manual] stdin closed")
                        return 0

                    text = line.strip()
                    if text:
                        if text.lower() in {"q", "quit", "exit"}:
                            print("[manual] quit")
                            return 0

                        try:
                            manual_x = clamp(float(text.split()[0]), -args.max_x, args.max_x)
                            print(f"[manual] set AIG X = {manual_x:.3f}")
                        except ValueError:
                            print(f"[manual] invalid input: {text}")

                    print(f"[manual] AIG X current={manual_x:.3f}; input> ", end="", flush=True)

            except Exception as e:
                print()
                print(f"[manual] stdin error: {e}")
                return 1

            if now - last_manual_update >= args.send_period:
                steering = manual_x
                target_x, smooth_x, joystick_x = apply_steering_update(
                    args,
                    steering,
                    speed_kmh,
                    smooth_x,
                )
                last_manual_update = now

        else:
            # Reconnect state machine.
            # Important:
            #   - Never let a failed reconnect kill zonal_app.
            #   - While AIG is disconnected or stale, send X=0 but keep sending speed to RP2040.
            if aig_json_sock is None:
                aig_connected = False

                if now - last_aig_connect_try >= args.aig_reconnect_interval:
                    last_aig_connect_try = now
                    aig_json_sock, aig_json_file = try_connect_aig_json(args)
                    aig_connected = aig_json_sock is not None
                    if aig_connected:
                        last_aig_rx = now
                        last_aig_status_print = 0.0
                        smooth_x = 0.0
                        joystick_x = 0.0
                        target_x = 0.0

                joystick_x = 0.0
                smooth_x = 0.0
                target_x = 0.0

            else:
                try:
                    r, _, _ = select.select([aig_json_sock], [], [], 0.001)
                    if r:
                        line = aig_json_file.readline()
                        if not line:
                            raise RuntimeError("AIG JSON disconnected")

                        d = json.loads(line)
                        steering = float(d.get("steering", 0.0))
                        last_aig_rx = now

                        target_x, smooth_x, joystick_x = apply_steering_update(
                            args,
                            steering,
                            speed_kmh,
                            smooth_x,
                        )

                except Exception as e:
                    print(f"[d3g] AIG JSON lost: {e}")
                    close_aig_json(aig_json_sock, aig_json_file)
                    aig_json_sock = None
                    aig_json_file = None
                    aig_connected = False

                    # Fail-safe steering while AIG is down.
                    joystick_x = 0.0
                    smooth_x = 0.0
                    target_x = 0.0

            # Stale data fail-safe.
            #
            # Important:
            #   If AIG reboots, the old TCP connection can remain half-open from D3G's point of view.
            #   In that case select()/readline() may not raise an exception promptly.
            #   So "stale" must eventually force-close the old socket and enter reconnect state.
            if aig_json_sock is not None and (now - last_aig_rx) > args.aig_stale_timeout:
                stale_sec = now - last_aig_rx

                if now - last_aig_status_print >= 1.0:
                    print(f"[d3g] AIG JSON stale for {stale_sec:.2f}s -> send X=0")
                    last_aig_status_print = now

                joystick_x = 0.0
                smooth_x = 0.0
                target_x = 0.0

                if stale_sec >= args.aig_stale_reconnect_timeout:
                    print(f"[d3g] AIG JSON stale for {stale_sec:.2f}s -> close old socket and reconnect")
                    close_aig_json(aig_json_sock, aig_json_file)
                    aig_json_sock = None
                    aig_json_file = None
                    aig_connected = False
                    last_aig_connect_try = 0.0
                    last_aig_rx = -999.0

        # 3) RP2040으로 최종 joystick_x + speed_kmh 전송
        if now - last_serial_send >= args.send_period:
            send_x = args.joystick_x_sign * joystick_x

            if ser is not None:
                ser.write(f"S,{send_x:.3f},{speed_kmh:.3f}\n".encode("ascii"))

            if now - last_serial_debug >= 0.5:
                mode_str = "manual" if args.manual_aig_x else "aig"
                manual_part = f"manual_x={manual_x:.3f} " if args.manual_aig_x else ""

                (
                    active_gain,
                    active_alpha,
                    active_max_step,
                ) = get_speed_control_profile(
                    args,
                    speed_kmh,
                )

                if args.manual_aig_x:
                    aig_part = "aig_json=manual"
                else:
                    if aig_json_sock is None:
                        aig_part = "aig_json=DISCONNECTED"
                    elif (now - last_aig_rx) > args.aig_stale_timeout:
                        aig_part = f"aig_json=STALE({now - last_aig_rx:.1f}s)"
                    else:
                        aig_part = "aig_json=OK"

                print(
                    f"\n[d3g_serial] mode={mode_str} "
                    f"{aig_part} "
                    f"speed={speed_kmh:.1f} "
                    f"gain={active_gain:.3f} "
                    f"alpha={active_alpha:.3f} "
                    f"max_step={active_max_step:.3f} "
                    f"{manual_part}"
                    f"model_x={steering:.3f} "
                    f"target_x={target_x:.3f} "
                    f"smooth_x={smooth_x:.3f} "
                    f"joystick_x={joystick_x:.3f} "
                    f"send_x={send_x:.3f} "
                    f"send=S,{send_x:.3f},{speed_kmh:.3f}"
                )
                if args.manual_aig_x:
                    print(f"[manual] AIG X current={manual_x:.3f}; input> ", end="", flush=True)
                last_serial_debug = now

            last_serial_send = now

        # 4) AIG 모델의 현재 속도 입력용 speed_kmh 전송
        if now - last_state_send >= args.send_period:
            try:
                send_state_to_aig(
                    aig_state_sock,
                    args.aig_ip,
                    args.aig_state_port,
                    speed_kmh,
                )
            except Exception as e:
                print(f"[d3g] AIG state UDP send error: {e}")
            last_state_send = now


if __name__ == "__main__":
    main()
