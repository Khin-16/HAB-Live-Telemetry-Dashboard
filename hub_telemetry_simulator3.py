import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.animation import FuncAnimation
import threading, time, json,io
from datetime import datetime, timezone
from collections import deque

try:
    import requests
    _REQ = True
except ImportError:
    _REQ = False

with open("config.json", "r") as f:
    cfg = json.load(f)

with open("PHASE_COLORS.json", "r") as f:
    PHASE_COLORS = json.load(f)


# ══════════════════════════════════════════════════════════════════
# SIMULATION STATE  (shared between threads)
# ══════════════════════════════════════════════════════════════════

class SimState:
    """
    Thread-safe rolling buffer of simulation telemetry.
    A background thread calls .tick() every second.
    The animation thread reads .snapshot() to draw.
    """

    def __init__(self, cfg):
        self.cfg   = cfg
        self.lock  = threading.Lock()
        self.rng   = np.random.default_rng(seed=42)
        self.t_now = 0.0          # current sim time (seconds)
        self.running = True

        # Pre-compute the full true altitude profile
        dt  = cfg["dt"]
        t_end = cfg["t_land"]
        self._t_full = np.arange(0, t_end + dt, dt)
        self._h_full = self._compute_profile(self._t_full, cfg)
        self._v_full = np.gradient(self._h_full, dt)
        self._a_full = np.gradient(self._v_full, dt)

        # Rolling buffers (deques drop oldest when full)
        maxlen = int(cfg["t_land"] / cfg["dt"]) + 10
        self.times   = deque(maxlen=maxlen)
        self.alt_true = deque(maxlen=maxlen)
        self.alt_baro = deque(maxlen=maxlen)
        self.velocity = deque(maxlen=maxlen)
        self.accel_true = deque(maxlen=maxlen)
        self.accel_sim  = deque(maxlen=maxlen)
        self.phases     = deque(maxlen=maxlen)

        # Stats updated each tick
        self.max_alt   = 0.0
        self.phase_now = "Ascent"

    # ── True flight profile ───────────────────────────────────────

    @staticmethod
    def _sigmoid(x, w=200):
        return 1.0 / (1.0 + np.exp(-x / w))

    def _compute_profile(self, t, cfg):
        h  = np.zeros_like(t)
        ta = cfg["t_ascent_end"]
        tb = cfg["t_burst"]
        h0 = cfg["alt_ground"]
        hf = cfg["alt_float"]
        ar = cfg["ascent_rate"]
        dr = cfg["descent_rate"]
        for i, ti in enumerate(t):
            if ti <= ta:
                h[i] = min(h0 + ar*ti*(1 - 0.5*self._sigmoid(ti-ta+300)), hf)
            elif ti <= tb:
                h[i] = hf + 30*np.sin(2*np.pi*(ti-ta)/600)
            else:
                e    = ti - tb
                h[i] = max(hf + dr*(1 - 0.4*self._sigmoid(e-60,20))*e, h0)
        return np.clip(h, h0, hf)

    def _phase(self, ti):
        cfg = self.cfg
        if   ti <= cfg["t_ascent_end"]: return "Ascent"
        elif ti <= cfg["t_float_end"]:  return "Float"
        elif ti <= cfg["t_burst"]:      return "Pre-Burst"
        else:                           return "Descent"

    # ── One-second tick ───────────────────────────────────────────

    def tick(self):
        cfg  = self.cfg
        t    = self.t_now
        idx  = min(int(t / cfg["dt"]), len(self._h_full) - 1)

        h_true = self._h_full[idx]
        v_true = self._v_full[idx]
        a_true = self._a_full[idx]

        # Barometer noise
        baro = h_true + self.rng.normal(0, cfg["baro_noise_std"])
        # Spike anomaly
        if (cfg["inject_spike"] and
                abs(t - cfg["spike_time_s"]) < cfg["dt"]):
            baro += cfg["spike_magnitude"]
        # Dropout anomaly
        if (cfg["inject_dropout"] and
                cfg["dropout_start_s"] <= t <
                cfg["dropout_start_s"] + cfg["dropout_duration"]):
            baro = float("nan")

        # Accelerometer noise + bias + drift
        drift    = cfg["accel_drift_rate"] * t
        accel_s  = (a_true
                    + self.rng.normal(0, cfg["accel_noise_std"])
                    + cfg["accel_bias"]
                    + drift)

        phase = self._phase(t)

        with self.lock:
            self.times.append(t)
            self.alt_true.append(h_true)
            self.alt_baro.append(baro)
            self.velocity.append(v_true)
            self.accel_true.append(a_true)
            self.accel_sim.append(accel_s)
            self.phases.append(phase)
            self.max_alt   = max(self.max_alt, h_true)
            self.phase_now = phase

        self.t_now += cfg["dt"]
        if self.t_now > cfg["t_land"]:
            self.t_now = 0.0          # loop the simulation

    def snapshot(self):
        """Return a consistent copy of all buffers for plotting."""
        with self.lock:
            return {
                "times":      np.array(self.times),
                "alt_true":   np.array(self.alt_true),
                "alt_baro":   np.array(self.alt_baro),
                "velocity":   np.array(self.velocity),
                "accel_true": np.array(self.accel_true),
                "accel_sim":  np.array(self.accel_sim),
                "phases":     list(self.phases),
                "max_alt":    self.max_alt,
                "phase_now":  self.phase_now,
                "t_now":      self.t_now,
            }


# ══════════════════════════════════════════════════════════════════
# SONDEHUB POLLER  (background thread)
# ══════════════════════════════════════════════════════════════════

class SondePoller:
    """
    Polls SondeHub every SONDEHUB_POLL_S seconds in a daemon thread.
    Stores the latest real sonde track in self.real_times / self.real_alts.
    Thread-safe via self.lock.
    """

    API = "https://api.v2.sondehub.org"

    def __init__(self, cfg):
        self.cfg      = cfg
        self.lock     = threading.Lock()
        self.serial   = cfg.get("SONDEHUB_SERIAL", "").strip()
        self.duration = cfg.get("SONDEHUB_DURATION", "1h")
        self.poll_s   = cfg.get("SONDEHUB_POLL_S", 15)
        self.hdrs     = {"User-Agent": "PAST-HAB-LiveDash/5.0"}

        # Shared data (written by poller, read by animator)
        self.real_times  = np.array([])
        self.real_alts   = np.array([])
        self.real_vels   = np.array([])
        self.real_serial = ""
        self.status      = "Connecting…"
        self.last_poll   = 0.0
        self.n_packets   = 0

    def start(self):
        t = threading.Thread(target=self._loop, daemon=True)
        t.start()

    def _loop(self):
        while True:
            self._poll()
            time.sleep(self.poll_s)

    def _poll(self):
        if not _REQ:
            self.status = "requests not installed"
            return
        try:
            # Auto-pick serial on first call
            if not self.serial:
                self.serial = self._auto_pick()
                if not self.serial:
                    self.status = "No sondes found"
                    return

            url = f"{self.API}/sonde/?serial={self.serial}"
            r   = requests.get(url, timeout=12, headers=self.hdrs)
            r.raise_for_status()
            rows = r.json()
            if not rows:
                self.status = f"No data for {self.serial}"
                return

            df = pd.DataFrame(rows)
            df.columns = [c.lower() for c in df.columns]

            # altitude
            for alias in ("altitude","alt_m","height"):
                if alias in df.columns and "alt" not in df.columns:
                    df = df.rename(columns={alias:"alt"})
            if "alt" not in df.columns:
                self.status = "No alt column"
                return
            df["alt"] = pd.to_numeric(df["alt"], errors="coerce")

            # time
            if "datetime" in df.columns:
                df["dt_parsed"] = pd.to_datetime(
                    df["datetime"], utc=True, errors="coerce")
                df = df.dropna(subset=["dt_parsed","alt"])
                df = df.sort_values("dt_parsed")
                t0 = df["dt_parsed"].iloc[0]
                df["time_s"] = (df["dt_parsed"] - t0).dt.total_seconds()
            else:
                df = df.dropna(subset=["alt"])
                df["time_s"] = np.arange(len(df), dtype=float)

            t_arr = df["time_s"].values
            dt_s  = np.gradient(t_arr)
            dt_s[dt_s == 0] = 1e-6
            vel   = np.gradient(df["alt"].values) / dt_s

            with self.lock:
                self.real_times  = t_arr
                self.real_alts   = df["alt"].values
                self.real_vels   = vel
                self.real_serial = self.serial
                self.n_packets   = len(df)
                self.status      = (f"✓ {self.serial} "
                                    f"| {len(df)} pkts "
                                    f"| {df['alt'].max():.0f} m")
                self.last_poll   = time.time()

        except Exception as e:
            self.status = f"Poll error: {str(e)[:60]}"

    def _auto_pick(self):
        """Pick the sonde at the highest altitude right now."""
        try:
            url  = (f"{self.API}/sondes/telemetry"
                    f"?duration={self.duration}")
            r    = requests.get(url, timeout=15, headers=self.hdrs)
            r.raise_for_status()
            data = r.json()
            if not data:
                return ""
            best, best_alt = "", 0
            for serial, frames in data.items():
                pkts = list(frames.values())
                alts = [float(p.get("alt",0) or 0) for p in pkts
                        if p.get("alt") is not None]
                if alts and max(alts) > best_alt:
                    best_alt = max(alts)
                    best     = serial
            print(f"  🎯 Auto-selected sonde: {best} "
                  f"({best_alt:.0f} m)")
            return best
        except Exception as e:
            print(f"  ⚠  Auto-pick failed: {e}")
            return ""

    def get(self):
        with self.lock:
            return {
                "times":   self.real_times.copy(),
                "alts":    self.real_alts.copy(),
                "vels":    self.real_vels.copy(),
                "serial":  self.real_serial,
                "status":  self.status,
                "n_pkts":  self.n_packets,
            }


# ══════════════════════════════════════════════════════════════════
# SIMULATION BACKGROUND THREAD
# ══════════════════════════════════════════════════════════════════

def sim_thread(state: SimState):
    """Advances simulation by one tick every dt seconds (real time)."""
    dt = state.cfg["dt"]
    while state.running:
        t0 = time.perf_counter()
        state.tick()
        elapsed = time.perf_counter() - t0
        sleep_s = max(0.0, dt - elapsed)
        time.sleep(sleep_s)


# ══════════════════════════════════════════════════════════════════
# LIVE PLOT SETUP
# ══════════════════════════════════════════════════════════════════

def build_figure():
    fig = plt.figure(figsize=(16, 10), facecolor="#0D1117")
    fig.suptitle("HAB Live Telemetry Dashboard — PAST Aerospace",
                 fontsize=15, fontweight="bold", color="white", y=0.99)
    gs = gridspec.GridSpec(
        3, 2, figure=fig,
        hspace=0.50, wspace=0.32,
        left=0.07, right=0.97, top=0.94, bottom=0.07
    )
    axes = {
        "alt":    fig.add_subplot(gs[0, :]),   # full width
        "vel":    fig.add_subplot(gs[1, 0]),
        "accel":  fig.add_subplot(gs[1, 1]),
        "sensor": fig.add_subplot(gs[2, 0]),
        "hist":   fig.add_subplot(gs[2, 1]),
    }
    for ax in axes.values():
        ax.set_facecolor("#161B22")
        ax.tick_params(colors="white", labelsize=8)
        ax.spines[:].set_color("#30363D")
        ax.grid(color="#21262D", lw=0.5)
    return fig, axes


def style_ax(ax, title, xl, yl):
    ax.set_title(title, color="white", fontsize=9, pad=4)
    ax.set_xlabel(xl,   color="white", fontsize=8)
    ax.set_ylabel(yl,   color="white", fontsize=8)


# ── Status bar text drawn on the figure ───────────────────────────
_status_text = None

def _make_status(fig):
    global _status_text
    _status_text = fig.text(
        0.01, 0.003, "", fontsize=8,
        color="#888", family="monospace",
        va="bottom", ha="left"
    )


# ══════════════════════════════════════════════════════════════════
# ANIMATION UPDATE  — called every ANIM_INTERVAL_MS
# ══════════════════════════════════════════════════════════════════

def make_update(fig, axes, state: SimState,
                poller: "SondePoller | None", cfg):
    """Returns the FuncAnimation update function."""
    window = cfg["WINDOW_SECONDS"]

    def update(frame):
        snap  = state.snapshot()
        times = snap["times"]

        if len(times) < 2:
            return

        # Windowed view
        t_now  = times[-1]
        t_lo   = max(0, t_now - window)
        t_hi   = t_now + 10
        mask   = (times >= t_lo) & (times <= t_hi)
        tm     = times[mask] / 60        # minutes for x-axis

        # ── Altitude panel ────────────────────────────────────────
        ax = axes["alt"]
        ax.cla()
        ax.set_facecolor("#161B22")
        ax.spines[:].set_color("#30363D")
        ax.grid(color="#21262D", lw=0.5)

        h_true = snap["alt_true"]
        h_baro = snap["alt_baro"]

        ax.plot(tm, h_true[mask]/1000, "#3A86FF", lw=2,
                label="Sim: true alt", zorder=3)
        ax.plot(tm, h_baro[mask]/1000, "#FF9F1C", lw=0.9,
                alpha=0.7, label="Sim: baro (noisy)", zorder=2)

        # Real sonde overlay
        if poller is not None:
            real = poller.get()
            if len(real["times"]) > 1:
                ax.plot(real["times"]/60, real["alts"]/1000,
                        "#FF6B6B", lw=1.8, ls="--",
                        label=f"Real: {real['serial']}", zorder=4)

        # Phase background
        phases = snap["phases"]
        if mask.any():
            ph_arr = [phases[i] for i in np.where(mask)[0]]
            _shade_live(ax, tm, ph_arr)

        style_ax(ax, "Altitude — scrolling live view",
                 "Time (min)", "Alt (km)")
        ax.set_xlim(t_lo/60, t_hi/60)
        ax.legend(facecolor="#21262D", edgecolor="#30363D",
                  labelcolor="white", fontsize=8, loc="upper left",
                  ncol=3)

        # Phase + clock badge
        ph_color = PHASE_COLORS.get(snap["phase_now"], "#aaa")
        ax.annotate(
            f"  {snap['phase_now']}  │  "
            f"T+{int(t_now//60):02d}:{int(t_now%60):02d}  │  "
            f"Alt {snap['alt_true'][-1]/1000:.2f} km  │  "
            f"Max {snap['max_alt']/1000:.2f} km  ",
            xy=(0.5, 0.97), xycoords="axes fraction",
            ha="center", va="top", fontsize=9, color="white",
            bbox=dict(fc=ph_color, ec="none",
                      boxstyle="round,pad=0.3", alpha=0.85)
        )

        # ── Velocity panel ────────────────────────────────────────
        ax = axes["vel"]
        ax.cla()
        ax.set_facecolor("#161B22")
        ax.spines[:].set_color("#30363D")
        ax.grid(color="#21262D", lw=0.5)
        vel = snap["velocity"]
        ax.plot(tm, vel[mask], "#06D6A0", lw=1.5)
        if poller is not None:
            real = poller.get()
            if len(real["times"]) > 1:
                ax.plot(real["times"]/60, real["vels"],
                        "#FF6B6B", lw=1.2, ls="--", alpha=0.8)
        ax.axhline(0, color="#444", lw=0.8, ls="--")
        ax.set_xlim(t_lo/60, t_hi/60)
        style_ax(ax, "Vertical Velocity", "Time (min)", "m/s")
        # live readout
        if len(vel):
            ax.annotate(f"{vel[-1]:+.2f} m/s",
                        xy=(0.98, 0.95), xycoords="axes fraction",
                        ha="right", va="top", fontsize=9,
                        color="#06D6A0",
                        bbox=dict(fc="#0D1117", ec="#06D6A0",
                                  boxstyle="round,pad=0.3"))

        # ── True acceleration panel ───────────────────────────────
        ax = axes["accel"]
        ax.cla()
        ax.set_facecolor("#161B22")
        ax.spines[:].set_color("#30363D")
        ax.grid(color="#21262D", lw=0.5)
        at = snap["accel_true"]
        ax.plot(tm, at[mask], "#FFD166", lw=1.5)
        ax.axhline(0, color="#444", lw=0.8, ls="--")
        ax.set_xlim(t_lo/60, t_hi/60)
        style_ax(ax, "True Acceleration", "Time (min)", "m/s²")
        if len(at):
            ax.annotate(f"{at[-1]:+.4f} m/s²",
                        xy=(0.98, 0.95), xycoords="axes fraction",
                        ha="right", va="top", fontsize=9,
                        color="#FFD166",
                        bbox=dict(fc="#0D1117", ec="#FFD166",
                                  boxstyle="round,pad=0.3"))

        # ── Sensor vs true acceleration ───────────────────────────
        ax = axes["sensor"]
        ax.cla()
        ax.set_facecolor("#161B22")
        ax.spines[:].set_color("#30363D")
        ax.grid(color="#21262D", lw=0.5)
        asen = snap["accel_sim"]
        ax.plot(tm, at[mask],   "#FFFFFF", lw=1.0, alpha=0.5,
                label="True")
        ax.plot(tm, asen[mask], "#EF476F", lw=0.9, alpha=0.85,
                label="Sensor")
        ax.set_xlim(t_lo/60, t_hi/60)
        style_ax(ax, "Accelerometer: True vs Sensor",
                 "Time (min)", "m/s²")
        ax.legend(facecolor="#21262D", edgecolor="#30363D",
                  labelcolor="white", fontsize=7, loc="upper left")
        # bias readout
        if len(asen) and len(at):
            bias = float(asen[-1]) - float(at[-1])
            ax.annotate(f"bias {bias:+.3f} m/s²",
                        xy=(0.98, 0.95), xycoords="axes fraction",
                        ha="right", va="top", fontsize=9,
                        color="#EF476F",
                        bbox=dict(fc="#0D1117", ec="#EF476F",
                                  boxstyle="round,pad=0.3"))

        # ── Baro error histogram (rolling) ────────────────────────
        ax = axes["hist"]
        ax.cla()
        ax.set_facecolor("#161B22")
        ax.spines[:].set_color("#30363D")
        ax.grid(color="#21262D", lw=0.5)
        err = h_baro - h_true
        valid = err[~np.isnan(err)]
        valid = valid[np.abs(valid) < 200]
        if len(valid) > 5:
            ax.hist(valid, bins=40, color="#3A86FF",
                    edgecolor="#0D1117", alpha=0.85)
            mn = np.mean(valid)
            sd = np.std(valid)
            ax.axvline(mn, color="#FFD166", lw=1.5,
                       label=f"μ={mn:.1f}m  σ={sd:.1f}m")
            ax.legend(facecolor="#21262D", edgecolor="#30363D",
                      labelcolor="white", fontsize=7)
        style_ax(ax, "Baro Error Distribution (rolling)",
                 "Error (m)", "Count")

        # ── Status bar ────────────────────────────────────────────
        now_str = datetime.now().strftime("%H:%M:%S")
        sonde_s = ""
        if poller is not None:
            sonde_s = f" │ SondeHub: {poller.get()['status']}"
        _status_text.set_text(
            f"[{now_str}]  Sim T+{t_now/60:.1f} min  │  "
            f"Ticks: {frame+1}{sonde_s}"
        )

    return update


def _shade_live(ax, t_min, phases):
    if not phases:
        return
    prev, s = phases[0], t_min[0]
    for i, (ti, ph) in enumerate(zip(t_min, phases)):
        if ph != prev or i == len(phases) - 1:
            ax.axvspan(s, ti,
                       color=PHASE_COLORS.get(prev, "#aaa"),
                       alpha=0.07, lw=0)
            s, prev = ti, ph


# ══════════════════════════════════════════════════════════════════
# TERMINAL SUMMARY PRINTER  (prints every 3 s in background)
# ══════════════════════════════════════════════════════════════════

# ANSI colour codes so the summary pops in the terminal
_C = {
    "reset":  "\033[0m",
    "bold":   "\033[1m",
    "cyan":   "\033[96m",
    "green":  "\033[92m",
    "yellow": "\033[93m",
    "red":    "\033[91m",
    "blue":   "\033[94m",
    "gray":   "\033[90m",
    "white":  "\033[97m",
    "mag":    "\033[95m",
}

SUMMARY_INTERVAL_S = 1      # ← change this to print faster/slower


def _bar(value, vmin, vmax, width=20, fill="█", empty="░"):
    """Simple ASCII progress bar."""
    frac  = max(0.0, min(1.0, (value - vmin) / (vmax - vmin + 1e-9)))
    filled = int(frac * width)
    return fill * filled + empty * (width - filled)


def terminal_summary(state: SimState,
                     poller: "SondePoller | None",
                     cfg: dict):
    c      = _C
    t_land = cfg["t_land"]
    h_max  = cfg["alt_float"]
    first  = True

    # Number of lines the summary block occupies (used to move cursor up)
    BLOCK_LINES = 28

    while state.running:
        time.sleep(SUMMARY_INTERVAL_S)
        snap = state.snapshot()

        if len(snap["times"]) < 2:
            continue

        t_now   = snap["t_now"]
        phase   = snap["phase_now"]
        
        h_true  = float(snap["alt_true"][-1])
        h_baro  = snap["alt_baro"][-1]
        vel     = float(snap["velocity"][-1])
        a_true  = float(snap["accel_true"][-1])
        a_sens  = float(snap["accel_sim"][-1])
        bias    = a_sens - a_true
        max_alt = snap["max_alt"]
        now_str = datetime.now().strftime("%H:%M:%S")

        # Baro error stats (rolling, exclude NaN & spike outliers)
        err_arr = snap["alt_baro"] - snap["alt_true"]
        valid   = err_arr[~np.isnan(err_arr)]
        valid   = valid[np.abs(valid) < 200]
        baro_mean = float(np.mean(valid))   if len(valid) else 0.0
        baro_std  = float(np.std(valid))    if len(valid) else 0.0
        baro_ok   = not np.isnan(h_baro)

        # Altitude progress bar (0 → float ceiling)
        alt_bar   = _bar(h_true, 0, h_max)

        # Flight progress bar (0 → landing)
        flt_bar   = _bar(t_now, 0, t_land)

        # Velocity colour
        if   vel > 1.0:  vel_col = c["green"]
        elif vel < -1.0: vel_col = c["red"]
        else:            vel_col = c["yellow"]

        # Phase colour
        phase_col = {"Ascent":    c["blue"],
                     "Float":     c["green"],
                     "Pre-Burst": c["yellow"],
                     "Descent":   c["red"]}.get(phase, c["white"])

        # SondeHub line
        if poller is not None:
            real    = poller.get()
            sh_line = (f"  {c['cyan']}SondeHub{c['reset']}  "
                       f"{real['status']}")
            if len(real["times"]) > 1:
                sh_line += (f"  │  real alt "
                            f"{c['white']}{real['alts'][-1]:.0f} m{c['reset']}")
        else:
            sh_line = f"  {c['gray']}SondeHub   disabled{c['reset']}"

        # Anomaly flags
        flags = []
        if (cfg["inject_spike"] and
                abs(t_now - cfg["spike_time_s"]) < 5):
            flags.append(f"{c['red']}⚡ SPIKE ACTIVE{c['reset']}")
        if (cfg["inject_dropout"] and
                cfg["dropout_start_s"] <= t_now <
                cfg["dropout_start_s"] + cfg["dropout_duration"]):
            flags.append(f"{c['red']}📵 DROPOUT ACTIVE{c['reset']}")
        flag_line = "  " + "  ".join(flags) if flags else ""

        # Move cursor up to overwrite previous block (skip on first print)
        if not first:
            print(f"\033[{BLOCK_LINES}A", end="")
        first = False

        lines = [
            f"  {c['bold']}FLIGHT{c['reset']}",
            f"  {'─'*54}",
            f"  Phase       {phase_col}{c['bold']} {phase:<12}{c['reset']}",
            f"  Flight time {c['white']}T+ {int(t_now//60):02d}:{int(t_now%60):02d}{c['reset']}  "
            f"({c['gray']}{t_now/t_land*100:.1f}% complete{c['reset']})",
            f"  Progress    [{c['blue']}{flt_bar}{c['reset']}]",
            f"",
            f"  {c['bold']}ALTITUDE{c['reset']}",
            f"  {'─'*54}",
            f"  True alt    {c['white']}{h_true/1000:>7.3f} km{c['reset']}   "
            f"Max: {c['mag']}{max_alt/1000:.3f} km{c['reset']}",
            f"  Baro alt    "
            + (f"{c['white']}{h_baro/1000:>7.3f} km{c['reset']}"
               if baro_ok else f"{c['red']}  NaN (dropout){c['reset']}"),
            f"  Alt bar     [{c['cyan']}{alt_bar}{c['reset']}]  {h_true/1000:.1f}/{h_max/1000:.0f} km",
            f"",
            f"  {c['bold']}SENSORS{c['reset']}",
            f"  {'─'*54}",
            f"  Velocity    {vel_col}{vel:>+8.3f} m/s{c['reset']}",
            f"  Accel true  {c['yellow']}{a_true:>+8.5f} m/s²{c['reset']}",
            f"  Accel sens  {c['mag']}{a_sens:>+8.5f} m/s²{c['reset']}  "
            f"bias {c['red']}{bias:>+.4f}{c['reset']}",
            f"  Baro err    μ={c['white']}{baro_mean:>+6.2f} m{c['reset']}  "
            f"σ={c['white']}{baro_std:.2f} m{c['reset']}  "
            f"samples={len(valid)}",
            f"",
            sh_line,
            flag_line if flag_line else f"  {c['gray']}No anomalies active{c['reset']}",
            f"",
            f"  {c['gray']}Updates every {SUMMARY_INTERVAL_S}s  │  Ctrl+C to stop{c['reset']}",
        ]

        # Pad every line to fixed width so cursor overwrite is clean
        for ln in lines:
            # Strip ANSI for length calculation
            import re
            plain = re.sub(r'\033\[[0-9;]*m', '', ln)
            pad   = max(0, 58 - len(plain))
            print(ln + " " * pad)



def csv_saver(state: SimState, cfg):
    csv_path = cfg["csv_out"]
    while state.running:
        time.sleep(10)
        snap = state.snapshot()
        if len(snap["times"]) < 2:
            continue
        df = pd.DataFrame({
            "time_s":           snap["times"],
            "phase":            snap["phases"],
            "true_altitude_m":  np.round(snap["alt_true"], 2),
            "velocity_ms":      np.round(snap["velocity"], 4),
            "acceleration_ms2": np.round(snap["accel_true"], 5),
            "baro_altitude_m":  np.round(snap["alt_baro"], 2),
            "accel_sim_ms2":    np.round(snap["accel_sim"], 5),
        })
        df.to_csv(csv_path, index=False)

def main():
    # cfg = CONFIG.copy()

    print("\n╔══════════════════════════════════════════════════════════╗")
    print("║   HAB LIVE TELEMETRY DASHBOARD v5                        ║")
    print("║   Simulation updates every second  │  Close window to stop ║")
    print("╚══════════════════════════════════════════════════════════╝\n")

    # ── Simulation state ──────────────────────────────────────────
    state = SimState(cfg)

    # ── Start sim thread ──────────────────────────────────────────
    st = threading.Thread(target=sim_thread, args=(state,), daemon=True)
    st.start()
    print("  ✅ Simulation thread started (1 tick/second)")

    # ── SondeHub poller ───────────────────────────────────────────
    poller = None
    if cfg.get("SONDEHUB_ENABLED", True) and _REQ:
        poller = SondePoller(cfg)
        poller.start()
        print(f"  ✅ SondeHub poller started "
              f"(polling every {cfg['SONDEHUB_POLL_S']}s)")
    else:
        reason = ("requests not installed"
                  if not _REQ else "SONDEHUB_ENABLED=False")
        print(f"  ℹ  SondeHub disabled ({reason}) — sim only")

    # ── CSV saver ─────────────────────────────────────────────────
    cs = threading.Thread(
        target=csv_saver, args=(state, cfg), daemon=True)
    cs.start()
    print(f"  ✅ CSV auto-save every 10s → {cfg['csv_out']}")

    # ── Terminal summary printer ───────────────────────────────────
    ts_t = threading.Thread(
        target=terminal_summary, args=(state, poller, cfg), daemon=True)
    ts_t.start()
    print(f"  ✅ Terminal summary every {SUMMARY_INTERVAL_S}s\n")

    # ── Build figure ──────────────────────────────────────────────
    fig, axes = build_figure()
    _make_status(fig)

    # ── FuncAnimation ────────────────────────────────────────────
    update_fn = make_update(fig, axes, state, poller, cfg)
    ani = FuncAnimation(
        fig,
        update_fn,
        interval=cfg["ANIM_INTERVAL_MS"],
        cache_frame_data=False,
        blit=False,
    )

    print("  📊 Dashboard open. Close the window to stop.\n")
    print("  Controls:")
    print("    • Zoom/pan with matplotlib toolbar")
    print("    • Data auto-saves to CSV every 10 s")
    print("    • Ctrl+C in terminal to force-quit\n")

    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        state.running = False
        print("\n  Saving final CSV …")
        snap = state.snapshot()
        if len(snap["times"]) > 1:
            df = pd.DataFrame({
                "time_s":           snap["times"],
                "phase":            snap["phases"],
                "true_altitude_m":  np.round(snap["alt_true"], 2),
                "velocity_ms":      np.round(snap["velocity"], 4),
                "acceleration_ms2": np.round(snap["accel_true"], 5),
                "baro_altitude_m":  np.round(snap["alt_baro"], 2),
                "accel_sim_ms2":    np.round(snap["accel_sim"], 5),
            })
            df.to_csv(cfg["csv_out"], index=False)
            print(f"  ✅ Saved {len(df)} rows → {cfg['csv_out']}")
        print("  Done.\n")


if __name__ == "__main__":
    main()