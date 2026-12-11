# Wood Stove Monitor

A Python-based project for monitoring a wood stove’s performance and surrounding 
environment.  
The system tracks:

- **Flue / Stove Temperature (°F)**
- **Room Temperature (°F)**
- **Room Humidity (%)**

All readings are stored in a **SQLite3 database**, and an optional **Dash web app**
provides real-time visualization and historical analysis.

---

## Features

### Data Collection
- Captures stove and room environment data.
- Stores measurements in a lightweight SQLite3 database for persistence.

### Web App
- **Table View**: Displays recent readings and rates of change in units per minute.
  - Cells are highlighted based on acceptable value ranges.
  - The dashboard shows sample age and marks live values unavailable once the
    last sample is older than 30 seconds or three sample intervals, whichever is longer.
  - Rates use valid samples in the configured rate window. A gap longer than
    three sample intervals or a missing channel reading breaks the rate history.
- **Graph View**: Shows historical trends with selectable timeframes. The time
  axis uses UTC and hover labels show the monitor's local time and time zone.
- **Video Stream**: Relays the camera's H.264 feed over WebRTC on the local
  network without server-side transcoding or a public STUN server.

### Alerts
- Utilize a telegram bot to send notifications to a phone based on acceptable
    variable ranges

---

## Installation

The dependency files are split by role:

```sh
python3 -m venv .venv
python3 -m pip install -r requirements/dev.txt
```

Python 3.11 or newer is required for `requirements/dashboard.txt` (aiortc).
The collector can still run on Python 3.10.
On macOS, use `brew install python@3.12` (or `uv venv --python 3.12` if
using `uv`) before creating the virtual environment.

`requirements/base.txt` is sufficient for the collector, diagnostics, and
watchdog. Install `requirements/pi.txt` on a Raspberry Pi for the sensor
drivers, and `requirements/dashboard.txt` where the Dash UI and camera support
are needed. The old combined `requirements.txt` is intentionally not used.

## macOS Simulated Setup

The simulated reader does not import Raspberry Pi packages, so it is suitable
for development and commissioning on macOS. It must be selected explicitly;
`auto` and `hardware` both fail if Pi hardware initialization fails, preventing
synthetic readings from entering a production database:

```sh
cp .env_template .env
mkdir -p runtime
WSM_DB_PATH="$PWD/runtime/house_environment.db" \
  .venv/bin/python src/rpiacqscript.py --sensor-mode simulated --samples 3
WSM_DB_PATH="$PWD/runtime/house_environment.db" \
  .venv/bin/python src/rpiacqscript.py --sensor-mode simulated --diagnose
```

Use `--once` for a single sample. Set `WSM_CAMERA_ENABLED=false` in `.env` on
macOS unless an RTSP camera is available. The dashboard is optional; the
collector, database, metrics, and tests do not require Dash, pandas, aiortc,
or Raspberry Pi packages.

## Raspberry Pi Services

For a Pi deployment, create `/opt/ws-monitor`, a virtual environment there,
and install `requirements/pi.txt` and `requirements/dashboard.txt` as needed.
If your dashboard virtual environment uses Python 3.10, create a new virtual
environment using Python 3.11 or newer, install the dashboard requirements,
and point the dashboard unit's `ExecStart` at the new interpreter. You can
keep the existing collector environment or install both sets of requirements
into the new environment.
Copy `.env_template` to `/etc/ws-monitor/ws-monitor.env`, set the Telegram and
camera values, and use a persistent runtime database path such as:

```text
WSM_DB_PATH=/var/lib/ws-monitor/house_environment.db
WSM_SENSOR_MODE=hardware
```

Create `/var/lib/ws-monitor` with ownership for the service user, or keep the
existing absolute `WSM_DB_PATH` in the environment file. Render the service files
from the checkout. Set `--root`, `--user`, `--env-file`, and the interpreter paths
to match your installation. If you use one environment, omit `--dashboard-python`.
Set `--port` to the dashboard port when it differs from 8050. The renderer only
writes unit files into the output directory.

```sh
wsm_units=$(mktemp -d)
python3 deploy/render-units.py --root /opt/ws-monitor --user pi --output "$wsm_units"
sudo install -m 0644 "$wsm_units"/ws-monitor-{collector,dashboard}.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ws-monitor-collector.service
sudo systemctl enable --now ws-monitor-dashboard.service
```

Unit naming: the canonical service names are `ws-monitor-collector.service`,
`ws-monitor-dashboard.service`, and `ws-monitor-watchdog.service` (below).
Deployments that predate the rename may still be running as `rpiacqscript.service`,
`dashweb.service`, and `dashweb-watchdog.service`; after the rename migration
those old names are just aliases of the canonical units and keep working. If
your old names are separate units, stop and disable them when switching to
the canonical services to avoid running two collectors.
For existing installs, copy the rendered units over your service files, run
`systemctl daemon-reload`, and restart the collector and dashboard. Preserve
the existing environment file and database path.

### Resilience and automatic recovery

The dashboard service is hardened against three failure modes:

1. **Process crash** — `Restart=always` + `RestartSec=3` in the unit file makes
   systemd relaunch it immediately, and `TimeoutStopSec=10` forces a fast
   `SIGKILL` if a shutdown ever hangs.

2. **Process hang (alive but unresponsive)** — the app exposes a lightweight
   liveness endpoint `GET /_healthz` (returns 200 whenever Flask can serve).
   The optional `ws-monitor-watchdog.service` polls it every 15 s and runs
   `systemctl restart ws-monitor-dashboard.service` after 3 consecutive failures
   (min 90 s between restarts to avoid thrash):

   ```sh
   sudo install -m 0755 deploy/scripts/ws-monitor-watchdog.sh /usr/local/sbin/ws-monitor-watchdog.sh
   sudo install -m 0644 "$wsm_units/ws-monitor-watchdog.service" /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now ws-monitor-watchdog.service
   ```

   Watchdog activity is logged under the `ws-monitor-watchdog` journal tag; the
   app logs `WEBRTC:` lines for in-process restarts.

3. **Camera/RTSP outage or abandoned signaling** — inside the WebRTC loop the
   app runs two background coroutines:
   - `_monitor_player_health()` subscribes a probe track to the relay every
     10 s; if no frame arrives within 5 s across 2 consecutive checks it
     recreates the player/relay in-place (browsers reconnect within ~3 s).
   - `_sweep_stale_peers()` expires unanswered offers (30 s) and peer
     connections stuck in `new`/`connecting` (60 s), preventing orphaned
     peer objects from accumulating (the "no video after a stray offer"
     failure mode).

The camera accepts POST offers. The default limit is four peers, including
pending negotiations, with rate limits on incoming offers. Set
`WSM_WEBRTC_MAX_PEERS` if your installation needs a different viewer limit.
Open pages resume reconnecting if you bring the tab back into view.

Use `GET /_readyz` to check collector data freshness independently of dashboard
liveness. It returns 503 when samples are stale, absent, or unreadable. When
`WSM_DASHBOARD_PASSWORD` is set, monitors must send credentials to `/_readyz`
and to non-loopback `/_healthz`. The bundled loopback `/_healthz` probe is exempt.
If an environment-file dashboard port is set, use that same port when rendering.

The collector service reports readiness after the first committed sample. The
startup timeout is 60 seconds. After startup, systemd restarts a collector that
stops committing samples for 60 seconds or three configured sample intervals,
whichever is longer. Update the collector service file to enable this behavior.

The collector saves threshold alerts in the same transaction as the sensor
sample. Stove alerts use a dedicated delivery worker so room, humidity and
sensor-health messages cannot occupy that worker. Delivery attempts have a
10-second end-to-end deadline by default. Set
`TELEGRAM_REQUEST_TIMEOUT_SECONDS` to change it. A failed send leaves the
alert queued. If Telegram accepts a request just before a timeout or crash,
a later retry can duplicate the message.

Each threshold rule rearms after two consecutive valid readings on the clear
side of the threshold. The 150-second cooldown applies to reminders during the
same episode. A new episode can alert immediately. Delayed messages include the
first observation time and the most extreme value collected before dispatch.
Failed attempts retain the peak for the retry. An extreme rejected reading
queues a distinct possible-over-temperature or probe-fault alert without
displaying the suspect value as a valid reading.

The dashboard shows whether the stove probes are available, the oldest pending
stove alert, and Telegram acceptance times for automatic and test sends.
`/_readyz` reports collector freshness and also exposes `probe_status` and
`probes` for the flue and stove top. The HTTP status remains a collector-freshness
check. Missing Telegram configuration is reported in the collector journal.
Flue high-temperature alerts start at 425°F. The live tile turns red at 450°F.

### Collector outage notifications

The optional collector health timer checks the sample database every 15 seconds.
It sends one Telegram outage alert when the last sample is older than 30 seconds
or three configured sampling intervals, whichever is longer. If the database
is empty or unavailable, the check allows the same grace period from its first
observation. It retries failed notifications at the next check and sends a
recovery message once fresh samples return after a reported outage. The check
runs without the dashboard. It needs the Pi and its Telegram connection to be
up to deliver alerts.

Install the timer and its service with the same checkout path, user, and
environment file as the collector. Start the timer after upgrading both services.

```sh
sudo install -m 0644 "$wsm_units/ws-monitor-collector-health.service" /etc/systemd/system/
sudo install -m 0644 "$wsm_units/ws-monitor-collector-health.timer" /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ws-monitor-collector-health.timer
```

### External heartbeat

The local outage timer needs the Pi and its internet connection to send Telegram
messages. To detect their loss, configure an external heartbeat monitor with a
one-minute interval plus a grace period and its own notifications. Put its
secret HTTPS check-in URL in `WSM_HEARTBEAT_URL` in the Pi's service environment
file. Render and install the optional heartbeat units:

```sh
sudo install -m 0644 "$wsm_units"/ws-monitor-heartbeat.{service,timer} /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now ws-monitor-heartbeat.timer
```

The timer checks in only while the collector is writing fresh samples. The
external service sends the missed-heartbeat notification. The app does not
need an inbound public URL.

### Database upgrade

Stop the collector and dashboard before upgrading and start both with the
new code. Startup upgrades the alert queue to track separate episodes and
retains pending alerts. Earlier collector releases use a different queue
schema. The historical sample migration retains the original rows and adds an indexed Unix
timestamp (`sampled_at`). Existing wall-clock timestamps are interpreted in
the Pi's local time zone. Older readings recorded during the repeated hour at
the end of daylight saving time may be an hour off because the original rows
have no UTC offset. New rows record an explicit UTC timestamp. Retention uses
elapsed 24-hour days. Use `sampled_at` for external queries and chronological
exports. Legacy `datetime` strings remain in their original local-time format.

### STT MAX31856 startup repair

The STT MAX31856 on GPIO D6 has a hardware defect that restores corrupted
threshold registers after power loss. Collector startup restores its known-good
full-range defaults and clears the latched fault status. If initialization or
repair fails, STT is unavailable and the collector retries every 30 seconds
while continuing to record the other sensors. Three rejected STT samples
trigger another repair attempt during collection. MAX31856 conversions that
stall for two seconds or report a probe fault are saved as missing readings.
The freeze heuristic compares
only the two thermocouples. DHT11 backoff gaps are saved as missing values and
skipped in the consecutive failed-read counter.

## Runtime Checks and Diagnostics

Check service state and recent logs with:

```sh
systemctl status ws-monitor-collector.service
journalctl -u ws-monitor-collector.service -n 100 --no-pager
```

The journal is the default log destination. If `WSM_LOG_DIR` is configured,
the collector also keeps 5 MB per log file with up to three rotated copies.

Run sensor diagnostics without writing a sample:

```sh
WSM_DB_PATH=/var/lib/ws-monitor/house_environment.db \
  .venv/bin/python src/rpiacqscript.py --diagnose --sensor-mode hardware
```

The database path is controlled by `WSM_DB_PATH` and parent directories are
created by the database connection layer. Keep the database outside the code
checkout on the Pi so upgrades do not overwrite runtime state. SQLite WAL
sidecars and local databases are ignored by git.

`WSM_SAMPLE_INTERVAL` and `WSM_HISTORY_DAYS` override saved settings only when
set. With no overrides, an existing database keeps its settings. New databases
start at 5 seconds and 7 days. Retention uses the same local time as stored
samples, and the collector enforces a minimum 2-second sample interval.

The dashboard listens on all interfaces by default for home LAN access. Set
`WSM_DASHBOARD_BIND=127.0.0.1` for local or reverse-proxy use. Set a nonempty
`WSM_DASHBOARD_PASSWORD` to require a browser login on the dashboard and camera
routes. The default username is `stove` and can be set with
`WSM_DASHBOARD_USERNAME`. Use HTTPS if sending these credentials across an
untrusted network. Dashboard test messages are limited to one attempt every 30
seconds.

---

## Project Structure

ws-monitor/
├─ src/
│  ├─ assets/
│  │  ├─ clientside.js
│  │  └─ favicon.ico
│  ├─ resources/             # hardware/static resources only
│  ├─ dashwebapp.py
│  ├─ paths.py
│  ├─ rpiacqscript.py
│  ├─ telegramAlert.py
│  └─ watchDog.py
├─ tests/
│  ├─ test_database_sensors.py
│  └─ test_runtime_behaviors.py
├─ deploy/systemd/
├─ requirements/
├─ .env
├─ .gitignore
├─ README.md
└─ requirements/dev.txt
