# Running the app

- [A new computer](#a-new-computer) · [Phones](#phones) · [People and passwords](#people-and-passwords) · [HTTPS](#https) · [Dead spots](#dead-spots)
- [Backup and restore](#backup-and-restore) · [Database](#database) · [Updating](#updating) · [Docker](#docker) · [Graphics card](#graphics-card) · [Settings](#settings) · [When something is wrong](#when-something-is-wrong)

## A new computer

Any PC with 8 GB of memory and Python 3.11 or newer. No graphics card is needed. The programs and models take about 3 GB of disk; plan 8 to 10 MB for each registered log (two photos and what is made of them).

```powershell
git clone <address of this repository>
cd SRS_Image_Detection
python -m venv .venv
.\.venv\Scripts\Activate.ps1        # Linux and macOS: source .venv/bin/activate
pip install -r requirements.txt
uvicorn src.api:app --host 0.0.0.0 --port 8000
```

Always start it **in this folder**: the models, settings and data are found from there. Open `http://localhost:8000` on the computer itself and make the first account.

**Models.** `models/best.pt` (loading videos) and `models/prompt_cache/` are in git. `mobile_sam.pt` (40 MB) and `yolov8s-worldv2.pt` (26 MB) are not: they are downloaded the first time a photo is read, so
do that once while online. For a computer without internet, copy both files into `models/`. After that nothing is fetched from the internet.

`models/prompt_cache/` holds the words the photo model looks for, already worked out. Without it a text model is loaded that needs about 1 GB more memory. After changing those words in the settings, make it again while online: `python scripts/build_prompt_cache.py`.

**Memory and disk.** A video needs about 1.5 GB of memory. Keep some gigabytes free on the system drive too: uploads pass through the temp folder, and Windows needs room there to extend its memory. Clips and the data for training
are not in git; copy `data/video_dataset/` by hand to train the video counter again.

**How fast.** On an office PC (i5-8500T) a cut end takes about 5 seconds and a truck photo 40 seconds to two minutes. Both happen in the background, one of each at a time. The first photo after a start takes longer, because the models are loaded then.

**Start by itself.** Windows: *Task Scheduler*, a task *at startup* that runs `<folder>\.venv\Scripts\python.exe` with `-m uvicorn src.api:app --host 0.0.0.0 --port 8000` and *Start in* set to the folder. Linux: a systemd service with the same command and `WorkingDirectory`.

## Phones

1. Start with `--host 0.0.0.0` and allow Python in the computer's firewall for **private** networks.
2. Connect the phone to the same Wi-Fi and scan the code under *People and phones*.
3. Sign in once. The phone stays signed in for `login.days` (14).

No app has to be installed. On HTTPS the browser also offers *Add to home screen*.

**Use plain `http` on your own Wi-Fi only.** It is not encrypted: somebody on the same network with the right tools could read a password or a photo. Never forward port 8000 to the internet; use HTTPS below.

## People and passwords

Everybody signs in with a name and a password. The first account is made in the browser on the computer that runs the app, and only there. It is an office account and adds the others under *People and phones*.

| | Yard | Office |
|---|---|---|
| Measure and register logs, load trucks, take photos, decide about doubtful ends | Yes | Yes |
| Release, reopen and deliver a truck, cancel a log that is in stock, reports, close a zone | No | Yes |
| Consignments by photo: start, check, sign off | Yes | Yes |
| Reopen a signed consignment, use the tools, manage people | No | Yes |

- Ten wrong passwords from one device, or twenty for one name, close the sign-in for five minutes. A new password ends the person's other sign-ins.
- A lost office password: `python scripts/accounts.py password "Name"`.
- In Docker the browser never counts as being on the same computer: make the first account with `docker compose exec timber-api python scripts/accounts.py add "Name" --role office`.
- `login.required: false` switches the login off. Do that only with `--host 127.0.0.1`.

## HTTPS

Needed before anybody uses the app from outside your own Wi-Fi, and for opening the app in a dead spot. Make the first office account before you start. The app stays closed to other computers (`--host 127.0.0.1`), and only the
HTTPS program in front of it can be reached. The sign-in cookie is then sent over HTTPS only.

- **Your own few phones, nothing open to the internet:** Tailscale on the computer and on each phone, with HTTPS certificates switched on in its admin page. Run `tailscale serve --bg 8000` and open the address it prints.
- **Your own domain name, on this computer:** point the name at your internet address, forward ports 80 and 443 to this computer, install [Caddy](https://caddyserver.com), then in this folder run `$env:TIMBER_DOMAIN = "timber.example.com"; caddy run`. It uses the `Caddyfile` here and gets the certificate by itself.
- **Your own domain name, in Docker:** put `TIMBER_DOMAIN=timber.example.com` in `.env` and run `docker compose -f docker-compose.yml -f docker-compose.https.yml up --build -d` (Compose 2.24.4 or later).

## Dead spots

| | Plain `http` | HTTPS |
|---|---|---|
| A photo taken without a connection is kept on the phone and sent later | Yes | Yes |
| The page stays usable for measuring while it is open | Yes | Yes |
| The page can be **opened** without a connection | No | Yes |

Measuring a new log works without a connection. Sizes appear once the photos have arrived, because the computer works them out. Trucks, stock and decisions need a connection.

- A photo leaves the phone only after the computer has answered. The line at the top says how many are waiting. Sending one twice is harmless.
- **Do not clear the browser's data while photos are waiting**, and do not use a private window: that is where they are kept.
- iPhones may clear the data of a page not opened for 7 days, unless it is on the home screen.

## Backup and restore

A backup needs the database **and** the photos. One command takes both while the app goes on running:

```powershell
python scripts/backup.py make E:/timber-backup
```

It writes the database of that moment to a folder with the date, copies only photos that are new, and reads the result back. Run it every evening with *Task Scheduler* (or cron), onto a disk that is not in this computer.

```powershell
python scripts/backup.py check E:/timber-backup --closely                 # every photo against its checksum
python scripts/backup.py restore E:/timber-backup --app-is-stopped        # the newest; or --of 2026-12-30-101500
```

Restoring keeps the present database beside it as `timber.db.replaced-<date>`, never deletes a photo, and does not touch the settings. **Try a restore once**, on another computer, before you need it.

A backup holds accounts, names and photos: keep it where only you can reach it. The `.env` file is not in it.

## Database

| `database.use` | For | What to set up |
|---|---|---|
| `sqlite` (default) | One computer; works without internet | Nothing. Everything is in `data/private/timber.db` |
| `postgres` | Neon, Supabase, Amazon RDS or Aurora, or your own Postgres | `TIMBER_DATABASE_URL=postgresql://...` in a `.env` file in this folder (it is not in git, as it holds a password) |

To change databases: stop the app, run `python scripts/copy_records.py --from sqlite --to postgres` (or the other way round), change `database.use`, start the app. The command copies loads, accounts and the whole yard, compares the copy with the original and never replaces a
different record. `/health` names the database in use.

- Photos, videos and reports stay files under `data/outputs`, whichever database is used.
- **One running app for one database.** Two would not see each other's new logs until restarted.
- Keep the SQLite file on a local disk, not on a network drive.
- A connection to another computer is always encrypted. The tables are in a schema called `timber`, because Supabase publishes the `public` one on the web.
- Loads and accounts of versions that kept them in files: `python scripts/copy_records.py --from files --to sqlite`.

## Updating

1. Make a backup.
2. Stop the app, `git pull`, `pip install -r requirements.txt`, start it.

New tables are made at the first use; existing records are not changed. Going back to an older version after that is refused, so restore the backup if you have to.

## Docker

```bash
docker build -t timber-cv-api:cpu .
docker run --rm -p 8000:8000 -v "$(pwd)/config:/app/config" -v "$(pwd)/models:/app/models" -v "$(pwd)/data:/app/data" timber-cv-api:cpu
```

Put `mobile_sam.pt` and `yolov8s-worldv2.pt` in `models/`, or they are downloaded again with every new container.

## Graphics card

An NVIDIA card is used by itself when PyTorch was installed with CUDA:

```bash
pip install --index-url https://download.pytorch.org/whl/cu124 torch torchvision
```

or with Docker, `docker compose up --build -d` (`Dockerfile.gpu`, CUDA 12.4). `/health` says `"device": "cuda"`. This has not been measured: the times above are all from a computer without one. Only outlining gets faster; recognising runs on the processor either way.

## Settings

`config/settings.yaml` explains each one. Restart after a change. Any setting can also be given as an environment variable, `TIMBER__SECTION__NAME`, for example `TIMBER__MEASUREMENT__MARKER_CM=20`; a name that does not exist stops the app at start.

| Variable | For |
|---|---|
| `TIMBER_DATABASE_URL` | Address of the Postgres, with its password. Also read from `.env` |
| `TIMBER_CONFIG_PATH` | Another settings file |
| `TIMBER_DOMAIN`, `TIMBER_APP` | The domain name for Caddy, and where the app listens |
| `FORWARDED_ALLOW_IPS` | Who may say what a visitor's address is; set by `docker-compose.https.yml` |
| `TIMBER_TEST_POSTGRES_URL`, `TIMBER_TEST_BROWSER`, `TIMBER_TEST_PICTURES` | Tests only: a Postgres to run on, another browser, a folder for pictures of the screens |

Before the figures are used for payment: check `measurement.basis`, `measurement.end`, the size of the printed marker, and set `measurement.rule_confirmed: true`.

**Lens.** Optional: `python scripts/calibrate_camera.py pattern` prints a sheet, `... solve <folder of photos>` measures how much the lens of one phone bends and keeps it for that phone, lens and zoom.

## When something is wrong

| What you see | What it is |
|---|---|
| The page does not open on the phone | Other Wi-Fi, or the firewall. Try the address on the computer itself first |
| "No connection" or "Sending" does not go away | The phone cannot reach the computer, or the sign-in has run out. Open the page and sign in again; nothing is lost |
| A photo stays on *Reading* | The computer is working on others. After a restart it goes on where it was. After three failures it says what is wrong |
| "The computer ran out of memory" | Close other programs. 8 GB is enough for the app, not for the app beside a browser with many pages |
| Everything is refused as *not in line* | The marker stands on the ground or at an angle. It belongs flat beside the cut end, level with it |
| Sizes are all too large or too small by the same share | The printed marker is not 15.0 cm. Measure it and set `measurement.marker_cm` |
| "Server error. See the server log." | The cause is in the last lines of the server log, below |

**The server log** is `data/private/logs/timber.log`, one line of JSON for each event with the time in UTC: requests that changed something, were refused, failed or took over two seconds; every piece of background work with how long it
took; and each failure with its cause. It never grows over 30 MB. It holds the addresses of the devices, but no passwords and nothing that was typed. The last failures:

```powershell
Get-Content data\private\logs\timber.log -Tail 500 | ConvertFrom-Json | Where-Object level -ne "info" | Format-List at, what, error
```

`server_log.file: null` switches it off. Who measured, decided or released what is not in it: that is in the history of each log and truck, and in the reports.
