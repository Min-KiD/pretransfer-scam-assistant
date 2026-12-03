# Deploying the app

Two machines:

- **App box**: any Linux VM with a public IP and Docker (e.g. a small cloud VM, 2 GB RAM). It runs the app, an HTTPS
  proxy, a watcher and the end of the GPU box's tunnel (`docker-compose.yml`). The paid models (Gemini, Claude) and
  Jev are called from here.
- **GPU box**: a rented NVIDIA GPU pod (no public port needed). It runs the fine-tuned chat model (vLLM, Qwen3-4B +
  the LoRA adapter from Hugging Face) and the PP-OCRv6 service, and dials the app box (`deploy/gpu/start.sh`).

```mermaid
flowchart LR
  user([visitor]) -- "HTTPS 443" --> caddy
  subgraph app box: docker compose
    caddy --> app
    watcher -- "/healthz, 1-token chat, OCR health" --> app & tunnel
    app -- "tunnel:8000 chat model, tunnel:8100 OCR" --> tunnel[tunnel sshd]
  end
  app -- "Gemini, Claude, Jev" --> cloud([model APIs])
  gpu[GPU box: vLLM + OCR on 127.0.0.1] -- "ssh -R, port 2222" --> tunnel
  watcher -- "pings" --> hc([healthchecks.io])
```

When the GPU box is down, nothing breaks for visitors: a chat turn falls back to the next model of `CHAT_MODELS`
(Gemini, then Claude) and the screenshot reading skips the OCR cross-check. The watcher's GPU check reports it.

## App box, from a fresh Ubuntu VM (about 15 minutes, estimated; the image build took 2 minutes in the rehearsal)

This path builds the images on the box from the code, as the rehearsals did. The live app box instead runs images
built from the same Dockerfiles ahead of time: see the next section.

1. Firewall: allow TCP 22, 80, 443 and 2222 in. Nothing else.
2. Docker:
   ```sh
   curl -fsSL https://get.docker.com | sudo sh
   sudo usermod -aG docker $USER && newgrp docker
   ```
3. The code: `git clone -b release <this repository> && cd pretransfer-scam-assistant`, or unpack the submission
   archive and `cd` into its folder
4. The tunnel key (once, on any machine): `ssh-keygen -t ed25519 -N "" -C gpu-tunnel -f tunnel_key`. The public half
   (`tunnel_key.pub`) goes into the app box's `.env`; the private half goes to the GPU box only.
5. `.env`: `cp .env.example .env`, then fill in at least

   | Setting | Value |
   |---|---|
   | `GEMINI_API_KEY`, `CLAUDE_API_KEY` | the model keys |
   | `DEMO_PASSWORD` | the one password of the test accounts `user1`..`user3` (customers) and `admin` (staff) |
   | `SESSION_SECRET` | `openssl rand -hex 32` (signs the login cookie) |
   | `CHAT_MODELS` | `local:qwen3-4b-e13c,gemini-3.5-flash-lite,anthropic:claude-haiku-5-5` |
   | `READER_MODELS`, `WRITER_MODELS` | `gemini-3.5-flash-lite,anthropic:claude-haiku-5-5` |
   | `APP_DOMAIN` | the box's public IP with dashes + `.sslip.io`, e.g. `203-0-113-7.sslip.io` (or a real domain) |
   | `TUNNEL_PUBKEY` | the one line of `tunnel_key.pub` |
   | `HC_APP_URL`, `HC_GPU_URL`, `HC_OCR_URL` | the three ping URLs (Alerts below); empty = the watcher only logs |
   | `JEV`, `TYPESAFE_API_KEY` | `on` and the key for the staff-queue score; else leave `JEV` empty |

   Leave `LOCAL_LLM_URL`, `OCR_URL`, `APP_DB` and `USAGE_LOG` empty: compose sets them.
6. Start: `docker compose up -d --build` (the first build takes about 2 minutes). The app seeds the demo accounts,
   the five demo reports and the demo world (`app/demo_world.json`, about 300 synthetic accounts) on its first start.
7. Read the tunnel's host key for the GPU box: `docker compose logs tunnel | grep "host key"`.
8. Check: `curl https://$APP_DOMAIN/healthz` answers `local` and `ocr` (the model chains only to the staff login);
   once the GPU box is up, `local.skipped` is false and `ocr.ok` is true.

Caddy gets the certificate on the first request (Let's Encrypt; ZeroSSL if Let's Encrypt refuses, e.g. a rate limit on
sslip.io). If the box cannot reach its own public IP (no hairpin NAT), set `PUBLIC_URL=http://app:8000` so the watcher
checks the app inside compose.

## App box from prebuilt images (how the live app box is run)

The live deployment uses this path, not the build above. The images are built from the same two Dockerfiles
(`Dockerfile`, `deploy/tunnel/Dockerfile`), by `.github/workflows/images.yml` when a `submission` tag is pushed,
stored on Docker Hub as `pretransfer_app` and `pretransfer_tunnel`, and pulled by digest: the box runs exactly the
image the digest names, whatever later happens to the tag. The box holds no code, only `docker-compose.yml`,
`deploy/Caddyfile` and `.env`.

1. Steps 1, 2 and 4 above (firewall, Docker, tunnel key).
2. Files: `docker-compose.yml` and `deploy/Caddyfile` of the tagged commit (from the submission archive, or
   `git show submission:docker-compose.yml` in any clone) in one folder, the Caddyfile under `deploy/`.
3. `.env` as in step 5 above, plus the two lines the workflow run prints in its summary:
   ```sh
   APP_IMAGE=<namespace>/pretransfer_app@sha256:...
   TUNNEL_IMAGE=<namespace>/pretransfer_tunnel@sha256:...
   ```
4. Start: `docker compose pull && docker compose up -d --no-build`. Compose needs no build context for this.
5. Steps 7 and 8 above.

Which commit runs: each image carries the commit it was built from in its `org.opencontainers.image.revision` label.
On the box: `docker inspect --format '{{ index .Config.Labels "org.opencontainers.image.revision" }}' $(docker
compose ps -q app)`. Anywhere: `docker buildx imagetools inspect "$APP_IMAGE" --format '{{ json .Image.Config.Labels
}}'`.

The workflow needs, in the repository's Actions settings, the variable `DOCKERHUB_USERNAME` (the Docker Hub
namespace) and the secret `DOCKERHUB_TOKEN` (an access token with read and write access). A tag named `rehearsal*`
runs the same workflow from any branch as a trial build, to test this path before the submission tag; it does push
real images to Docker Hub, under the rehearsal tag's name.

## GPU box (about 75 minutes from a fresh box to the first local answer in the rehearsal, about 25-30 minutes estimated on a rented pod; see below)

Requirements: one NVIDIA GPU with at least 16 GB (rehearsed on a 16 GB card; 24 GB gives the OCR more room), driver
580 or newer (the torch build needs CUDA 13.0: pick a CUDA 13 image/host), outbound internet, and disk for
`STATE_DIR`: on an ordinary disk 40 GB (26 GB used on the rehearsal server: 14 GB of venvs, 3 GB of package cache,
8 GB of base model); on a rented pod's volume disk (a network mount) 80 GB, because the same install took about 35
GB there, about 44 GB estimated with uv's cache (the venvs about 1.8 times their size on an ordinary disk), and a 50
GB volume disk ran into its quota. `STATE_DIR/uv-cache` may be deleted after a successful install: it only speeds up
a later reinstall. No inbound port. Root is not needed if `ssh`, `curl` and `gcc` are there (Triton compiles a small
C stub when vLLM starts); as root on a bare image the script installs them.

1. `git clone -b release <this repository> && cd pretransfer-scam-assistant`, or unpack the submission archive and
   `cd` into its folder
2. The private tunnel key: copy it to `STATE_DIR/tunnel_key` (default `/workspace/pretransfer-gpu/tunnel_key` when
   `/workspace` exists, else `.cache/gpu/tunnel_key` in the checkout), or set `TUNNEL_KEY` to where it is. Some rented
   disks ignore `chmod`: on a rented pod `/workspace` is a network mount where every file stays mode 666, and ssh
   refuses a private key that others can read. So `start.sh` never runs ssh from this file: at each start it copies
   the key with mode 600 to `/dev/shm/pretransfer-gpu-<uid>/tunnel_key` (memory of the box itself, a directory of mode
   700), checks that ssh accepts it, and removes the copy when it stops.
3. `deploy/gpu/gpu.env` (git-ignored; `KEY=VALUE` lines, read as text, so no quoting needed):
   ```sh
   ADAPTER_REPO=<owner>/<adapter repo>
   ADAPTER_REVISION=<commit of that repo>
   ADAPTER_SHA256=<sha256 of adapter_model.safetensors>
   HF_TOKEN=<token with read access to the adapter repo>
   TUNNEL_HOST=<app box public IP>
   TUNNEL_HOSTKEY=ssh-ed25519 AAAA...   # from step 7 of the app box; without it the first key seen is trusted
   ```
   `chmod 600 deploy/gpu/gpu.env`. On a disk that ignores `chmod` this has no effect: on a rented pod the checkout
   itself sits on `/workspace`, so `gpu.env`, which holds the model-repo token, stays readable by any user of the box;
   such a pod has one user.
4. Start: `nohup bash deploy/gpu/start.sh > start.log 2>&1 &`, then `tail -f start.log` until `running`. A last line
   `start.sh exited unexpectedly: exit code N` (with the failing command's line when bash gives it) means a step
   failed or the script stopped after the message just above it. A run started without `nohup` can end with its ssh
   session, and then it ends without that line (as does one killed with `kill -9`).

The first start installs uv, vLLM 0.34.0 and the OCR packages into venvs on uv's own Python 3.12 (14 GB; about 70
minutes on the rehearsal server, whose link gave about 4 MB/s: a pod's link is usually much faster, so expect less),
downloads the base model (8 GB, at `BASE_REVISION`) and the adapter (66,127,776 bytes, its sha256 checked; any other
file stops the script), loads vLLM (95 s) and the OCR models (86 s, including their 158 MB download). A second start
reuses all of it: on the rehearsal server (an ordinary disk) 54 s from start to `running` (vLLM 41 s, OCR 10 s); on a
rented pod about 12 minutes per restart, during which the chat runs on the fallback model. If an install step fails
on the network, run step 4 again: finished downloads stay in the package cache. On a rented pod (measured parts of
the trial, not one clean cold run) the vLLM install took 2 min 14 s and the OCR install 1 min 23 s, and the downloads
(8 GB) were done within 12 minutes of their start; on the next start the adapter was checked after 7 s, vLLM was
ready after 8.5 minutes (from the network mount, plus compile) and the OCR service 2.5 minutes later (with
its models' download). A later restart with nothing reinstalled took 11 min 39 s from `stop.sh` to `running`: vLLM
was ready 8 min 55 s after "starting vLLM" (about 6 minutes of Python imports from the venv on the network mount, 17 s
the weights, 111 s the engine's start, 50 s of it torch.compile, whose cache sits on the container's own disk and is
lost when the container restarts) and the OCR service 1 min 39 s after vLLM.
From these parts, a fresh pod is estimated at 25-30 minutes to the first local answer.
Right after `running` the script sends one chat completion to vLLM and one phone screenshot (the first
`web/samples/*.png`, in the request format of `core/ocr_check.py`) to the OCR service, so the first visitor does not
wait for first-request work; each logs one `warm-up:` line, and a failed one changes nothing else.
The script stays in the foreground and restarts vLLM, the OCR service or the tunnel when one exits (2 s, doubling to
60 s; measured: vLLM killed → answering again after about 70 s, OCR killed → back after 8 s); it stops only when
`nvidia-smi` fails three times in a row. Logs: `STATE_DIR/logs/{vllm,ocr,tunnel}.log`, cut at 50 MB. Stop:
`bash deploy/gpu/stop.sh` (also during an install; 1 to 2 s once running).

`start.sh` is not a system service: after the pod itself restarts, run step 4 again (on a pod, keep `STATE_DIR` on the
persistent `/workspace` volume so nothing is installed or downloaded again).

GPU memory on the rehearsal's 16 GB card with `GPU_UTIL=0.70`: vLLM 10.8 GB (KV cache 16,896 tokens, just above the
16,384-token context; each 0.01 less is about 1,100 tokens less, so on 16 GB 0.69 would not start), OCR 0.4 GB idle
and 3.3 GB after the largest test screenshot (2560 x 2560), 2.3 GB free. On a 24 GB card 0.70 gives vLLM about
16.8 GB and leaves about 7 GB.

### The GPU box died

Rent a new pod and do steps 1 to 4 there. Nothing changes on the app box: the new pod's tunnel arrives at the same
`tunnel:8000` and `tunnel:8100`. The app box's tunnel end drops a dead pod's connection after about a minute (77 s
for a frozen box in the rehearsal), so the new one can take the two ports. Meanwhile the visitors get Gemini (then
Claude) for the chat, and no OCR cross-check; while a frozen box still holds the tunnel, the first chat turn waits
`LOCAL_CHAT_TIMEOUT` (8 s) before Gemini answers, then the app skips the local model for 60 s.

When the app box comes back after an outage, the GPU box reconnects within 60 s (its back-off).

## Alerts

Create three checks on healthchecks.io (free plan), one per watcher check, each with period 1 minute and grace 5
minutes, and e-mail as the integration; put their ping URLs into `HC_APP_URL`, `HC_GPU_URL`, `HC_OCR_URL`, then
`docker compose up -d`. Every minute the watcher pings each URL (or URL`/fail`):

| Check | Fails when |
|---|---|
| app | `PUBLIC_URL/healthz` (default `https://APP_DOMAIN/healthz`) does not answer 200, or less than `DISK_MIN_GB` (2) is free on the data volume |
| gpu | the chat model does not answer a 1-token request through the tunnel within 15 s |
| ocr | the OCR service's `/health` does not answer 200 through the tunnel |

A check's reported state changes at most once per 5 minutes and nothing is pinged in the watcher's first 2 minutes,
so a flapping check sends one e-mail, not one per minute; after a recovery the check can stay "down" for up to 5
minutes. An outage shorter than the 1-minute round can go unseen (a 70-second vLLM restart fell between two rounds in
the rehearsal). When the pings stop altogether (the app box is down), healthchecks.io e-mails after the grace time.
The watcher also logs today's paid USD each round (no cap): `docker compose logs --tail 3 watcher`.

## Running it

| Task | Command (on the app box, in the folder of `docker-compose.yml`) |
|---|---|
| status | `docker compose ps`, `curl https://$APP_DOMAIN/healthz` |
| model calls and cost per day | `docker compose exec app python -m app.usage_report` |
| logs | `docker compose logs -f --tail 100 app` (also `watcher`, `caddy`, `tunnel`); 5 x 20 MB kept per container |
| Jev on or off | `JEV=on` or `JEV=` in `.env`, then `docker compose up -d` |
| OCR cross-check off | a line `OCR_URL=` (empty) in `.env`, then `docker compose up -d`; on the GPU box `OCR=off` in `gpu.env` and restart `start.sh` frees its GPU memory |
| new code | built on the box: `git pull && docker compose up -d --build`; prebuilt: the new digests in `APP_IMAGE` and `TUNNEL_IMAGE`, then `docker compose pull && docker compose up -d --no-build` |
| demo reset | any staff page, "Khôi phục dữ liệu mẫu" in its top bar (keeps sessions, so open chats finish); or, deleting every session too, `docker compose exec app python -m app.seed --reset` |
| change the password | new `DEMO_PASSWORD` in `.env`, then `docker compose up -d` (logged-in visitors stay logged in until `SESSION_SECRET` changes too) |
| restore a backup | `docker compose stop app watcher`, copy the file over `/data/app.sqlite` (below), `docker compose start app watcher` |

**Logins.** Customers `user1`, `user2`, `user3` use the transfer page, staff `admin` the four staff pages (a
customer gets 403 there), all with `DEMO_PASSWORD`; the login page lists the names, never the password. Logins last
14 days; 10 wrong passwords from one IP block that IP for 10 minutes (in memory: a restart forgets it). `/healthz`
needs no login.

**Demo data and what visitors change.** The app's first start adds the demo accounts and five demo reports for the
staff pages, and the demo world: about 300 synthetic accounts with their transfers, reports and staff-confirmed red
labels (`app/demo_world.json`, made offline in a checkout by `python -m app.build_world` from the E7 synthetic data;
the builder is not in the image; no real person or account). Its yellow accounts come from the app's own rules at
seeding. In the first file every report time was a day count too large, up to 69 days after the load; a hand check of
the staff page on 2 Dec found that "Không phải lừa đảo" left 21 of the 24 light-yellow seed accounts in the list, as
if a customer had reported them after the clear. The file now has the true report and opening times, with the same
accounts. The page's "Tài khoản thử" list
(`GET /demo/accounts`) names one account per behaviour; `user1`-`user3` each own one world account. A receiver is
"familiar" for a customer (no check offered) only if that customer paid it in the world, or paid it after their own
check about it ended "giống bình thường"; a "Bỏ qua, chuyển" or a "Vẫn chuyển" after a warning never makes it
familiar. Visitors share one database: "giống chiêu lừa" sessions from two different customers turn an account to
"đang bị báo cáo" (yellow) for every later visitor; reports that share a phone number or link put the related
accounts on the staff graph. While the session's phone numbers, links or backup accounts are linked to a staff-confirmed account (and the trained
score is at its threshold), or the receiver is yellow from the account graph, a check never ends "giống bình thường": it ends "chưa đủ căn cứ" with
a fixed sentence and two fixed checks (no wording model call), and the staff queue marks the report (`san_do_thi`,
the model's guess in `du_doan`). "Bỏ qua, chuyển" and "Vẫn chuyển" open a confirm screen; only its "Xác nhận"
records the (mock) transfer, and the back arrow leaves nothing recorded. A confirmed "Bỏ qua, chuyển" is listed on the
staff page "Tổng quan" under "Chuyển không kiểm tra" and never changes a label; "Không nhắc lại với tài khoản này"
holds per customer until the account looks worse.
The staff pages' "Khôi phục dữ liệu mẫu" puts back the labels, reports, graph alerts, skips, "do not remind" marks
and transfers of the seed, the demo world loaded again (about 0.2 s); `python -m app.seed --reset` does the same and
also deletes every session and message.

**Data.** Everything lives in the `appdata` volume, mounted at `/data` in the app and watcher containers:
`app.sqlite` (sessions, reports, labels), `usage.jsonl` (one line per model call: no text, no account numbers) and
`backups/app-YYYY-MM-DD.sqlite` (one copy a day from `BACKUP_HOUR`, the newest 8 kept). It survives
`docker compose down`, `up` and rebuilds; only `docker compose down -v` deletes it. `down -v` also deletes the
tunnel's host key (`tunnel_hostkey` volume): the next start makes a new one, and a GPU box that pinned the old one in
`TUNNEL_HOSTKEY` cannot connect until that setting is changed. Copy a backup out:
`docker compose cp app:/data/backups/app-2026-12-01.sqlite .`

## Settings

App box (`.env`; also see `.env.example`):

| Setting | Default | What |
|---|---|---|
| `DEMO_PASSWORD` | required | the one password of `user1`, `user2`, `user3` (customers) and `admin` (staff); the app does not start without it |
| `SESSION_SECRET` | required | signs the 14-day login cookie (`openssl rand -hex 32`); a new value logs everyone out |
| `CHAT_MODELS`, `READER_MODELS`, `WRITER_MODELS` | `gemini-3.5-flash-lite` | fallback chains, tried in order within one request |
| `LOCAL_SKIP_SECONDS` | 60 | after the local model fails, the app skips it this long |
| `CHAT_TIMEOUT`, `LOCAL_CHAT_TIMEOUT`, `READER_TIMEOUT`, `WRITER_TIMEOUT` | 20, 8, 30, 20 | seconds per attempt |
| `APP_RETRIES` | 1 | retries after the first attempt (last model of a chain only) |
| `TABLE_FILL` | `per_message` | `per_message` or `whole` |
| `SESSIONS_PER_IP_HOUR` | 60 | new sessions one visitor IP may start per hour; 0 = no limit (kept in memory: a restart forgets it) |
| `JEV` | off | `on`: Jev score per saved report for the staff queue (needs `TYPESAFE_API_KEY`) |
| `LIGHT_YELLOW_OTHERS` | `nhac_nhe` | what other customers see while one customer's checks found an account scam-like: `nhac_nhe` a neutral reminder, `khong` nothing |
| `OCR_URL` | `http://tunnel:8100` | empty: no OCR cross-check |
| `APP_DOMAIN` | required | the HTTPS name |
| `TUNNEL_PUBKEY` | required | the GPU box's public tunnel key |
| `TUNNEL_PORT` | 2222 | published ssh port of the tunnel end |
| `PUBLIC_URL` | `https://APP_DOMAIN` | what the watcher's app check fetches |
| `HC_APP_URL`, `HC_GPU_URL`, `HC_OCR_URL` | empty | ping URLs; empty = log only |
| `DISK_MIN_GB` | 2 | free GB on the data volume below which the app check fails |
| `WATCH_SECONDS` | 60 | seconds between watcher rounds |
| `BACKUP_HOUR` | 3 | local hour from which the day's database copy is made |
| `TZ` | `Asia/Ho_Chi_Minh` | time zone of the logs and the backup hour |
| `APP_ENV_FILE` | `.env` | another settings file for compose (`--env-file` it as well) |
| `APP_IMAGE`, `TUNNEL_IMAGE` | `pretransfer-app`, `pretransfer-tunnel` | the images compose runs; prebuilt ones as `<namespace>/pretransfer_app@sha256:...` (App box from prebuilt images) |

GPU box (`deploy/gpu/gpu.env` or the environment, which wins):

| Setting | Default | What |
|---|---|---|
| `ADAPTER_REPO`, `ADAPTER_REVISION` | required, latest | the adapter's Hugging Face repo and commit |
| `ADAPTER_SHA256` | required | sha256 of `adapter_model.safetensors` |
| `HF_TOKEN` | required | Hugging Face token (read) |
| `TUNNEL_HOST` | required | the app box's public address |
| `TUNNEL_PORT`, `TUNNEL_USER` | 2222, `tunnel` | as on the app box |
| `TUNNEL_KEY` | `STATE_DIR/tunnel_key` | the private tunnel key; ssh runs from a mode-600 copy of it in `/dev/shm/pretransfer-gpu-<uid>/` (made at each start, removed at stop), as some volumes ignore `chmod` |
| `TUNNEL_HOSTKEY` | empty | `ssh-ed25519 AAAA...` of the app box's tunnel end; empty = trust the first key seen |
| `GPU_UTIL` | 0.70 | vLLM's share of GPU memory; the OCR service uses the rest |
| `MAX_MODEL_LEN`, `MAX_NUM_SEQS` | 16384, 8 | vLLM context length and concurrent sequences |
| `SERVED_NAME` | `qwen3-4b-e13c` | the adapter's model name (the app's `local:qwen3-4b-e13c`) |
| `BASE_MODEL` | `Qwen/Qwen3-4B-Instruct-2507` | base model repo |
| `BASE_REVISION` | `cdbee75f17c01a7cc42f958dc650907174af0554` for that repo, else empty | the base model's commit (`EXPERIMENTS.md`, E12 names it as `cdbee75f17`); empty = the repo's latest |
| `VLLM_VERSION` | 0.34.0 | the vLLM release installed into its venv (a new value means a fresh venv) |
| `VLLM_PORT`, `OCR_PORT` | 8000, 8100 | local ports of vLLM and the OCR service on 127.0.0.1; the tunnel still arrives at `tunnel:8000` and `tunnel:8100` |
| `OCR` | on | `off`: no OCR service on this box |
| `STATE_DIR` | `/workspace/pretransfer-gpu`, else `.cache/gpu` | venvs, weights, logs, the tunnel key |
| `HF_HOME`, `PADDLE_PDX_CACHE_HOME` | inside `STATE_DIR` | model caches |
| `GPU_ENV` | `deploy/gpu/gpu.env` | the settings file read when a setting is not in the environment |
| `UV_HTTP_TIMEOUT` | 300 | uv's HTTP timeout in seconds for the installs |

## How the tunnel is fenced

- Only Caddy (80, 443) and the tunnel end (`TUNNEL_PORT`, 2222) are published on the app box. The app's port 8000
  and the forwarded ports 8000 and 8100 are not: they exist inside the compose network only, where the app and the
  watcher reach them as `tunnel:8000` and `tunnel:8100`.
- The tunnel end is its own container (`deploy/tunnel/`), not the host's sshd: one user, `tunnel`, no password, no
  shell (`ForceCommand /sbin/nologin`), no pty, no agent, X11 or local forwarding. `GatewayPorts clientspecified`
  binds the forwards on the container's own interface only.
- The key is limited in `authorized_keys` to `restrict,port-forwarding,permitlisten="0.0.0.0:8000",permitlisten=
  "0.0.0.0:8100"` and sshd's `PermitListen` repeats it: a stolen GPU-box key can open those two listens on the
  compose network and nothing else.
- On the GPU box vLLM and the OCR service listen on 127.0.0.1 only.
