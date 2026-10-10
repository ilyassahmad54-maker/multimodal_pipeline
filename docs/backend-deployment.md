# Python backend deployment

The Vercel website hosts the dashboard only. Run the Python backend on a
separate server with FFmpeg, sufficient memory for the ML models, and storage
for uploaded videos, output frames, and model downloads.

## Container

Build from the repository root:

```sh
docker build -t multimodal-api .
docker volume create multimodal-storage
docker run -d --name multimodal-api --restart unless-stopped \
  -p 127.0.0.1:8000:8000 \
  -e CORS_ORIGINS=https://ncai-video-intelligence-old.vercel.app \
  -v multimodal-storage:/app/storage \
  multimodal-api
```

The container runs as UID 10001. The storage mount must be writable by that
user. Keep one API worker because jobs and the execution lock are in memory.
Jobs running during a restart are interrupted; uploaded files and completed
results survive when the storage volume is retained.

Publish the API through an HTTPS reverse proxy or an authorized tunnel.
Configure its upload limit for the expected video sizes. Verify
`GET /api/health` before connecting the dashboard.

## Connect the dashboard

Set `NEXT_PUBLIC_API_BASE_URL` in Vercel's production environment to the
backend's HTTPS origin, without `/api`, and redeploy the frontend. Set the
backend's `CORS_ORIGINS` to the dashboard's origin. Test an upload and poll its
job through completion; health alone does not verify model inference.

## Free hosting considerations

Oracle Cloud Always Free currently includes eligible Ampere A1 capacity up
to 2 OCPUs and 12 GB RAM in total, subject to region capacity and account
limits. Account verification is required. Verify the free eligibility in the
console before provisioning. See
https://docs.oracle.com/en-us/iaas/Content/FreeTier/freetier_topic-Always_Free_Resources.htm

A temporary local demo can use the existing Python environment and models
on the Mac through an HTTPS tunnel. It stops working when the Mac sleeps,
disconnects, or the backend/tunnel exits. Tunnel upload limits must be checked
before using large videos.

Deployment is not complete until a host is selected, the backend is running,
the dashboard is configured, and a real video analysis succeeds.

## Mac demo controls

From this project's directory:

```sh
.venv/bin/python scripts/local_demo.py status
.venv/bin/python scripts/local_demo.py stop
.venv/bin/python scripts/local_demo.py start
```

The start command launches the API on `127.0.0.1:8765`, a Cloudflare Quick
Tunnel, and `caffeinate` to prevent idle sleep while the backend runs. It
reuses already running demo processes. The stop command stops only those
tracked processes and restores normal idle sleep behavior. Closing the lid,
manually sleeping, restarting, or disconnecting the Mac can interrupt the demo.

Demo uploads and results live in the ignored `.local-demo/data/` directory.
Existing files in `data/raw` and `data/processed` are not served. Model files
and model caches are reused. Logs are in `.local-demo/backend.log` and
`.local-demo/tunnel.log`; downloaded tools and process IDs are also ignored.

The tunnel address changes when the tunnel is restarted. Find the new HTTPS
address in `.local-demo/tunnel.log`, update `NEXT_PUBLIC_API_BASE_URL` in
Vercel's production settings, and redeploy the dashboard. A backend-only
restart can reuse the existing tunnel. The helper uses macOS curl for
provisioning because cloudflared's fixed 15-second API timeout failed on
this connection; cloudflared still provides the encrypted tunnel itself.

Uploads use ordered 16 MiB chunks, with a maximum video size of 4 GiB, so
large recordings don't rely on a single large HTTP request. Unfinished
uploads expire after one hour when another upload starts. API restarts lose
active upload and analysis job state, so interrupted uploads must be retried.

Validation completed with a generated spoken video through the public tunnel:
health, CORS, chunk reassembly, real speech transcription, analysis outputs,
and video playback. To repeat that check while its generated test fixture
exists, run `.venv/bin/python scripts/verify_local_demo.py`.
