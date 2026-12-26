# AI Gym & Fitness Assistant — online evaluator demonstration

This is a separate, sanitized deployment copy. The original Mac project and personal database remain untouched. Do not upload real health records, raw camera recordings, private credentials, .secret_key, .venv, notebooks, backups, or local fitness.db.

## Free hosting: Render web service (Docker)

1. Extract this archive. Create a **private** repository on GitHub. Upload the contents of this extracted folder to the repository root (not the ZIP as a file). Keep Dockerfile, requirements-deploy.txt, backend/, frontend/, data/, models/ and tests/. The included .gitignore and .dockerignore exclude local secrets and generated databases.
2. Connect that repository in Render: New > Web Service. Select Docker, Free compute, and the repository's main branch. The included Dockerfile launches Gunicorn, binding to PORT (default 10000). Set health check path to /api/health. Do not choose a paid instance or persistent disk if keeping the project free.
3. In Render's environment settings, set the following values. Never commit passwords or secret values and never send them in chat.

| Environment variable | Value |
|---|---|
| GYM_SECRET_KEY | Strong randomly generated secret (at least 32 characters). |
| GYM_DEMO_EMAIL | Fictional evaluator email, e.g. evaluator@aigym.example |
| GYM_DEMO_PASSWORD | A unique generated password of at least 16 characters; share privately with your evaluator. |
| GYM_ADMIN_EMAIL | Different fictional admin email, e.g. admin@aigym.example |
| GYM_ADMIN_PASSWORD | A different unique generated password of at least 16 characters. Keep private. |
| GYM_ENABLE_CAMERA | 0 initially |
| GYM_PUBLIC_ORIGIN | Optional: the assigned HTTPS origin (without trailing slash), after the URL is available. |

On macOS, generate a new secret or password with `openssl rand -hex 24` separately for each value. Copy each directly into Render's environment settings. Do not use the same value for the three secrets/passwords.

4. Deploy and wait for the build and health check. Open the assigned HTTPS URL. Sign in with the evaluator account and verify the seven modules, then sign in with the separate admin account to verify analytics. Public account creation is disabled in the hosted demo; registration still works in the original local app. Both configured accounts are initialized automatically on an empty database.
5. For an optional hosted camera test, first explain that webcam frames will be sent over HTTPS to the hosted application instead of processed on the laptop. Only if the evaluator agrees and the service has enough memory, set GYM_ENABLE_CAMERA=1 and redeploy. Test this using the direct hosted URL. Live scoring still rejects inadequate tracking data. If the service restarts or runs out of memory, turn it off again, and use the local application for the camera demonstration and online synthetic analysis. No application code writes raw camera frames to disk.

## Free service limitations

Render Free has a 512 MB RAM limit, sleeps after inactivity, and an ephemeral filesystem. The SQLite DB, demo records and newly recorded activity may be lost at spin-down, restart or deploy. The two configured test accounts are recreated automatically. Never store real or sensitive data in this shared evaluator account. Use the local project as the authoritative copy for your own records. Persistent online records would require a separate durable store, and that is outside the free demo configuration. Render's actual build/availability and runtime memory must be verified after deployment. Do not represent this demonstration as a production healthcare system.

The Smart Gym uses synthetic equipment telemetry, not real sensors or machine control. Gym listings are fictional. The NLP and behavioral models are prototype estimates. Motion scores are not safety certification. The local camera repetition counter worked in a live browser test, but the performance analyzer previously rejected low-coverage real recordings. Synthetic performance analysis passed. These limitations are not hidden or removed in the hosted copy.

## Security

The hosted app requires a host-provided secret, sets HTTPS-only cookies, has separate evaluator and administrator roles, restricts cross-origin writes, disables open registration, and limits login attempts. It is a bounded, single-process project demo, not a hardened multi-user production service. Do not distribute administrator credentials. The source uses trusted trained joblib artifacts; do not accept arbitrary joblib uploads.

## Validation performed before delivery

The uploaded Linux-compatible model versions were installed and tested using Python 3.12 in a separate environment. All 50 original project tests passed; five hosted-mode tests check roles and account seeding, secure cookies and cross-origin rejection, disabled public registration, camera-off behavior and synthetic analysis, fresh database and UI notice. The final verification result is recorded in DEPLOYMENT_TESTS.txt.

To run locally with installed deployment dependencies:
```bash
python -m pip install -r requirements-deploy.txt
python -m unittest discover -s tests -v
python -m backend.app
```

Official references:
- https://render.com/docs/free
- https://render.com/docs/docker
- https://render.com/docs/web-services
- https://render.com/docs/health-checks
