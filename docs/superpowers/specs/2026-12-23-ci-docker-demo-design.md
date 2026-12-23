# CI, Docker, and Public Demo - Design

Date: 2026-12-23
Status: Awaiting user review

## Context

Phase 3 of the portfolio upgrade, building on PR #5 (model) and PR #6
(explanations). It makes the project verifiable, easy to run, and viewable online.

## Hosting choice

Render's free web service hosts the demo. Hugging Face Spaces was considered
first, but creating a Docker Space now requires a paid plan
(https://huggingface.co/docs/hub/spaces-overview, checked 2026-12-23).

Render free instances have 0.1 CPU and 512 MB RAM, sleep after 15 minutes without
traffic, and take about a minute to wake (https://render.com/docs/free). Sources
conflict on whether signing up requires a payment card. Everything except the live
link works without Render.

## Goals

- Test every pull request automatically, including the real model and image.
- Run the complete web app with one Docker command.
- Offer a public demo with sensible input limits.
- Present results and limitations clearly in the README.

## Non-goals

Accounts, per-user rate limiting, message history, model registry, publishing the
image to a registry, and changes to the model or threshold.

## Design

### Server (`api.py`)

- `serve()` reads `SPAM_HOST` and `PORT`, defaulting to `127.0.0.1` and `8000`.
  The host variable is prefixed because some shells already set `HOST`.
- `python -m spam_classifier.api` starts the server.
- `/predict` accepts at most 100 messages of at most 5000 characters each.
  Larger input gets FastAPI's standard 422 response. The CLI is not limited.
- Static files and the index page are sent with `Cache-Control: no-cache`, so
  browsers revalidate and pick up a new `app.js` after a deploy. Unchanged files
  still return 304.

These limits apply after the request body is read; they bound model work, not
upload size.

### Web UI

- A 422 response shows "Send up to 100 messages of 5,000 characters each."
  Currently its structured error would display as "[object Object]".
- A short note asks visitors not to paste sensitive information. The app does not
  store or log message text.

### Docker

A two-stage `Dockerfile` on `python:3.12-slim`:

1. **train**: installs `requirements.txt`, copies `src` and `data`, and trains.
2. **runtime**: installs `requirements.txt`, copies `src` and the trained
   `models/` directory, and runs as a non-root user.

The runtime image sets `SPAM_HOST=0.0.0.0` and `PORT=8000`, and does not contain
the dataset. The app runs from `/app/src` through `PYTHONPATH`, which keeps the
existing project-root paths valid. A `.dockerignore` excludes the virtual
environment, git data, local models, tests, and docs.

### CI (`.github/workflows/ci.yml`)

Runs on pull requests and pushes to `main`, with read-only repository permission.

- **test**: pytest on Python 3.10 and 3.12.
- **model**: trains on the real dataset and fails if the selected model's
  cross-validated spam F1 is below 0.94.
- **docker**: builds the image, runs it with a 512 MB memory limit, waits for
  `/health` to report a loaded model, classifies one spam and one ham message
  through `/predict`, and checks that the process is not root.

### Deployment (`render.yaml`)

One free Docker web service from `main`, with `/health` as its health check and
`autoDeployTrigger: checksPass`, so only commits with passing CI are deployed.

The user creates the Render account and connects the repository. The README lists
the steps. The live link is added once the service exists; until then the README
contains no placeholder link.

### Results (`scripts/plot_results.py`)

Reads `models/metrics.json` and writes two images to `docs/images/`:

- cross-validated spam F1, precision, and recall for the three models
- the held-out confusion matrix

It uses matplotlib, already a development dependency. The images are committed;
the README says how to regenerate them after retraining.

### README

Adds a CI badge, UI screenshot, results table and charts, Docker and deployment
instructions, and a limitations section: trained only on English SMS, so results
do not carry over to other languages or full emails. It removes the hard-refresh
advice, which `no-cache` makes unnecessary for future upgrades.

## Testing

- API: 100 messages and 5000 characters accepted; 101 and 5001 rejected with 422.
- API: `Cache-Control: no-cache` on `/` and `/static/app.js`.
- Server: default and environment-provided host and port reach uvicorn.
- Plot script: writes both images from a sample metrics file.
- Browser: the 422 message and privacy note display correctly.
- The Docker checks listed under CI, also run locally when Docker is available.

## Acceptance criteria

- All CI jobs pass on the pull request.
- `docker build` followed by `docker run` serves a working UI with no other setup.
- The container works within 512 MB of memory.
- README figures match `metrics.json` from a fresh training run.
