# Phase 9: Delivery (Docker, README, publishing)

Plan: [../plans/phase-9.md](../plans/phase-9.md), design: [../plans/phase-9-design.md](../plans/phase-9-design.md). Decision: D-080.

## Goal (5 sentences)
Phase 9 makes the finished app something other people can read and run. Docker packs the app, its Python packages and the local BGE model into one image, so `docker compose up --build` starts it on any machine with Docker, and the only thing the user supplies is their own Gemini key in the UI. The README tells a judging reader what the app does, how it works and what was measured, including the three missed targets, and tells a trying reader how to start it. The repository is cleaned (no personal paths, no keys, an MIT license) and checked from a fresh clone before the owner publishes it as a public GitHub repository. App behaviour, prompts, the graph and the API's security rules do not change.

## New terms
Docker image, container, volume, Docker Compose, `.dockerignore`, port publishing, package index (CPU wheel), start script, init process, Mermaid, MIT license, fresh clone (see the glossary).

## Group 9.1: Docker (not started)

### (a) What was built
### (b) Why this design
### (c) How to run
### (d) Test and lint output, Docker check output
### (e) Design rules covered
### (f) What to check by hand

## Group 9.2: README and publishing prep (not started)

### (a) What was built
### (b) Why this design
### (c) How to run
### (d) Test and lint output, history scan, fresh-clone check
### (e) Design rules covered
### (f) What to check by hand

## Phase summary and checkpoint questions (written at the end of the phase)
