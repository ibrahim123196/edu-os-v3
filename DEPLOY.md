# Putting EduOS online (Milestone 9)

Everything here is done once. After that, every push to GitHub is tested
automatically (the green tick or red cross on each commit), and a green
push is what the host deploys.

## Before going live

- [ ] **Pick a host** that runs a Docker image with about 2 GB of memory and
      a persistent disk (Railway, Render or a DigitalOcean server; see the
      cost notes in the handoff). EduOS uses one 2 GB machine and one disk.
- [ ] **GitHub shows a green tick** on the commit to deploy (Actions tab).
- [ ] **A production branch in Neon.** Neon -> your project -> Branches ->
      the main branch is production from now on. For experiments on your
      computer, create a branch called `dev` and put *its* connection string
      in your local `.env`, so testing never touches students' data.
- [ ] **Know how far back Neon can restore** on your plan (Neon -> Settings
      -> history/restore window) and write it down here: ________.

## Going live

1. **Create the service** from the GitHub repository. The host finds the
   `Dockerfile` in the repository's top folder.
2. **Add a disk** of 5 GB mounted at `/data`.
3. **Set the environment variables** from `.env.production.example`. The
   API key and the database string are secrets: paste them into the host's
   dashboard only.
4. **Deploy.** The first build takes several minutes (it downloads the
   search models into the image). If a setting is unsafe, the log says
   `EduOS will not start in production:` and what to fix.
5. **Copy the files** EduOS keeps outside the database onto the disk:
   your `storage\uploads` folder (the NCERT PDFs and uploads) to
   `/data/uploads`, and `storage\figures` to `/data/figures`. Without them
   lessons have no textbook figures. The host's docs say how to copy files
   to a disk (a shell, or a one-off upload).
6. **Check it:**
   - `https://<address>/health` says `"status":"ok"`;
   - the page opens and asks for a login;
   - log in, ask one question, open a lesson (it should show a figure),
     open the Admin tab.
7. **An uptime check** (free, e.g. UptimeRobot) on `https://<address>/health`
   every 5 minutes, emailing you if it fails. `/health` answers 503 when the
   database cannot be reached.

## After going live

- **Accounts:** students can sign up on the page; you make admins and reset
  passwords from your computer with `python -m scripts.accounts`, which
  talks to the same Neon database.
- **What happened:** the Admin tab (spending, students, answers, routing,
  limits hit, server errors) and the host's log (one line per request).
- **Backups:** the database is Neon's (restore window above). The disk holds
  uploads and figures: copy `/data` off the server once a week, or use the
  host's disk snapshots.
- **Updating:** commit and push; wait for the green tick; the host deploys.
  A red cross means do not deploy that commit.

## Settings that differ on the server

| Setting | Your computer | Server |
|---|---|---|
| ENVIRONMENT | local | production |
| DATABASE_URL | Neon `dev` branch | Neon main branch |
| Login | required (REQUIRE_LOGIN cannot be turned off outside local) | required |
| Cookies | ordinary | Secure (HTTPS only) |
| /docs API pages | on | off |
| Unsafe settings | allowed | refused at start |
