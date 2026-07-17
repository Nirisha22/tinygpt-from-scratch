# Publishing tinygpt to GitHub

This project is already a git repository with one commit — it just needs to be
pushed to a GitHub account. Here's how, start to finish.

> The easy way: double-click **`publish-to-github.bat`**, answer two questions,
> and it does everything below for you. The manual steps are here in case you
> prefer them or the launcher hits a snag.

---

## One-time setup (only if you haven't before)

1. **Install Git** if `git --version` doesn't work in a terminal:
   <https://git-scm.com/download/win> (accept all the defaults).
2. **Have a GitHub account**: <https://github.com/signup>.

## Step 1 — Create an empty repo on GitHub

1. Go to <https://github.com/new>.
2. **Repository name:** `tinygpt` (or anything you like).
3. Leave it **empty** — do **not** add a README, .gitignore, or license
   (this folder already has them; adding them on GitHub causes a conflict).
4. Click **Create repository**.

## Step 2 — Push this folder

Open a terminal in this folder (in File Explorer, type `cmd` in the address bar
and press Enter), then run these three lines — replacing `YOUR-USERNAME` with
your GitHub username:

```bash
git remote add origin https://github.com/YOUR-USERNAME/tinygpt.git
git branch -M main
git push -u origin main
```

The first push opens a browser window to sign in to GitHub — approve it, and the
upload finishes on its own.

## Done

Your project is now live at `https://github.com/YOUR-USERNAME/tinygpt` — code,
the trained model, the loss chart, and the PDF write-up, all viewable in the
browser. Anyone can clone it and run `python selftest.py`.

---

### Troubleshooting

- **"remote origin already exists"** — run `git remote remove origin` and try
  Step 2 again.
- **"failed to push ... fetch first"** — the GitHub repo wasn't empty. Either
  create a fresh empty one, or run `git push -u origin main --force` (only safe
  because this is the first push of your own project).
- **Asked for a password** — GitHub no longer accepts your account password on
  the command line. Let the browser sign-in window handle it, or create a
  Personal Access Token: <https://github.com/settings/tokens>.
