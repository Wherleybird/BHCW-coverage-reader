# Working on BHCW Coverage Reader

This guide covers one-time setup, the daily workflow, and how the two of us split the work.

## How we work together

- **`main` always works.** Nobody pushes straight to `main`. Every change goes on its own branch and comes in through a pull request (PR).
- **Each PR gets reviewed by the other person** before it's merged, even if the review is just a quick look. That way both of us know what changed.
- **Issues are the to-do list.** Every task, bug or question is a GitHub Issue. The Projects board (To do / In progress / Done) shows who's on what.
- **Stay in your own files when possible.** Cooper mainly owns `src/`, `scripts/` and `tests/`. Brendan mainly owns `docs/`, the quiz text and anything about football logic. Merge conflicts only happen when we both edit the same lines at the same time.
- **Never commit data.** The NFL data lives in `data/`, and `.gitignore` already keeps it out. Each of us downloads it from Kaggle ourselves.

## One-time setup (about 30 minutes)

### 1. Install the tools

| Tool | Where | Notes |
|---|---|---|
| Git | https://git-scm.com/downloads | Keep the default options in the installer. |
| Python 3.13 | https://www.python.org/downloads/ | On Windows, **check "Add python.exe to PATH"** on the first installer screen. |
| VS Code | https://code.visualstudio.com/ | Then open Extensions (`Ctrl+Shift+X`) and install **Python** (by Microsoft) and **Jupyter**. |

Restart your computer after installing, so the terminal picks up Git and Python.

### 2. Accept the GitHub invite

Check your email, or go to https://github.com/notifications, and accept the invite to `Wherleybird/BHCW-coverage-reader`.

### 3. Clone the repo

Pick a folder that is **not** inside OneDrive, Dropbox or iCloud. Syncing the data and `.venv` folders there causes errors. Open PowerShell (on a Mac, Terminal) and run:

```powershell
mkdir C:\dev
cd C:\dev
git clone https://github.com/Wherleybird/BHCW-coverage-reader.git
cd BHCW-coverage-reader
code .
```

(On a Mac, use `mkdir ~/dev` and `cd ~/dev`.)

The last line opens the project in VS Code. If `code` isn't recognized, open VS Code and use **File → Open Folder** instead.

The first time you push, Git opens a browser window to sign in to GitHub. Let it.

Tell Git your name once:

```powershell
git config --global user.name "Your Name"
git config --global user.email "the-email-on-your-github-account"
```

### 4. Set up Python

In VS Code, open a terminal (**Terminal → New Terminal**) and run:

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

On a Mac, the second line is `source .venv/bin/activate` (and use `python3` in the first).

If PowerShell says running scripts is disabled, run this once and try again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Then press `Ctrl+Shift+P` → **Python: Select Interpreter** → pick the one with `.venv` in its path. After that, every new VS Code terminal starts with `(.venv)` at the front of the prompt. If you don't see `(.venv)`, run the activate line again.

### 5. Get the data

1. Make a Kaggle account and go to the **NFL Big Data Bowl 2026 – Analytics** competition.
2. Click **Join Competition** and accept the rules. Downloads stay locked until you do.
3. On the **Data** tab, click **Download All** and unzip it so the folder sits exactly here:

```
data\raw\bdb2026\114239_nfl_competition_files_published_analytics_final\
    supplementary_data.csv
    train\input_2023_w01.csv ... input_2023_w18.csv
    train\output_2023_w01.csv ... output_2023_w18.csv
```

From PowerShell (use the zip's real name from your Downloads folder):

```powershell
mkdir data\raw\bdb2026
Expand-Archive "$HOME\Downloads\<the-zip-name>.zip" -DestinationPath data\raw\bdb2026
```

### 6. Check that everything works

```powershell
pytest
```

All tests should pass. If any fail, paste the output in our chat.

## Every time you work

```powershell
# 1. Start from the latest main
git checkout main
git pull

# 2. Make a branch for your task (name it after what you're doing)
git checkout -b docs/coverage-cheatsheet

# 3. ...do your work, then save it in small commits
git status                      # see what changed, and make sure nothing in data\ is listed
git add docs\coverage_cheatsheet.md
git commit -m "Add Cover 3 and Cover 1 to cheat sheet"

# 4. Push the branch to GitHub
git push -u origin docs/coverage-cheatsheet
```

Then open the repo on GitHub, click **Compare & pull request**, write a sentence about what you changed, and ask the other person to review. Once it's approved, click **Merge**, then run `git checkout main` and `git pull` locally.

Branch names: `feature/...` for code, `docs/...` for writing, `fix/...` for bug fixes.

### Quick fixes

| Problem | Fix |
|---|---|
| `(.venv)` missing from the prompt | `.venv\Scripts\activate` |
| `git push` says "rejected", or that the remote has new work | `git pull`, then `git push` again |
| Committed on `main` by accident | Ask before doing anything. It's easy to move, but easier with help. |
| Merge conflict | Open the file in VS Code, pick **Accept Current / Incoming / Both** for each conflict, save, `git add` the file, then `git commit`. |
| Want to throw away changes to one file | `git restore <file>` |

### No time to set up? Use the browser

On the repo page, press the **`.`** key. That opens VS Code in your browser (github.dev). You can edit Markdown files like the cheat sheet, make a branch and commit from there, with nothing installed. You can't run code or the app that way.

## Brendan's current tasks

1. Accept the GitHub invite and do the setup above.
2. **Coverage cheat sheet** (`docs/coverage_cheatsheet.md`). For each coverage (Cover 0, 1, 2, 2-Man, 3, 4/Quarters, 6, Prevent), cover:
   - **Pre-snap look:** how many deep safeties, and how deep.
   - **First-second tells:** what gives it away right after the snap.
   - **Common confusion:** what it gets mistaken for.
3. **Label merge decision.** Answer in the "Coverage label merge" Issue. The counts are: Cover 3 Zone 5,664 · Cover 1 Man 4,108 · Cover 4 Zone 2,860 · Cover 2 Zone 2,518 · Cover 6 Zone 1,693 · Cover 0 Man 781 · Cover 2 Man 332 · Prevent 48. The main questions are what to do with Prevent (too rare to learn) and Cover 2 Man.
4. **Projects board.** On the repo's Projects tab, make a board with To do / In progress / Done columns and add a card for each task.
