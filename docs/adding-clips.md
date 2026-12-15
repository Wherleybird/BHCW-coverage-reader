# Adding a new game clip

How to turn an NFL clip into a broadcast-style video with the model's coverage read on it.
Run every command from the repo root (`C:\dev\coverage`) with the venv active (`(.venv)` in the prompt).

## 1. Check the clip is usable

- **2023 regular season.** The tracking data only covers that season.
- **A pass play.** Runs, sacks and very short passes aren't in the dataset.
- **One continuous shot** from before the snap until at least the throw. No replay cuts or angle switches.
- **The secondary is visible.** The All-22 high sideline or end-zone angle is best. Broadcast footage only works if the safeties stay on screen.
- **Yard lines and hash marks visible** at the snap. You'll click on them.

Low resolution (640x360) is fine. The renderer upscales it.

## 2. Put the clip in the clips folder

```powershell
Move-Item "$HOME\Downloads\<clip name>.mp4" data\raw\clips\
```

`data/` is git-ignored, so footage never goes to GitHub.

## 3. Find the play's game and play id

Write down the teams, the quarter, the game clock and the down and distance, then search:

```powershell
python scripts\05_pick_showcase.py --find LAC BUF
python scripts\05_pick_showcase.py --find LAC BUF --text "Ekeler"   # narrow by a name in the description
```

Find the row whose quarter, clock and down match your clip, and note its `game_id` and `play_id`.
If the play isn't listed, it isn't in the tracking data and can't be rendered.

## 4. Calibrate (about 5 minutes, once per clip)

```powershell
python scripts\07_calibrate_clip.py "data\raw\clips\<clip name>.mp4" --game <game_id> --play <play_id>
```

1. The terminal asks **which way the offense is moving on screen** at the snap. Type `left` or `right`.
2. A window opens. Step through the frames with **A / D** (hold Shift to jump 10 frames).
3. Stop on the frame where the **ball is snapped** and press **N**.
4. On that same frame, **click 4–6 points where a yard line crosses a hash row**. After each click, type the label in the terminal:
   - `LAC 10 top` means the LAC 10-yard line at the hash row nearer the top of the screen.
   - `LAC 15 bottom` means the 15-yard line at the lower hash row.
   - The team is whose side of the 50 the line is on. `50 top` works for midfield, and `LAC GOAL top` for a goal line.
   - Spread the points out. Two yard lines × both hash rows is ideal. **U** undoes the last point.
5. Press **P** to preview. The projected yard lines should sit on the real ones, and every dot should be on a player's feet. If they're off, undo the bad point and re-click it.
6. Optional: step to just after the catch and press **E** to set where the video ends.
7. Press **Q** to save and quit. This writes `data\raw\clips\<clip name>.calib.json`.

## 5. Preview the look (about 1 minute)

```powershell
python scripts\08_render_video.py "data\raw\clips\<clip name>.calib.json" --preview --no-superres
```

Open `outputs\clips\<game>_<play>_preview_*.png` and `..._check.png`. Check that the rings sit under the right players.
If they drift during the play, redo step 4 with more, better-spread points.

## 6. Render the final video

```powershell
python scripts\08_render_video.py "data\raw\clips\<clip name>.calib.json"
```

- The first run upscales every frame with AI, which takes about 3 s a frame (10–15 minutes for a typical clip). The result is cached in `outputs\video_cache\`, so later re-renders take about a minute.
- The output is `outputs\clips\<game_id>_<play_id>_video.mp4` (1920x1080).
- Options:
  - `--speed 1` gives real speed (the default is half-speed slow motion).
  - `--no-superres` skips the upscale (fast, softer).
  - `--style classic` gives the older boxed layout.

## 7. Sharing

The finished video stays on your machine (`outputs/` is git-ignored). It contains NFL footage, so keep it for your
portfolio and interviews; don't post it publicly. The 2D version of any play is safe to post:

```powershell
python scripts\06_render_play.py --game <game_id> --play <play_id>
```

## If something goes wrong

| Problem | Fix |
|---|---|
| `No predictions for game ... play ...` | Wrong ids, or the play isn't in the tracking data. Re-check step 3. |
| Rings sit next to the players | Re-calibrate with points spread across the frame and on two different yard lines. |
| Rings are right at the snap but drift later | The camera zoomed or cut. Set an end frame (E) before the cut. |
| The calibration window doesn't open | Run it from a normal terminal on your own desktop, not a remote session. |
