# Coverage cheat sheet

How to read each coverage from the alignment before the snap and the movement in the first second after it. This is the football logic behind the model's features and the quiz text.

**Terms**
- **1-high / 2-high:** how many safeties are deep (roughly 10+ yards) before the snap.
- **Press / off:** a cornerback at the line (press) or backed off with a cushion (off).
- **Leverage:** which shoulder of the receiver the defender lines up on (inside or outside).
- **Bail:** a corner turns and runs deep at the snap.
- **Rotation:** a safety moves from deep to shallow (or the reverse) just before or at the snap, so the post-snap shell differs from the pre-snap one.

Depths are typical, not rules. Defenses disguise on purpose, which is why the first second after the snap matters more than the pre-snap look.

## Summary

| Coverage | Man / Zone | Deep defenders | Pre-snap shell | Plays in data |
|---|---|---|---|---|
| Cover 0 | Man | 0 | 0-high | 781 |
| Cover 1 | Man | 1 | 1-high | 4,108 |
| Cover 2 | Zone | 2 | 2-high | 2,518 |
| Cover 2 Man | Man | 2 | 2-high | 332 |
| Cover 3 | Zone | 3 | 1-high (often rotated from 2-high) | 5,664 |
| Cover 4 / Quarters | Zone | 4 | 2-high | 2,860 |
| Cover 6 | Zone | 3 (split field) | 2-high | 1,693 |
| Prevent | Zone | 4 or more, very deep | Everyone deep | 48 |

---

## Cover 0

**Pre-snap look**
- No deep safety. Both safeties sit at 7 yards or closer, often over the slot or tight end, or walked up to blitz.
- Corners are usually tight or pressed, with inside leverage.
- Usually 6 or more potential rushers near the line.

**First-second tells**
- Nobody runs to the deep middle.
- Every coverage defender turns and runs with a specific receiver.
- Extra rushers come; the QB has to get rid of the ball fast.

**Common confusion**
- **Cover 1:** a safety can sit low and bail to the middle at the snap. Watch whether anyone ends up deep.
- **Simulated pressure (zone blitz, usually Cover 3 behind it):** the defense shows 0, then rushers drop into zones. Watch whether "blitzers" retreat.

## Cover 1 (man free)

**Pre-snap look**
- One deep safety in the middle of the field, about 12 to 15 yards deep.
- Corners often press, or play tight with inside leverage.
- On motion, a defender follows the motion player across the formation.
- Often a "robber" (a second safety or linebacker) at 8 to 10 yards in the middle.

**First-second tells**
- Corners turn their hips and run with the receiver; their eyes are on the receiver, not the QB.
- The free safety stays in the deep middle.
- Defenders trail receivers across the field on crossing routes.

**Common confusion**
- **Cover 3:** also 1-high. In Cover 3 the corners bail with a cushion and watch the QB; in Cover 1 they stay on the receiver.
- **Cover 0:** if the robber or safety blitzes, Cover 1 looks very close to Cover 0.

## Cover 2 (zone)

**Pre-snap look**
- Two deep safeties, about 12 to 15 yards deep, each near a hash.
- Corners are short, often pressed or at 5 yards, with outside leverage. They funnel the outside receiver inside.
- Five underneath defenders.

**First-second tells**
- Corners sink only a few yards, then sit in the flat.
- Safeties backpedal and widen toward the sidelines to cover deep halves.
- Underneath defenders drop to spots and face the QB.
- In "Tampa 2", the middle linebacker runs deep down the middle.

**Common confusion**
- **Cover 4:** same 2-high shell. In Cover 4 the corners bail deep; in Cover 2 they stay short.
- **Cover 2 Man:** identical shell. Watch whether underneath defenders follow receivers or sit in areas.
- **Cover 6:** one half of the field plays Cover 2. Check both sides.

## Cover 2 Man (2 man)

**Pre-snap look**
- Two deep safeties, same as Cover 2.
- Corners and nickel often play "trail" technique: tight, inside, and slightly underneath the receiver.
- Linebackers line up on the running back and tight end.

**First-second tells**
- Underneath defenders chase their receivers from behind and underneath, instead of sitting in areas.
- Safeties take deep halves and do not come down.
- Usually only 4 rushers.

**Common confusion**
- **Cover 2 zone:** the pre-snap shell is the same. The only clear difference is whether underneath defenders follow receivers after the snap.
- **Cover 1:** both are man underneath. Count the deep safeties after the snap: 2 for Cover 2 Man, 1 for Cover 1.

## Cover 3

**Pre-snap look**
- One deep safety in the middle, about 12 to 15 yards. Often the defense shows 2-high and one safety rotates down just before or at the snap.
- Corners are off, 7 to 9 yards, with outside leverage.
- Four underneath defenders.

**First-second tells**
- Corners bail (backpedal or turn and run) and keep their eyes on the QB.
- One safety drops down into the curl/flat area ("sky" or "buzz" rotation).
- The free safety goes to the deep middle.
- Underneath defenders drop to areas, not to receivers.

**Common confusion**
- **Cover 1:** also 1-high. Watch the corners. Cover 3 corners give a cushion and look at the QB.
- **Cover 6 / Cover 4:** a late rotation from a 2-high shell can hide Cover 3 until the snap.

## Cover 4 / Quarters

**Pre-snap look**
- Two deep safeties, often shallower than Cover 2 (about 8 to 12 yards), and inside the hashes so they can help against the run.
- Corners are off, 7 to 10 yards.
- Four deep defenders: both corners and both safeties.

**First-second tells**
- Corners bail to deep outside quarters, eyes on the outside receiver.
- Safeties pedal slowly and read the slot or tight end (the "#2" receiver). If #2 goes vertical, the safety carries him, which can look like man.
- Against the run or a quick pass, the safeties come down hard.

**Common confusion**
- **Cover 2:** same 2-high shell. In Cover 4 the corners go deep; in Cover 2 they stay short.
- **Man coverage:** because Quarters "matches" routes, defenders can look like they follow receivers.
- **Cover 6:** one side plays Quarters, the other side plays Cover 2.

## Cover 6 (quarter-quarter-half)

**Pre-snap look**
- Two deep safeties, but the shell is not symmetric. The safeties are often at different depths or widths.
- Quarters is usually played to the wide side of the field or the strength of the formation. Cover 2 is played to the short (boundary) side.
- One corner is short (Cover 2 side), and one corner is off (Quarters side).

**First-second tells**
- One corner sits in the flat while the other corner drops deep.
- One safety takes a deep half on the Cover 2 side. The other safety reads #2 on the Quarters side.

**Common confusion**
- **Cover 2 or Cover 4:** each side looks like one of them. Compare both sides of the field.
- **Cover 3:** if one safety leaves early, the result can look like 1-high.

## Prevent

**Pre-snap look**
- Only used at the end of a half or game, when the defense protects against a long pass.
- Defensive backs are very deep, often 15 to 25 yards.
- Usually 3 or 4 rushers and 7 or 8 in coverage.

**First-second tells**
- Defenders keep backing up to stay deeper than every receiver.
- Short passes are open on purpose; the defense gives them up.

**Common confusion**
- **Deep Cover 3 or Cover 4:** late in a game, normal zones can also play very deep.
- With only 48 plays, this label is too rare for the model to learn on its own. See the "Coverage label merge" issue.

---

## Feature ideas for the model

These are the tells above, written as things the tracking data can measure:

- Number of defenders more than 10 yards past the line of scrimmage, before the snap and at 0.5 s after the snap.
- Safety depth and width, and whether a safety moves down or up in the first second (rotation).
- Corner cushion before the snap, and corner depth change in the first second (bail vs. squat).
- Whether each defender's direction follows the nearest receiver's direction (man) or stays in an area (zone).
- A defender following a motion player across the formation.
- Number of rushers (defenders who move toward the QB at the snap).
