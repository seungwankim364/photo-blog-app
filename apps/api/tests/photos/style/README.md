# Style examples

Seungwan's own edits: `<name>-before.jpg` is the photo as shot, `<name>-after.jpg` is how he published it. The compose prompt's style rules come from these. Later they become few-shot examples and an evaluation set (does the agent's crop land near his?).

Add more as `<name>-before.jpg` + `<name>-after.jpg`. A line here on what changed helps.

| name | before | after | what changed |
|---|---|---|---|
| macwall | 3:4, shelf wall shot from the lower left | ~1.07:1 | turned head-on (yaw 21, pitch 6), near-square |
| concrete | 3:4 portrait | ~1.04:1 | roll -1.6 only; near-square crop of the window grid, edges on structural lines |
| tower | 3:4 street scene with a bus, trees and sky | ~0.95:1 | pitch 6 only, still seen from the side (57°, floors stay diagonal); tight crop of the windows and columns, bus, sky and trees gone. Black and white by hand |
| train | 3:4 | ~0.73:1 | pitch 6.6, aisle stays converging; a bit tighter, vanishing point on the center line, ceiling screens whole |
| forest | 3:2 landscape | ~0.94:1 | pitch 8.6 for the trunks; near-square, road's vanishing point centered, canopy fills the top. People removed by hand |
| louver | 3:4 portrait with parked cars and the road | ~0.94:1 | no geometry change (the diagonals and the curve are the design); building whole with sky above, sidewalk as the base, cars and road gone |
| church | 3:4, Qingdao church shot from close, looking up | ~1:2 | keystone fully corrected; tall crop from just above the crosses to the people at the bottom, sides tight on the towers. The whole building over a squarer crop |

`expected.json` has the angles of each hand edit, for `scripts/eval_straighten.py`.

Black and white stays out of the pipeline; it never changes colors. Removing people is only partly in: with `FILL_ENABLED=true` the compose agent can erase a few small distractions (a person cut by the edge, a sign), never a crowd, and fill a little empty canvas. Everything generated is marked by a mask.
