"""Who is who in a battalion. Each look has its own head, blossom, bones, great thorns and stance, on the same limbs.

To make another one, add it here: `seed` alone already changes every thorn and flower. Places on the head are in metres
from where it turns on the neck. `drifts` says where blossom lies on the trunk: middle, and how far it reaches.
"""

# The gap is barred by thorns, let down like the gate of a keep.
GATE = dict(
    seed=11, eyes=(-1, 1),
    bough=((-.500, .390, .430), (-.430, .250, .330), (-.340, .290, .215), (-.215, .262, .150), (-.120, .318, .098), (.0, .352, .082), (.110, .322, .104), (.230, .258, .148), (.330, .300, .240), (.470, .240, .330), (.520, .370, .455)),
    bough_r=(.009, .022, .030, .036, .042, .046, .043, .037, .030, .021, .009),
    tines=((.13, (-.50, .35, .55), .19), (.24, (-.20, -.35, .85), .17), (.80, (.15, .62, .50), .20), (.90, (.62, -.40, .42), .20)),
    bars=((-.122, .150, .0115, .03), (-.088, .200, .0135, .05), (-.028, .165, .0125, -.02), (.026, .225, .0145, .03), (.090, .185, .0130, -.06), (.124, .135, .0110, -.03)),
    drifts=(((-.32, -.08, .72), .34), ((.05, -.28, .80), .30), ((-.54, .02, .48), .24), ((.36, .0, .68), .24), ((-.20, -.42, .52), .22)), blossom=260,
    sloes=16, ribs=(1, ((.06, .55, .0150), (.16, .45, .0165), (.26, .40, .0170), (.36, .50, .0160))),
    pose={},
)

LOOKS = {"Gate": GATE}
