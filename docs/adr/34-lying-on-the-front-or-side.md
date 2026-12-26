# 34. Lying on the front or side

- **Rest:** a figure held by `body` alone on a level plane (`placing.lying`) lies down to rest by rolling (`placing.rest`). Each roll lowers the centre of mass, so it ends (2 to 8 rolls, about 20 ms a frame). The root keeps x and z of where the figure was set down.
- **From its own tilt, every frame,** never from the frame before: the turn is a function of the pose, so the same pose rests alike in every frame and a loop closes. For the horizontal place, rejected: rolling about the pivots (more slide of the contacts, and it needs state across frames in the clip's placement); fitting the contacts to the frame before or to the hold's first frame (a limb the pose slides along the floor drags the body with it).
- **Only `body` alone:** every other hold keeps its rule, so nothing that stands, sits, kneels or hangs moves; a figure held by `body` and another place keeps the lowest point and turns to meet the other.
- **Balance** judges lying figures on all that touches ([ADR 20](20-balance.md)). `supine_rest` is held by `body`.
- **A trunk that curls up from the floor is not held by `body`:** the figure would roll back onto its bent spine and the feet leave the floor. The crunch is held by `back` and by heel and ball of both feet, with legs that reach.
- **Runtime:** the metadata lists `masses` (each segment's share, joint and offset, from `masses.describe`), so a port and `Holds` find the centre of mass of [ADR 20](20-balance.md) without the table; without them `Holds` keeps the lowest point.
- **Fixture:** `tests/data/lying.yaml`, on the front and on the right side, and a clip lifting the top leg 30°: every check of `pipeline motion` passes on both models; the clip's first frame is the pose alone and its loop closes. No example of its own on the front or side: `supine_rest` shows the rule in the release.
- **Not added:** anchors on the chest or side: the roll needs none.
- **Open:** a figure that lies and holds another place as well; soft tissue (the rigid figure rests on three or more vertices; what lies beside them stays as far off the floor as its shape keeps it).
