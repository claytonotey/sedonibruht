# Camera and multiplier

The browser uses 16 orthogonal camera axes. The first points right and the second points down, matching the desktop viewer. Distances along the next two axes set the depth and slab centers. The remaining twelve coordinates affect position in the full space. They matter when turning the camera, aligning a slice, choosing camera-based seeds, or using the camera position as the next initial point.

A **screen plane** selects the first two camera axes. A **seed plane** decides how the two coordinates of the parameter $c$ enter the recurrence when the source uses a fixed plane. The **Follow seed plane** view retains the browser's earlier Veil projection. The eight numbered scenes use the native seed, camera, slice and twist presets. **Zero divisor** and **Near zero** start at $(e_4-e_{15})/\sqrt2$.

## Navigation

Each pair of banks spans the 14 directions perpendicular to the image. Changing banks leaves the current projection intact.

| Bank | Preferred directions |
| --- | --- |
| Core | Largest overlap with the octonion subspace on indices 0–3 and 8–11 |
| Transverse | Orthogonal complement to Core in hidden space |
| Compression | Smallest stretch under right multiplication by the twist multiplier |
| Expansion | Orthogonal complement to Compression in hidden space |

Each bank contains seven directions. The first three slots select pairs 1–2, 3–4 and 5–6. The last slot selects direction 7 only. Turning uses those hidden directions to replace the visible axes gradually, with the world-space camera position held fixed. The Z and W slice controls always refer to the same camera normals, regardless of bank.

The browser computes both pairs of banks from small symmetric eigenproblems. It carries the control frame through a turn. After changing the multiplier or restoring a view, it computes the navigation directions again on first use. The desktop also gradually realigns idle controls. In tied eigenspaces, the exact control directions can differ between machines. Imported views use their saved camera axes.

## Initial point and twist

**Focus** moves the camera center to $q_0$. **Commit** sets $q_0$ to the current center. It preserves the direction of the imaginary part when editing its magnitude. Resetting the camera keeps the chosen initial point and multiplier. Both points can be entered directly using all 16 coordinates. Their real part is the first entry, followed by the coefficients of $e_1$ through $e_{15}$.

The multiplier is $\cos\theta + d\sin\theta$, where $d$ is a unit vector on $(e_1,e_8,e_9,e_{10})$. Direction changes move on the unit three-sphere along three transported tangents. Even at zero strength the prepared direction survives. Changing a signed unit map applies an invertible algebra symmetry to the camera frame. The 168 Fano-plane permutations and 16 sign masks yield 2,688 choices.

## Verification

From the repository root, run the standalone tests. The second command also compares the browser implementation with the eight scenes from the native CPU scout.

```bash
node tests/flight.cjs
make scout && node tests/flight.cjs --scout ./sedonibruht-scout
```

