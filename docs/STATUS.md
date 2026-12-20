# Release snapshot

Version 0.1.0 uses development revision `b08ef1a0ea056fb2a847208c4fb22a00e87ad7c8`.
The desktop GUI and CLI share the automated pre-alignment
implementation. See the [method](PAPER_METHOD.md), [figure checks and
limitations](PAPER_VALIDATION.md) and [build-specific checks](../VALIDATION.md).

The software processes one chosen in-vivo plane against one or more ex-vivo
planes. It supports visual review and exports. A supported transform does
not establish biological identity. A plane can lack a final SomaPrint result.
Review the images and the trajectory across planes.

## Performance scope

The desktop overlaps independent work within one run, preserving the plane order
and full search coverage. See [performance and control checks](PAPER_VALIDATION.md#performance-and-control-checks)
for the tested setup, limits of GPU acceleration and repeatability checks.

## Desktop replay with saved labels

We imported the original integer label images for the five illustrated
CA1 and LFOV plane pairs into the Windows application. The CA1 target
was an extracted plane. The LFOV test stack contained planes 15, 20, 25
and 30, in that order. The desktop reported their positions in these
test files. We mapped those positions back to the original planes before
comparing the results with the full stacks.

With fixed labels, both the CPU and CUDA runs reproduced the refined
transforms, round counts and ordered final pairs from the reference run.
We also computed centroids directly from the input label pixels. All
2,674 rows of the exported pair tables retained the correct original
label and centroid coordinates on both sides. The test checks data
handling and repeatability. The cell identities have no independent
ground truth in this comparison.

## Why inspect neighboring planes?

The short-side separation filter can change the shortlist in either
direction. For example, in the same CA1 stack as panel G, plane 14 gave
1,158 pairs with the filter. Without it the statistical fit did not
complete. On plane 15, the filtered run gave 25 pairs with a reflection,
whereas the run without the filter gave 1,125 pairs without a reflection.
Both runs on plane 15 met the round-count criterion for support. The
figure workflow retains the filter. A sudden change in orientation or
pair count warrants checking the images before interpreting the result.

## Examples and environment

Compatible compute environments and saved `.trufact` files can be reused.
The complete release ZIP contains all three sample datasets. A Git checkout
includes the M1 pair. [Add the two stacks](DEVELOPMENT.md#optional-larger-example-inputs)
for the other exercises. RELEASE_PROVENANCE.json records the source revision
and sample file checksums.
