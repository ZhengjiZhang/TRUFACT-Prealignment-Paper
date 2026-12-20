TRU-FACT example images

The complete release ZIP includes all three exercises. A Git checkout includes
exercise 1. For exercises 2 and 3, add the two numbered folders from the
separate TRUFACT-Example-Data.zip or use the complete release ZIP.

Choose one exercise. All distributed TIFFs already contain one intensity channel.
Plane numbers below start at 1, as in the desktop GUI.

1. Single plane to single plane: open the two TIFFs in this folder. See below.

2. Single plane to stack: open 02_one_plane_to_stack/in_vivo_single_plane.tif
   and ex_vivo_zstack_22_planes.tif from the same subfolder. The 22 ex-vivo planes are
   in acquisition-file order. The in-vivo pixels come from the green component
   of the supplied RGB JPEG; the ex-vivo pixels match the green channel in
   each original TIFF. Try ex-vivo planes 11-13 first, then widen the range
   and compare rankings, overlays and transform consistency in Across planes.
   The in-vivo source filename specifies 1.31 um/px.

3. Stack to stack: open 03_stack_to_stack_Dataset2/in_vivo_Dataset2_zstack.tif
   on the in-vivo side and ex_vivo_Dataset2_zstack.tif on the ex-vivo side.
   Select in-vivo plane 33 of 121. The program matches one chosen in-vivo
   plane per run; select another and run again to explore a different depth.
   Alternatively, open in_vivo_Dataset2_z033.tif on the in-vivo side and leave
   its selector at 1. It contains exactly the same pixels as stack plane 33.
   Start with ex-vivo planes 26-30 of 42, inspect the neighborhood of plane 28,
   then include distant planes. The reference depth is approximate. Review the
   overlays and nearby transforms; distance from 28 alone does not establish
   a mismatch. Source filenames give axial steps of 5 um in vivo and 2 um
   ex vivo. For lateral pixel calibration, check the acquisition settings.

For each exercise, choose both images from the same folder.

Single-plane first-run example: 2_M1_2P_WangEtAl_Fig2

Open the two supplied single-channel TIFFs on the corresponding sides:

  In-vivo -> Open image...    -> in_vivo_M1_2P.tif  (512 x 512 pixels)
  Ex-vivo -> Open image(s)... -> ex_vivo_M1_2P.tif  (1024 x 1024 pixels)

These are the recommended M1 2P examples for a first run.
The maintainer selected this pair for cleaner Cellpose segmentation with the
usual settings, more cells, and clearer alignment in their tests. Results can
still depend on the model, parameters and environment; these images are not
cell-identity ground truth or an accuracy benchmark.

Both files contain one 16-bit intensity plane, so the default channel and plane
selection already selects the supplied image. Green describes the original
channel; the extracted intensity image can display as grayscale. The supplied
files are byte-for-byte copies of the existing Example_M1_2P_green extractions.
No resizing, cropping, normalization or new geometric transform was applied.

Prepare the compute environment and open both images. In Inputs, leave Auto-detect
scale on and use 1.31 um/px for the in-vivo size under Pixel calibration. Click Run.
The maintainer confirmed 1.31 um/px from the original filename (pixellength_1d31).
The in-vivo TIFF header reads about 0.342773 um/px. The ex-vivo header reads about
0.710227 um/px and has not been independently verified.
No masks are supplied; the first run needs Cellpose and compatible weights.

Review Images/masks, Alignment, Cell matches and Statistics as described in the
main README. This is a single ex-vivo plane, not a z-stack; Across planes has no
neighboring depths to compare. An automated supported label is not a guarantee.

Source channels (0-based):
  in_vivo_M1_2P.tif <- invivo_S1H1AVG_160um-zoom2-biColor_00001_flippixellength_1d31.tif
                       channel 0 (first channel)
  ex_vivo_M1_2P.tif <- exvivoS1H1_z160_confocal_maxzproj3.tif
                       channel 1 (second channel)

Before images are loaded, the Open dialogs start in this example_data folder.
You can choose your own folder at any time; after loading an image, that side's
next dialog starts in its current image folder.
