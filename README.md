# KALAMOS, an ink reader for flat sheets

KALAMOS reads ink on flattened sheets of the Herculaneum scrolls. It takes a mesh and a scan, from your disk or straight from the server of the Vesuvius Challenge, and writes the ink map. One command, on a CUDA card, on a Mac or on a plain processor. On scrolls that are new to all of them the larger of its two nets reads about as well as Studio and Reader V5, the small one a little less well and faster. So pick by speed and licence, and read your own sheet with more than one of them.

* **KALAMOS S** is the small net. Code and weights are MIT and nothing in it has seen a reserved top third, so it is clean for every use. It reads 263 cm² a minute on one RTX PRO 6000.
* **KALAMOS L** is S with a 3D net beside it, 69 cm² a minute. The 3D net grew out of Studio by Priyank Aranke, its weights are CC BY-NC 4.0. **A part of them was trained on the reserved top thirds of eight prize scrolls. By the rules of the 3D Ink Detection Prize nobody may use it in an entry there, and no labels for an entry may come from it.** Why it is in there: I compete for that prize too. A net of the same kind without that part is in my own entry and comes out with it by 10 January 2027.

![The same places read by Reader V5 and by KALAMOS, beside the scan and the label](pictures/pairs.jpg)

*Places on the test scrolls, picked where the label itself is clearest and by no reader, all maps painted by the same rule ([single pictures](pictures/pairs)). Look at the faults too. On sheet w060 of PHerc. 1447 only the middle one of the three letters at the bottom comes out. On PHerc. 0846B the two triangles have lost their base. On PHerc. 0306B there are dark spots where the label has nothing.*

[How to use it](#use-it). [Drag a line between any two readers in your browser](https://andreashad04.github.io/kalamos/). [A film of one sheet](https://andreashad04.github.io/kalamos/film/) (24 seconds).

## Why

The scrolls we want to read are new to every net. I wanted to know what helps an ink reader there, and what only helps on scrolls it has learned from. I also wanted a small net with a free licence that is fast enough for whole scrolls.

## What I tried

Every row is one change and what it does to the area under the ROC curve (1 is perfect, 0.5 is a coin). New scrolls are PHerc. 1447, 0306B and 0846B, no net here has learned from them. Known ones are sheets of PHerc. 0009B, 0343P and 0139 that I left out of my training, but the nets I started from know them.

| | new scrolls | known scrolls | kept |
|---|---|---|---|
| **The small net** | | | |
| two public nets of different build read together, against [argus-v3-ik-clean](https://huggingface.co/l1t-w1n/argus-v3-ik-clean) alone | +0.006 ± 0.002 | +0.009 ± 0.001 | yes |
| the same, against [Rectina m6](https://huggingface.co/evilaliv3/rectina) alone | +0.004 ± 0.004 | +0.003 ± 0.001 | yes |
| both trained on with the data below | +0.003 ± 0.004 | +0.008 ± 0.003 | no |
| the average of their weights before and after that training | +0.002 ± 0.002 | +0.007 ± 0.001 | yes, this is S |
| **The 3D net, from Studio** | | | |
| every window set to the same middle and spread of grey | +0.004 ± 0.002 | -0.001 ± 0.001 | yes |
| trained on with the data below | +0.001 ± 0.003 | +0.008 ± 0.001 | no |
| the average of the weights before and after that training | +0.002 ± 0.002 | +0.005 ± 0.001 | yes |
| the two small nets beside it, one part each to four | +0.002 ± 0.003 | +0.011 ± 0.002 | yes |
| a last stage on 14 papyri without labels | -0.004 ± 0.002 | +0.004 ± 0.001 | one part in ten |
| trained with windows up to 5 voxels off the mesh, so that it forgives a bad one | -0.003 ± 0.002 | 0.000 ± 0.001 | no |
| **Reading** | | | |
| L a second time, upside down | +0.002 ± 0.001 | not measured | no |
| L ten times, turned, mirrored and moved | +0.004 ± 0.001 | not measured | no |
| L at four depths, averaged | +0.002 ± 0.001 | not measured | no |
| S two voxels deeper than the mesh | +0.006 ± 0.004 | -0.008 ± 0.001 | as an option |
| a quarter of the slow background taken off the map of L | +0.005 ± 0.002 | -0.001 ± 0.001 | no |

What I take from it: training on more papyrus helps on the scrolls it comes from, and on new ones I cannot measure a gain. What helps a little there is the way a sheet is read, two nets of different build, even grey values, a second read. All of it is small.

The program does not look for the right depth by itself. I tried three ways: the depth where the nets agree best (0.000 on PHerc. 1447, -0.013 on PHerc. 0343P), the depth where the most ink shows (-0.024 and worse), and a small net that learned to tell how far a mesh lies off the sheet (0.000 to -0.005). They spoiled pages whose mesh was right.

## What came out

KALAMOS S has 0.832 ± 0.016 on the new scrolls and 0.875 ± 0.008 on the known ones, KALAMOS L 0.859 ± 0.016 and 0.894 ± 0.004. The other readers on the same pages stand under [Test your own reader](#test-your-own-reader).

## How I measured

On 105 test pages of seven scrolls: the scan along the sheet and a label for every pixel somebody judged. PHerc. 1447, 0306B and 0846B were labelled by hand, the other pages take the published ink map of the finer scan of the same sheet. 42 pages are from sheets KALAMOS learned from, they are marked and no number here counts them. The errors come from drawing the pages again four thousand times, or blocks of them where a scroll has only two sheets.

What this test cannot see:

* It is my own test, and three new scrolls are few. The error bars know nothing about a fourth one.
* I chose between the rows above partly on these same pages, so the numbers of L are a little kind to it.
* It counts pixels and no letters.
* Nobody can reach 1 on labels drawn by hand. The published ink maps of the four times finer scans get 0.93 there, on the mean of four other scrolls, because some strokes were completed over cracks and some ink was not drawn.

The blank papyrus below is measured with a test by somebody else, [OneSheet Bench](https://github.com/praysimanjuntak/onesheet/blob/main/docs/ink.md#bench-full) by lazyyboyyy. I ran its script as it is and get the numbers of its page for Reader V5 and Argus V3.

## Where it goes wrong

* **It calls blank papyrus ink.** Set so that 80% of the ink is found, KALAMOS L marks 14.2% of the blank papyrus of PHerc. 0841 and KALAMOS S 16.2%, on PHerc. 1447 it is 27.4% and 33.1%. Studio, which the 3D net of L started from, had PHerc. 0841 in its training, so the 14.2% of L is not a clean number there. S and the nets it was made from have not seen that scroll, and nothing in KALAMOS has seen PHerc. 1447.
* **It needs a mesh that lies on the sheet.** Where the mesh leaves it, the map shows the neighbour or nothing, and a few voxels count: one page of PHerc. 0306B goes from 0.69 to 0.78 when it is read two voxels deeper. Where you are not sure, read several depths and look (`--depth`).
* **A mesh can lie either way round.** Most show the text as one reads it, some as in a mirror, and there the text lies on the other side of the sheet. On the wrong side L falls from 0.859 to 0.575 on the new scrolls. So when you see no letters, try `--side both` before anything else.
* **It knows no Greek.** Strokes can be missing, and a dark fibre can look like a stroke. Look at the scan before you read a letter.
* **It is made for scans of 8 to 9.4 µm.** Finer scans have to be read at a coarser level.

## Use it

```
pip install git+https://github.com/AndreasHad04/kalamos
kalamos SURFACE SCAN OUT.tif
```

The weights come with the first run (S 276 MB, L 893 MB more) and are checked. SURFACE is a sheet as VC3D writes it (tifxyz), SCAN one level of the zarr scan it was traced on. Both can be addresses. Nothing has to be downloaded first, only the pieces of the scan that the sheet passes through are read. On Windows install the CUDA build of [PyTorch](https://pytorch.org/get-started/locally/) first, plain `pip` brings the one for the processor. Scans packed as `.vcd3d.zarr`, like the reconstructions of 23 December, need Python 3.12, 3.13 or 3.14:

```
B=https://vesuvius-challenge-open-data.s3.amazonaws.com/PHerc1447
kalamos $B/segments/20260928183144-w060/mesh/20260928183144-on-20250521151220-8.64um.tifxyz \
        $B/volumes/20250521151220-8.640um-1.2m-116keV-masked-fast-q1-c64-v0.3.2.vcd3d.zarr/0 \
        w060.tif --box 976,1976,2656,4156
```

* `--net S` takes the small net. `--box top,bottom,left,right` reads a part of the sheet, it gets the same values as in the whole map.
* `--depth -4,-2,0,2,4` moves the mesh by so many voxels and writes one map for each. Minus is deeper, away from the side that is read.
* `--side down` reads the sheet from its other side and lays the map back on the mesh (in that picture the letters stand as in a mirror, flip it to read them). `--side both` writes both maps.
* Where a scroll has a reconstruction of 23 December, read that one: L scores higher on it on all four scrolls that have both, by 0.002 to 0.027. A mesh that was traced on the first volume has to be moved onto it before, the papyrus lies up to 73 slices higher or lower there. [HARMOS](https://github.com/AndreasHad04/vctomo-align) does that with one command. With the mesh left where it was, S falls from 0.79 to 0.59 at the place of the example above.
* For a finer scan take the level closest to 9 µm and say how many voxels of the mesh go into one, for a 2.4 µm scan `.../2` and `--shrink 4`.
* The 69 cm² a minute of L need the engine in `engine/`: an RTX PRO 6000 Blackwell card, a clone of this repository and `bash engine/build.sh` (CUDA 13, gcc), after that the installed `kalamos` uses it. Everywhere else L runs in PyTorch, on the same card 24 cm² a minute. S needs nothing of it.
* It looks how much memory is free, or how much a container or a cluster job may take, picks its block size by it, and stops with a plain sentence when that is not enough.
* The map has one pixel per voxel, black is 0. The value ranks places, it is not a probability. Beside it lies a json with everything that was used.

## Test your own reader

The test pages are in the [release](https://github.com/AndreasHad04/kalamos/releases/tag/v1.0): the scan along every sheet, the labels, the maps of the other readers, 5.4 GB for all, one zip a scroll. Fetch them, write one map per page with your reader and run

```
python exam/get.py PACK                 # or only one scroll: python exam/get.py PACK PHerc1447
python exam/score.py PACK reader_v5=PACK/maps/reader_v5 mine=my_maps
```

`exam/read.py PACK OUT` makes the maps of KALAMOS again. All readers on the same pages:

| | [Reader V5](https://huggingface.co/domenicor046/reader-v5) | [OpenReader V5](https://huggingface.co/LeeXiangNO1/trigeo-ink-3d) | [Studio](https://huggingface.co/paranke/vesuvius-studio-multiscroll-cpt-20261023) | KALAMOS S | KALAMOS L |
|---|---|---|---|---|---|
| new scrolls, mean of the three | 0.848 ± 0.016 | 0.771 ± 0.019 | 0.851 ± 0.018 | 0.832 ± 0.016 | 0.859 ± 0.016 |
| PHerc. 1447, two sheets in three volumes | 0.846 ± 0.021 | 0.760 ± 0.028 | 0.842 ± 0.021 | 0.830 ± 0.019 | 0.851 ± 0.020 |
| PHerc. 0306B, 14 pieces | 0.798 ± 0.039 | 0.784 ± 0.036 | 0.793 ± 0.047 | 0.804 ± 0.036 | 0.821 ± 0.040 |
| PHerc. 0846B, 5 pieces | 0.900 ± 0.018 | 0.769 ± 0.034 | 0.918 ± 0.014 | 0.861 ± 0.024 | 0.905 ± 0.018 |
| PHerc. 0841, known to Studio and so to L | 0.894 ± 0.011 | 0.775 ± 0.015 | 0.927 ± 0.010 | 0.907 ± 0.011 | 0.930 ± 0.010 |
| sheets of scrolls they know (PHerc. 0009B, 0343P, 0139) | 0.850 ± 0.005 | 0.751 ± 0.011 | 0.875 ± 0.005 | 0.875 ± 0.008 | 0.894 ± 0.004 |
| cm² a minute on one RTX PRO 6000, the nets alone | 48 | 25 |  | 263 | 69 |
| licence of the weights | CC BY-NC | MIT | CC BY-NC | MIT | CC BY-NC |

Differences below the error bar mean nothing. The script also gives the error of each difference, it is smaller, because all readers see the same pages. OpenReader V5 is the net with one channel, in windows of 512 pixels, and it learned from a part of PHerc. 0306B. If you find a mistake in the test, tell me.

## What it learned from

`training.json` has every place with its coordinates. `volumes` are the scans any net saw there, `volumes_s` those the two nets of S saw.

* 823 crops at 713 places of PHerc. 0009B, PHerc. 0139, PHerc. 0343P and PHerc. 0814, with the ink maps the Vesuvius Challenge publishes for the finer scans of the same sheets. S saw 797 crops at 695 places of them.
* 59 sheets, 433 cm², of PHerc. 0125, PHerc. 0257, PHerc. 0800, PHerc. 0813, PHerc. 1203 and PHerc. 1218. For S their labels are the maps of the two nets it started from, for L the maps of Studio as well.
* L only: 194 places without any label, 705 cm² on 14 papyri, PHerc. 0125, PHerc. 0191, PHerc. 0257, PHerc. 0800, PHerc. 0813, PHerc. 1203, PHerc. 1218 and PHerc. 1545 over their full height, and PHerc. 0525, PHerc. 1482p, PHerc. 1585p, PHerc. 1592p, PHerc. 1756p and cass94snumero. That was the last stage, where the net learned to give what its own parts give together: Studio, the net trained on the crops and sheets, and the two small nets.
* The nets it started from: argus-v3-ik-clean by l1t-w1n and Rectina m6 by evilaliv3, for the 3D net of L Studio by Priyank Aranke. The 3D net is an average of weights, 45 parts Studio, 45 parts the net trained on the crops and sheets, 10 parts the one from the last stage. This last part changes the reading by less than 0.003.

PHerc. 1447, 0306B and 0846B were in none of it.

**The reserved top thirds of the Grand Prize scrolls:** KALAMOS S has seen none of them, neither as scan nor through a label or a teacher. Its sheets end below them. Its labels are the ink maps the Challenge publishes for four other scrolls and the maps of the two nets it started from, and none of the 13 scrolls is in the training lists of those two. KALAMOS L has: the last stage, a tenth of its 3D net, learned from 241 cm² inside the reserved thirds of eight scrolls.

## Licences and thanks

The code and KALAMOS S are under the MIT License. The 3D net of KALAMOS L is a changed version of the Studio weights by Priyank Aranke, which are under CC BY-NC 4.0, so it carries the same licence. Changed: trained on with the data above, then averaged with the original. `NOTICE.md` names everything that is in here.

The scans, meshes and ink maps are by the Vesuvius Challenge and EduceLab (CC BY-NC 4.0). The labels of PHerc. 1447 are by [Youssef Nader](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) (CC BY-NC 4.0), those of PHerc. 0306B and 0846B by Jeff Chen, from [HercuLabels](https://huggingface.co/datasets/Dreamskid/herculabels) (these zones are under MIT). OneSheet Bench is by lazyyboyyy. The engine stands on the kernels of HerculeX by Adam Betka (MIT).
