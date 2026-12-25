# KALAMOS

KALAMOS reads ink on flattened sheets of the Herculaneum scrolls. It takes a mesh and a scan, from your disk or straight from the server of the Vesuvius Challenge, and writes the ink map. One command, on a CUDA card, on a Mac or on a plain processor. On three scrolls that none of these nets learned from (only OpenReader V5 knows a part of one), **KALAMOS L** is 0.011 ± 0.009 ahead of Reader V5: 0.859 against 0.848, Studio 0.851, OpenReader V5 0.771 (area under the ROC curve, 1 is perfect, 0.5 is a coin). The lead is clearer elsewhere: 86.9% of the known letters of PHerc. Paris 4 read right (Reader V5 84.5%) and 25 wrong ones in their place (41), 12.3% of blank papyrus marked as ink (14.8%), 0.894 on other sheets of scrolls they know (0.850).

**A part of the weights of KALAMOS L was trained on the reserved top thirds of eight prize scrolls. By the rules of the 3D Ink Detection Prize nobody may use it in an entry there, and no labels for an entry may come from it.** Its weights are under CC BY-NC 4.0. Why it is in there: I compete for that prize too. A net of the same kind without that part is in my own entry and comes out with it by 10 January 2027.

**KALAMOS S** is the small net beside it. It is clean for every use: nothing in it has seen a reserved third, and code and weights are MIT whole. It reads 263 cm² a minute on one RTX PRO 6000, five times as much as Reader V5, and reaches 0.832 on the same three scrolls. That is why it is in here too.

![The same places read by Reader V5 and by KALAMOS, beside the scan and the label](pictures/pairs.jpg)

[Drag a line between any two readers in your browser](https://andreashad04.github.io/kalamos/), or watch [the film](https://andreashad04.github.io/kalamos/film/) (24 seconds).

*Places on the test scrolls, picked where the label itself is clearest and by no reader. All maps are painted by the same rule. [Single pictures](pictures/pairs)*

## How well it reads

| | [Reader V5](https://huggingface.co/domenicor046/reader-v5) | [OpenReader V5](https://huggingface.co/LeeXiangNO1/trigeo-ink-3d) | [Studio](https://huggingface.co/paranke/vesuvius-studio-multiscroll-cpt-20261023) | **KALAMOS S** | **KALAMOS L** |
|---|---|---|---|---|---|
| *licence of the weights* | CC BY-NC | MIT | CC BY-NC | MIT | CC BY-NC |
| **Scrolls none of them learned from** (PHerc. 1447, 0306B, 0846B) | 0.848 | 0.771 | 0.851 | 0.832 | **0.859** |
| PHerc. 1447 alone, two sheets in three volumes | 0.846 | 0.760 | 0.842 | 0.830 | **0.851** |
| PHerc. 0306B, 14 pieces labelled by hand | 0.798 | 0.784 | 0.793 | 0.804 | **0.821** |
| PHerc. 0846B, 5 pieces labelled by hand | 0.900 | 0.769 | **0.918** | 0.861 | 0.905 |
| PHerc. 0841, known to Studio and so to L | 0.894 | 0.775 | 0.927 | 0.907 | **0.930** |
| Other sheets of scrolls they know (PHerc. 0009B, 0343P, 0139) | 0.850 | 0.751 | 0.875 | 0.875 | **0.894** |
| Known letters of PHerc. Paris 4 read right, out of 1,347. Paris 4 was in the training of the nets KALAMOS started from | 84.5% | 63.3% | 82.7% | **87.2%** | 86.9% |
| Another letter in its place | 41 | 38 | **25** | 32 | **25** |
| Blank papyrus marked as ink, when 80% of the ink is found ([OneSheet Bench](https://github.com/praysimanjuntak/onesheet/blob/main/docs/ink.md#bench-full) by lazyyboyyy) | 14.8% | 33.2% | 13.8% | 15.8% | **12.3%** |
| cm² a minute, the nets alone on one RTX PRO 6000, L with its engine | 48 | 25 |  | **263** | 69 |

The first six numbers are the area under the ROC curve: how often a place with ink gets a higher value than a blank one, 0.5 is a coin, 1 is perfect. They are counted on 63 test pages with labels drawn by hand or made from finer scans. Nobody can reach 1 on labels drawn by hand: there even the published ink maps of the four times finer scans get 0.93, on the mean of four other scrolls, because some strokes were completed over cracks and some ink was not drawn.

Read the first line first, nobody can have learned those by heart. KALAMOS L is ahead of Reader V5 there by 0.011 ± 0.009 and of Studio by 0.008 ± 0.005. KALAMOS S stays 0.016 ± 0.006 below Reader V5 and is ahead of the other readers with MIT weights that I tried: of OpenReader V5 by 0.061 ± 0.015, of the two nets it was made from by 0.009 ± 0.003 and 0.006 ± 0.004. On PHerc. 1447 it depends on the volume: on the first one and on its reconstruction Reader V5 is a little ahead of KALAMOS L (0.853 and 0.859 against 0.850 and 0.852, within the error), on the 8.139 µm scan of December KALAMOS L is ahead (0.851 against 0.826). On PHerc. 0846B Studio reads better than KALAMOS L. On other sheets of scrolls they know KALAMOS S leads Reader V5 by 0.025 ± 0.005, KALAMOS L by 0.043 ± 0.002.

The blank papyrus is a test by somebody else: lazyyboyyy's OneSheet Bench, scans, labels and a script in one download. I ran the script as it is, and it gives me the numbers of the OneSheet page for Argus V3 and for Reader V5. On the three windows of PHerc. 0841 KALAMOS L marks 14.2% of the blank papyrus and KALAMOS S 16.2%, Reader V5 19.8% and Argus V3 19.1%. On the two of PHerc. 1447 KALAMOS L is level with Reader V5 (27.4% and 27.2%), KALAMOS S stays behind it with 33.1%, Argus V3 has 34.3%. Neither KALAMOS nor Reader V5 has learned from PHerc. 1447. PHerc. 0841 was in the training of Studio, which the 3D net of KALAMOS L started from. KALAMOS S and its parents have not seen it.

The letters are my own test: a letter recognizer reads the maps where the text is known. I tried ten recognizers in four groupings, and in each grouping the maps of both KALAMOS nets give more right letters than those of Reader V5. How many letters turn into another one depends on the recognizer.

OpenReader V5 is the net with one channel, in windows of 512 pixels, the better of the two sizes I tried. It learned from a part of PHerc. 0306B.

Everything above the letters comes out of the test below. If you find a mistake in it, tell me.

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

* **Where a scroll has a reconstruction of 23 December, read that one.** KALAMOS L scores higher on it on all four scrolls that have both, by 0.002 to 0.027. A mesh that was traced on the first volume has to be moved onto it before, the papyrus lies up to 73 slices higher or lower there. [HARMOS](https://github.com/AndreasHad04/vctomo-align) does that with one command. With the mesh left where it was, KALAMOS S falls from 0.79 to 0.59 at the place of the example above.
* **Where you are not sure that the mesh lies on the sheet, read several depths and look:** `--depth -4,-2,0,2,4` moves the mesh by so many voxels and writes one map for each. Minus is deeper, away from the side that is read. One page of PHerc. 0306B goes from 0.69 to 0.78 when it is read two voxels deeper. On the three new scrolls together KALAMOS S has 0.838 two voxels below the mesh and 0.832 on it, on the older meshes of PHerc. 0009B, 0343P and 0139 0.867 and 0.875. I tried to let the reader pick the depth by itself. That spoiled pages whose mesh was right, so the choice is yours.
* **A mesh can lie either way round.** Most show the text as one reads it. Some show it as in a mirror, the traced ones of PHerc. 0306B and 0846B among my test pages do, and there the text lies on the other side: `--side down` reads the sheet as one sees it from there and lays the map back on the mesh (in that picture the letters stand as in a mirror, flip it to read them). On the wrong side the reader looks at the back of the papyrus: KALAMOS L falls from 0.859 to 0.575 on the three new scrolls. So when you see no letters, try `--side both` before anything else, it writes both maps.
* `--net S` takes the small net, `--box top,bottom,left,right` a part of the sheet. A part gets the same values as in the whole map.
* A sheet from a finer scan: take the level closest to 9 µm and say how many voxels of the mesh go into one, for a 2.4 µm scan `.../2` and `--shrink 4`.
* The 69 cm² a minute of KALAMOS L need the engine in `engine/`: an RTX PRO 6000 Blackwell card, a clone of this repository and `bash engine/build.sh` (CUDA 13, gcc), after that the installed `kalamos` uses it. Everywhere else L runs in PyTorch, on the same card 24 cm² a minute. S needs nothing of it.
* It looks how much memory is free, or how much a container or a cluster job may take, picks its block size by it, and stops with a plain sentence when that is not enough.
* More reads of the same sheet bring little, so the program reads once: a second one upside down gives KALAMOS L 0.002 on the three new scrolls, ten reads (turned, mirrored, moved) 0.004. A mesh that lies better on the sheet brings more than that.
* The map has one pixel per voxel, black is 0. The value ranks places, it is not a probability. Beside it lies a json with everything that was used.

## Test your own reader

The test pages are in the [release](https://github.com/AndreasHad04/kalamos/releases/tag/v1.0): the scan along every sheet, the labels, the maps of the other readers, 5.4 GB for all, one zip a scroll. Fetch them, write one map per page with your reader and run

```
python exam/get.py PACK                 # or only one scroll: python exam/get.py PACK PHerc1447
python exam/score.py PACK reader_v5=PACK/maps/reader_v5 mine=my_maps
```

You get the table above with error bars, every set apart. The pack has 105 pages, 42 of them from sheets KALAMOS learned from. They are marked, and no row above counts them. `exam/read.py PACK OUT` makes the maps of KALAMOS again.

## What it learned from

`training.json` has every place with its coordinates. `volumes` are the scans any net saw there, `volumes_s` those the two nets of S saw.

* 823 crops at 713 places of PHerc. 0009B, PHerc. 0139, PHerc. 0343P and PHerc. 0814, with the ink maps the Vesuvius Challenge publishes for the finer scans of the same sheets. S saw 797 crops at 695 places of them.
* 59 sheets, 433 cm², of PHerc. 0125, PHerc. 0257, PHerc. 0800, PHerc. 0813, PHerc. 1203 and PHerc. 1218. For S their labels are the maps of the two nets KALAMOS S started from, for L the maps of Studio as well.
* L only: 194 places without any label, 705 cm² on 14 papyri, PHerc. 0125, PHerc. 0191, PHerc. 0257, PHerc. 0800, PHerc. 0813, PHerc. 1203, PHerc. 1218 and PHerc. 1545 over their full height, and PHerc. 0525, PHerc. 1482p, PHerc. 1585p, PHerc. 1592p, PHerc. 1756p and cass94snumero. That was a last stage, where the net learned to give what its own parts give together: Studio, the net trained on the crops and sheets, and the two small nets.
* The nets it started from: [argus-v3-ik-clean](https://huggingface.co/l1t-w1n/argus-v3-ik-clean) by l1t-w1n and [Rectina m6](https://huggingface.co/evilaliv3/rectina) by evilaliv3, for the 3D net of L [Studio](https://huggingface.co/paranke/vesuvius-studio-multiscroll-cpt-20261023) by Priyank Aranke. The weights here are averages of the original and the trained ones, in the 3D net 45 parts Studio, 45 parts the net trained on the crops and sheets, 10 parts the one from the last stage. This last part changes the reading by less than 0.003: 0.8588 with it and 0.8591 without on the scrolls none learned from, 0.8937 and 0.8930 on other sheets of known scrolls, at most 0.0010 on any of the twelve sets, and 12.3% against 12.2% of blank papyrus marked.

What the parts give, the same test:

| | argus-v3-ik-clean alone | Rectina m6 alone | both, mean of the logits | KALAMOS S |
|---|---|---|---|---|
| scrolls new to all of them | 0.823 | 0.826 | 0.830 | 0.832 |
| PHerc. 0841, new to them too | 0.896 | 0.891 | 0.902 | 0.907 |
| other sheets of scrolls they know | 0.859 | 0.865 | 0.868 | 0.875 |

So on new scrolls the gain of S comes from two nets of different build that make different mistakes. My training adds where there were ink maps to learn from, 0.007 on other sheets of known scrolls. On new ones it changes little: 0.833 for the trained nets alone, 0.830 for their parents, 0.832 for the averages of both that are KALAMOS S.

PHerc. 1447, 0306B and 0846B were in none of it. PHerc. 0841 was in the training of Studio. They are the test.

**The reserved top thirds of the Grand Prize scrolls:** KALAMOS S has seen none of them, neither as scan nor through a label or a teacher. Its sheets end below them. Its labels are the ink maps the Challenge publishes for four other scrolls and the maps of the two nets it started from, and none of the 13 scrolls is in the training lists of those two. KALAMOS L has: the last stage, a tenth of its 3D net, learned from 241 cm² inside the reserved thirds of eight scrolls.

## Limits

* It knows no Greek. Strokes can be missing, and a dark fibre can look like a stroke. Look at the scan before you read a letter.
* It is made for scans of 8 to 9.4 µm. Finer scans have to be read at a coarser level.
* It needs a good surface. Where the mesh leaves the sheet, the map shows the neighbour or nothing.

## Licences and thanks

The code and KALAMOS S are under the MIT License. The 3D net of KALAMOS L is a changed version of the Studio weights by Priyank Aranke, which are under CC BY-NC 4.0, so it carries the same licence. Changed: trained on with the data above, then averaged with the original. `NOTICE.md` names everything that is in here.

The scans, meshes and ink maps are by the Vesuvius Challenge and EduceLab (CC BY-NC 4.0). The labels of PHerc. 1447 are by [Youssef Nader](https://huggingface.co/datasets/YoussefMoNader/ink-8um-pherc1447-surfaces) (CC BY-NC 4.0), those of PHerc. 0306B and 0846B by Jeff Chen, from [HercuLabels](https://huggingface.co/datasets/Dreamskid/herculabels) (these zones are under MIT). OneSheet Bench is by lazyyboyyy. The engine stands on the kernels of HerculeX by Adam Betka (MIT).
