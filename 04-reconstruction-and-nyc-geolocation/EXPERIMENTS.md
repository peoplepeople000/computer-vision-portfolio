# Experiments and decisions

## When do photographs help choose an address?

In NYCGuessr, a familiar elevated road can retrieve streets in several boroughs. Jim proposed comparing three candidate addresses for each query and investigated four-view support. Ta-Chun developed the selector and analyzed ambiguous streets. The team compared the same 3,560 queries across five spatial folds, assigning each 2 km block to a single fold.

| Method | Spatial validation score | Mean distance error | Errors over 10 km |
| --- | ---: | ---: | ---: |
| Original retrieval | 0.43803 | 3.058 km | 284 |
| Compare three addresses using geographic support | 0.45409 | 2.969 km | 271 |
| Add direct and neighboring photo evidence | 0.46676 | 2.901 km | 275 |

The final selector estimates how many kilometers a switch might save, using candidate agreement and visual evidence from the candidate site and its 24 nearest reference sites. Adding photos brought 89 additional queries within 1 km and cut mean error by 68 m compared with geographic support alone. It fixed 28 errors over 10 km and introduced 32, leaving four more large misses. The development folds were reused during model selection.

On the competition split, original retrieval supplied 4,218 final sites, StreetCLIP supplied 2,162 and MegaLoc supplied 1,528. The public composite was 0.51040. These results come from Table 1 and Section 4.2 of the team report. [Inference](competition/program/run.py) · [Spatial validation](competition/program/validate.py)

## What did the notebook checks establish?

Q1 verifies the supplied mask and preservation of visible pixels. Without clean targets, the quality of the missing region is assessed visually. For Q2, inspecting attention maps showed when a query patch attended almost entirely to itself. Increasing the bandwidth after variance stabilization allowed neighboring patches to contribute. In Q3, a shared lid or text could make two products look alike. Comparing lower-object hue and checking local geometric agreement addressed this failure mode. The 32 pairs were inspected during development, so the observed decisions support a qualitative discussion of failure cases. [Submitted methods and figures](notebooks/vision.ipynb)
