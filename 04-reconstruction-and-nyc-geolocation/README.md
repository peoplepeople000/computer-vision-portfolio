# Image reconstruction, patch attention and NYC street-view geolocation

**Team contributions.** The Q1–Q3 notebook lists Jim Lo and Ta-Chun Tai as team members and credits Ta-Chun Tai in the implementation header. For Q4, I proposed comparing three candidate addresses and explored how the four compass views could support each proposal. Ta-Chun developed the address selector and studied visual cues behind errors on similar streets. We reviewed difficult cases together and chose the final approach. This division is documented in Section 7 of the submitted report.

## IPython notebook · Q1–Q3

1. **Masked reconstruction.** A frozen ViT masked autoencoder receives the visible patches. The decoder fills the missing pixels while preserving every visible pixel exactly.
2. **Patch attention denoising.** Each pixel compares its 7 × 7 RGB patch with patches in a 21 × 21 neighborhood. Attention weights determine how much the neighboring center pixels contribute to its estimate.
3. **Instance localization.** Frozen DINO patch features propose a matching object. Color agreement and geometrically consistent local features help distinguish a particular object from visually similar ones. The run accepted 12 of 32 pairs and rejected 20. Ground-truth boxes and presence labels were unavailable.

![Masked reconstruction example from the submitted notebook](assets/reconstruction.png)

Open the notebook in Colab with the three supplied question ZIPs in `/content`. The setup cell pins Transformers and extracts the inputs. The portfolio edition removes student IDs and transient widget output. [Open the notebook](notebooks/vision.ipynb)

## Kaggle · Q4 · NYCGuessr

Given north, east, south and west photographs, predict the camera's latitude, longitude and NYC borough. The system retrieves plausible training sites, then compares three proposed addresses using geographic agreement and the visual similarity of both the proposed site and its neighbors. The selected site supplies all three output fields.

### Four-view comparison

![North, east, south and west views for query 10772 and the sites selected by two model variants](assets/four-view-address-comparison.jpg)

Figure 3 from our Q4 report illustrates my work on using four views to compare candidate addresses. The top row shows a Bronx validation query. Geographic evidence alone favored a Manhattan site 11.19 km away (bottom row). With photo and neighborhood evidence, the team’s selector chose a Bronx site 0.20 km away (middle row). Even at that distance, the foreground changes from an elevated road to trees and apartments.

**Team public score · 0.51040.** The metric assigns 90% to a function of mean great-circle distance and 10% to borough macro-F1. The final CPU replay reproduced all 7,908 submitted rows byte for byte.

[Selected experiments](EXPERIMENTS.md) · [Selector implementation](competition/program/selector.py) · [Submitted predictions](competition/output/submission.csv) · [Score receipt](competition/output/score_receipt.json)

## Reproduce the final predictions

Work in `competition/` with Python 3.12. Copy `program/assets/` and `output/validation_choices.npz` from the original Q4 code ZIP into the same relative paths. These contain the fitted selector, cached model inputs, reference table and historical validation choices.

```sh
python -m pip install -r requirements.txt
python program/run.py --verify
python program/validate.py
```

The first command after installation runs inference from saved retrieval and image evidence. The second recomputes the historical validation metrics from archived selections. The complete submitted ZIP in the private archive also includes upstream source, the executed Q4 notebook and the original AI-use disclosure. Processing fresh photographs requires the upstream models and image data.
