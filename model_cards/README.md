# OmniZen model cards

Upload-ready model cards for the five OmniZen models. Each is a self-contained document with YAML front
matter in the format Hugging Face expects, so it can be published as the `README.md` of a model repository
without editing.

| Model | Card | Parameters (total / non-embedding) | Width | Layers | Heads |
|---|---|---|---|---|---|
| OmniZen 275M | [`omnizen-275m.md`](omnizen-275m.md) | 275,493,760 / 211,268,480 | 640 | 10 | 8 |
| OmniZen 450M | [`omnizen-450m.md`](omnizen-450m.md) | 454,166,976 / 377,096,640 | 768 | 15 | 8 |
| OmniZen 810M | [`omnizen-810m.md`](omnizen-810m.md) | 810,354,816 / 707,594,368 | 1024 | 15 | 16 |
| OmniZen 1.4B | [`omnizen-1.4b.md`](omnizen-1.4b.md) | 1,422,110,720 / 1,293,660,160 | 1280 | 20 | 16 |
| OmniZen 2.7B | [`omnizen-2.7b.md`](omnizen-2.7b.md) | 2,688,613,632 / 2,534,472,960 | 1536 | 30 | 16 |

## Read this before publishing

**These cards describe Ai2's weights under the OmniZen name. No OmniZen weights repository exists, and this
project does not host one.**

- The weights live at `allenai/olmicro-{275m,450m,810m,1.4b,2.7b}-base`, owned by the Allen Institute for AI.
  This project cannot edit those repositories, and does not mirror them.
- Every card says so in its **Weights** section and credits Ai2 in **Attribution**. Keep both sections intact if
  you publish a card. OmniZen did not train these weights.
- The cards carry `license: apache-2.0` because that is the licence Ai2 released the weights under. Do not
  change it to a licence this project has no standing to grant.
- They deliberately omit a `base_model:` field. That field marks a *derived* model on the Hub; OmniZen 275M is
  not a fine-tune or a derivative of Olmicro 275M, it *is* Olmicro 275M. Adding it would misdescribe the model.

## How to use one

Publishing a card is only meaningful together with the weights it describes. If you ever do publish one — for
example under an `omnizen` organisation with Ai2's agreement — it would be as a **mirror**, and the card's
"Weights" section would need to point at the mirror instead of the upstream repository.

Locally, the cards are the canonical description of each model for documentation, release notes and review.

## Keeping them accurate

The numbers in the cards come from `src/omnizen/model.py` (`MODEL_SIZES`, with the parameter counts recorded in
the comments) and the stage-final table in `docs/checkpoints.md`. If either changes, update the cards with it.
