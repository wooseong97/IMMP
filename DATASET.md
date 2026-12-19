# Dataset details

This page complements the dataset steps in the [README](README.md). It lists where each raw dataset comes from, the raw layout the scripts expect, and what the preprocessing produces.

## Where to get each dataset

| Dataset | Where to get it | What goes under `data/` |
|---|---|---|
| CrowdNav | `data_imit.pt`, the demonstration file distributed with [Social-NCE](https://github.com/vita-epfl/social-nce) and used by [Game-Theoretic Forecasting and Planning](https://github.com/portal-cornell/Game-Theoretic-Forecasting-Planning). The Google Drive link in their `docs/SETUP.md` is currently unavailable (see [Social-NCE issue #14](https://github.com/vita-epfl/social-nce/issues/14)). | `demonstration/data_imit.pt` |
| ETH-UCY | The `datasets/eth_ucy` folder of the [AgentFormer](https://github.com/Khrylx/AgentFormer) repository. | The five folders `eth`, `hotel`, `univ`, `zara1`, `zara2`, copied unchanged into `eth_ucy/` |
| SiT | The full [SiT Dataset](https://github.com/SPALaboratory/SiT-Dataset) (request form in their README). | The scene folders, under `SIT_dataset/sit_new/` |
| THÖR | [THÖR - people tracks](https://doi.org/10.5281/zenodo.3382145) on Zenodo. | `THOR/Exp_2_run_1.mat` to `Exp_2_run_5.mat` (only these five files are used) |

## Raw data layout

```bash
IMMP/data
--- demonstration
------ data_imit.pt
--- eth_ucy
------ eth
--------- biwi_eth.txt
--------- biwi_hotel_train.txt
--------- biwi_hotel_val.txt
--------- ...
------ hotel
------ univ
------ zara1
------ zara2
--- SIT_dataset
------ sit_new
--------- Cafe_street_1-002
------------ cam_img
------------ ego_trajectory
------------ label_2d
------------ label_3d
------------ ...
--------- Cafe_street_2-001
...
--- THOR
------ Exp_2_run_1.mat
...
------ Exp_2_run_5.mat
```

**ETH-UCY file format.** Each of the five folders is one leave-one-out split. It holds `<scene>_train.txt` and `<scene>_val.txt` for the training scenes, plus `<scene>.txt` for the held-out scene. The files are space-separated with 17 columns per row: column 0 is the frame index, column 1 the pedestrian id, and columns 13 and 15 the x and y position in meters (columns counted from 0). Copies of ETH-UCY in other layouts, such as 4-column `frame id x y` files, do not work with `ETH_UCY_preprocess.py`.

**SiT scenes.** A scene is used only if it contains `cam_img`, `ego_trajectory`, `label_2d`, and `label_3d`. Scenes without annotations are skipped.

## Format of a preprocessed sample

Every `*.pt` file in `CROWDNAV_processed`, `ETH_UCY_processed`, `SIT_processed_3rd`, and `THOR_processed` is a Python `dict` with the same ten entries. Each sample covers 8 history steps and 12 future steps, and every scene is padded to 150 surrounding agents.

| Key | Shape | dtype | Content |
|---|---|---|---|
| `pos_hist` | (8, 2) | float32 | Past xy of the ego agent (robot) |
| `pos_hist_mask` | (8, 1) | bool | `True` where the ego history step is valid |
| `pos_seeds` | (1, 12, 2) | float32 | Future xy of the ego agent (the planning target) |
| `pos_seeds_mask` | (12, 1) | bool | `True` where the ego future step is valid |
| `neg_hist` | (150, 8, 2) | float32 | Past xy of the surrounding agents |
| `neg_hist_mask` | (150, 8, 1) | bool | `True` where that agent is observed at that step |
| `neg_seeds` | (150, 12, 2) | float32 | Future xy of the surrounding agents |
| `neg_seeds_mask` | (150, 12, 1) | bool | `True` where that agent is observed at that step |
| `agent_mask` | (150,) | bool | `True` for real (non-padded) agents |
| `pad_mask_person` | (150, 150) | bool | `True` where both agents of a pair are real |

Positions are in meters, in an ego-centric frame whose origin is the ego position at the first future step. Always read positions together with their masks: values at masked entries carry no meaning.

Dataset-specific notes:
- **CrowdNav**: the first half of the samples is saved as `train` and the second half as `valid`.
- **ETH-UCY**: only the `_train` and `_val` files are read. Every pedestrian in a scene is used in turn as the ego agent, and frames with a single pedestrian are skipped.
- **SiT**: `SIT_processed_1st` and `SIT_processed_2nd` are intermediate outputs, and training reads `SIT_processed_3rd`. The train and validation scenes are listed in `dataset/SIT/SIT_datamodule.py`.
- **THÖR**: trajectories are resampled from 100 Hz to 2.5 Hz and converted from millimeters to meters. Samples with no surrounding agent are skipped. The first half is saved as `train` and the second half as `valid`.

## Expected number of samples

You can check your outputs against the number of `*.pt` files we obtain.

| Folder | Number of samples |
|---|---|
| `CROWDNAV_processed` | 149,369 train / 149,369 valid |
| `ETH_UCY_processed/eth` | 28,922 train / 4,757 val |
| `ETH_UCY_processed/hotel` | 28,284 train / 4,512 val |
| `ETH_UCY_processed/univ` | 9,079 train / 2,545 val |
| `ETH_UCY_processed/zara1` | 27,187 train / 4,501 val |
| `ETH_UCY_processed/zara2` | 24,656 train / 3,628 val |
| `SIT_processed_3rd` | 6,028 in total, over 49 scene folders |
| `THOR_processed` | 8,099 train / 8,100 valid |
