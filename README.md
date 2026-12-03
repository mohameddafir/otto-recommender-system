# OTTO Multi-Objective Recommender System

A two-stage recommender system (candidate generation + LightGBM reranker) built for the Kaggle competition [OTTO - Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system).

## Presentation video

**[Watch the 5-minute presentation](https://drive.google.com/file/d/1SAPwzljj_i6kl3Bg89iTeR_QEmmepbMV/view?usp=sharing)**

Built in Google Colab (CPU for most steps, a T4 GPU only for the neural network).

## Task

- **Data:** user sessions made of events (`aid` = product id, `ts`, `type` = click / cart / order). Train = 4 weeks (12.9M sessions, 216.7M events). Test = the following week (1.67M sessions).
- **Goal:** for each test session, predict up to 20 products for each of the 3 event types (clicks, carts, orders).
- **Metric:** Recall@20 per type, weighted 0.10 clicks, 0.30 carts, 0.60 orders.

## Results

| Version | What changed | Validation | Public LB | Private LB |
|---|---|---|---|---|
| v1 | visited products + co-visitation + LGBMRanker | 0.5646 | 0.56972 | 0.56945 |
| v2 | + neural network candidates and similarity features | 0.5709 | 0.57581 | 0.57545 |

The local validation follows the leaderboard closely: the gain from v1 to v2 is about +0.006 on both.
<img width="1416" height="329" alt="image" src="https://github.com/user-attachments/assets/14160d75-af1e-4718-9221-1d84e75b8483" />


## Architecture (overview)

A **two-stage recommender architecture**:

1. **Stage 1, candidate generation:** reduces about 1.8M products to about 87 candidates per session, from three sources: visited products, a co-visitation matrix, and a neural network (MLP) that predicts the next products.
2. **Stage 2, reranking:** three LightGBM LambdaRank models (one per target: clicks, carts, orders) score the same candidates with 21 features and keep the top 20 for each target.

## Pipeline

```mermaid
flowchart TD
    A[Raw data: train.jsonl, test.jsonl] --> B[1. Memory fix: parquet, int32/int8]
    B --> C[2. Time split: old weeks 1-3, recent week 4]
    C --> D[Each recent session cut at a random point: visible part + hidden labels]
    D --> E1[3.1 Visited products]
    C --> E2[3.2 Co-visitation matrix, old sessions only]
    C --> E3[3.4 Neural network, trained on old sessions]
    E2 --> F[3.3 Candidates: visited + co-visitation]
    E1 --> F
    E3 --> G[NN top 30 per type + similarity]
    F --> H[Union: about 87 candidates per session]
    G --> H
    H --> I[4.1 Features and labels: 21 features]
    I --> J[4.2 Negative sampling, train only]
    J --> K[4.3 Three LGBMRanker + validation]
    K --> L[5. Test: rebuild matrix and stats on 4 weeks, same candidates and features]
    L --> M[Top 20 per target, submission.csv]
```

| Step | Description | Output |
|---|---|---|
| 1. Memory fix | Convert the jsonl files to parquet in chunks of 200,000 sessions, with int32/int8 types | `train/`, `test/` (1.8 GB) |
| 2. Time split | Cut at 2022-08-21 21:59:59. Old sessions (weeks 1-3): 11.1M. Recent sessions (week 4): 1.8M, each cut at a random point into a visible part and hidden labels. Week 4 is split into a train group (10%) and a valid group (5%) | `*_visible`, `*_labels` |
| 3.1 Visited products | Products already seen in the session (`n_events`, `last_rev_pos`, `n_buys`) | `*_cand_visited` |
| 3.2 Co-visitation | Matrix from old sessions: 24h window, last 10 events, 30 partners per product | `covis_v1.parquet` |
| 3.3 Candidates | Top 100 co-visitation candidates from the last 10 events, merged with visited products (about 54 per session) | `*_cand.parquet` |
| 3.4 Neural network | MLP session encoder trained for 20,000 steps. Top 30 products per output type, plus a similarity for every candidate | `nn_mlp.pt`, `*_cand_v2.parquet` |
| 4.1 Features | 21 features: candidate, NN, session and product popularity features | `*_feat_v2.parquet` |
| 4.2 Negative sampling | Keep sessions with a positive, and a share of the negatives (clicks 0.3, carts 0.6, orders 1.0) | `train_*_v2.parquet` |
| 4.3 Rankers | One LGBMRanker per target, validated with Recall@20 | `ranker_*_v2.txt` |
| 5. Test set | Matrix and product stats rebuilt on all 4 weeks (counts scaled by 0.75), predictions in batches of 40,000 sessions | `pred_v2/` |
| 5.3 Submission | Merge the predictions into one CSV (5,015,409 rows) | `submission_v2.csv` |

**Candidate recall on validation:** 0.611 with 54 candidates per session (v1), 0.627 with 87 (v2).
## Architecture

A **two-stage recommender architecture**: a fast first stage reduces about 1.8M products to a small candidate list per session, and a precise second stage ranks those candidates.

```mermaid
flowchart TD
    A[Test session: visible events] --> S1

    subgraph S1[Stage 1: candidate generation, about 87 per session]
        B1[Visited products]
        B2[Co-visitation matrix: top 100]
        B3[Neural network: top 30 per target]
    end

    S1 --> U[Union of candidates, duplicates removed]
    U --> F[Feature building: 21 features per session-product pair]

    subgraph S2[Stage 2: reranking]
        R1[Ranker clicks]
        R2[Ranker carts]
        R3[Ranker orders]
    end

    F --> S2
    R1 --> O1[Top 20 clicks]
    R2 --> O2[Top 20 carts]
    R3 --> O3[Top 20 orders]
    O1 --> OUT[Submission: 3 rows per session]
    O2 --> OUT
    O3 --> OUT
```

| Layer | Role | Components |
|---|---|---|
| Input | Visible events of a session (`aid`, `ts`, `type`) | parquet files |
| Stage 1: candidate generation | Goal: high recall at low cost. Reduce about 1.8M products to about 87 per session | visited products, co-visitation matrix, neural network (MLP) |
| Feature building | Describe each (session, product) pair | candidate, co-visitation, NN similarity, session and product popularity features |
| Stage 2: reranking | Goal: the right order. Score the same candidates once per target and keep the top 20 | 3 LightGBM LambdaRank models (clicks, carts, orders) |
| Output | 3 lists of 20 products per session | `session_type`, `labels` (5,015,409 rows) |

**Design choices:**
- Each stage has its own job: stage 1 maximizes recall (candidate recall 0.627 on validation), stage 2 maximizes ranking quality (Recall@20 0.5709).
- The three rankers share the same candidates and features, but each is trained for its own target, so the same product can appear in several of the three lists.
- The matrix and the NN are trained on old weeks only, and the rankers are trained on week 4 sessions cut at random points. This matches the real test setting.
## Notebook

All the code is in [`otto_recommender.ipynb`](otto_recommender.ipynb).
## How to run

1. Open `otto_recommender.ipynb` in Google Colab.
2. Get the competition data from Kaggle (set your token without writing it in a cell):
   ```python
   import os
   from getpass import getpass
   os.environ["KAGGLE_API_TOKEN"] = getpass("Kaggle token: ")
   ```
3. Run the cells in order: 1 Memory fix, 2 Time split, 3 Stage 1 (candidate generation), 4 Stage 2 (reranker), 5 Real test set.
4. Use CPU for all steps except the neural network (3.4), which needs a GPU (T4).
5. Files are saved in a Google Drive folder (`otto_parquet`). After a disconnect, the Colab disk is erased, so mount Drive and copy the files back before continuing.
6. Submit the CSV with:
   ```
   kaggle competitions submit -c otto-recommender-system -f submission_v2.csv -m "message"
   ```

The competition is closed, so submissions are scored with Late Submission.

## Limitations

- **Few candidates:** about 87 per session, because of the Colab RAM limit (12.7 GB). Candidate recall is 0.627.
- **One co-visitation matrix:** a single version (24h window, last 10 events, 30 partners per product).
- **Small reranker training set:** 10% of week 4 (180,125 sessions).
- **Few features:** 21 features.
- **Simple neural network:** an MLP trained for 20,000 steps. The loss was still decreasing at the end.

## Possible improvements

Each change should be measured on the validation set first.

- More candidates per session (more recent events, larger top lists).
- More co-visitation matrices (weights by event type, different time windows).
- More features (more session and product features, extra co-visitation scores).
- More reranker training sessions.
- A longer-trained NN, or a GRU encoder instead of the MLP.
- An ensemble of several rankers.
