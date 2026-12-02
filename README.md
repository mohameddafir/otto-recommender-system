# OTTO Multi-Objective Recommender System

A two-stage recommender system (candidate generation + LightGBM reranker) built for the Kaggle competition [OTTO - Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system).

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

*(Pipeline and model details: see the next sections.)*

## Notebook

All the code is in [`otto_recommender.ipynb`](otto_recommender.ipynb).
