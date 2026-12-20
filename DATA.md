# Dataset provenance and access

The study uses **Base.csv** from the [Bank Account Fraud Dataset Suite](https://www.kaggle.com/datasets/sgpjesus/bank-account-fraud-dataset-neurips-2022). The suite was introduced by Sérgio Jesus and coauthors in [Turning the Tables: Biased, Imbalanced, Dynamic Tabular Datasets for ML Evaluation](https://arxiv.org/abs/2211.13358), NeurIPS 2022. See the [authors' repository](https://github.com/feedzai/bank-account-fraud) and [datasheet](https://raw.githubusercontent.com/feedzai/bank-account-fraud/main/documents/datasheet.pdf).

These are **synthetic** account-opening applications. The study covers 1,000,000 rows, 32 columns and eight indexed months, including 11,029 positive labels. There is no claim of access to a bank's customer records. Month indices do not identify calendar dates.

## Terms need clarification

The [authors' datasheet, question A44](https://raw.githubusercontent.com/feedzai/bank-account-fraud/main/documents/datasheet.pdf#page=7) states [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). The [public Kaggle metadata](https://www.kaggle.com/api/v1/datasets/view/sgpjesus/bank-account-fraud-dataset-neurips-2022) returned dataset version 2 and `licenseName` equal to [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) when checked for this release. These differ on adaptations. The public listing version does not establish the version of the original local download.

This repository contains source code, independently computed summary statistics, original charts and analysis. It excludes the original files, modified tables, row samples, individual scores, fitted parameters, cached predictions and tracking logs. No dataset rights are granted here. Review current source terms and seek clarification from the authors before redistributing derivative data or weights, or pursuing commercial use. No author or institution endorses this study.

## Local access

1. Visit the dataset page, review the terms and download the suite yourself.
2. Place the original Base.csv at `data/Base.csv`. Preserve the source column names, order and row order.
3. Run `python -m fraudlab.prepare data/Base.csv`. Keep the resulting Parquet and all local artifacts out of Git.

The preparation step uses 32-bit numeric storage to match the experiment. This can round floating-point values. The released profile reports no exact duplicate rows and no null cells in that representation. Five fields use −1 for missing values, while −1 is a valid credit risk score. The fixed baseline retains the constant device fraud count to match its historical column layout. The other models omit it.
