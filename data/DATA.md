# Data Folder

This folder may be used to store local input data files for the scripts, but the filenames below are only examples. The main scripts also accept arbitrary file paths via command-line arguments.

## Expected Inputs

### 1. Behavioral interaction CSV

Example filename: `behavior_sessions.csv`

Behavioral interaction logs with user satisfaction annotations.

**Required columns:**
- `satisfaction`: Integer (1-5), explicit user satisfaction rating
- `total_duration`: Float (milliseconds), session duration
- `click_count`: Integer, number of hidden/collapsed responses clicked
- `query_reform_count`: Integer, number of query reformulations
- `qa_pair_text`: String, conversation transcript in format:
  ```
  [Round 1]
  Q: user query
  A: system response
  [Round 2]
  Q: follow-up query
  A: system response
  ```
- `data_source`: String, system identifier (e.g., 'bingchat')
- `s_semantic` (optional): Float (0-1), pre-computed semantic score

**Optional columns:**
- `frustration_weight`: Float (0-1), corrective reformulation weight
- `task_id` or `task_type`: Task category identifier

### 2. Semantic score JSON

Example filename: `semantic_scores.json`

LLM-generated semantic quality scores for each session.

**Format:**
```json
[
  {
    "index": 0,
    "geval_score": 4.5,
    "satisfaction_true": 5
  },
  {
    "index": 1,
    "geval_score": 3.2,
    "satisfaction_true": 3
  },
  ...
]
```

**Fields:**
- `index`: Integer, zero-based session index (matches CSV row order after filtering by data_source)
- `geval_score`: Float (1-5), LLM-evaluated semantic quality
- `satisfaction_true`: Integer (1-5), ground truth satisfaction (optional, for validation)

## Data Privacy Notice

The scripts in this repository were developed using the dataset from:

> Liang, Y., Wu, Z., Zhang, F., Song, D., and Huang, H. (2025). "How Users Interact with Generative Information Retrieval Systems: A Study of User Behavior and Search Experience." In *Proceedings of the 48th International ACM SIGIR Conference on Research and Development in Information Retrieval (SIGIR '25)*, 634-644. https://doi.org/10.1145/3726302.3729998

Due to privacy and data sharing agreements, **we cannot publicly distribute this dataset**. 

This repository only provides the code and the expected input schema. Please obtain the original dataset from the original source and comply with its license, access policy, and any additional usage restrictions.

## Using Your Own Data

To use the code with your own GenIR dataset:

1. Format your data to match the schema above
2. Ensure the CSV contains all required columns
3. Generate semantic scores using `src/components/semantic_gain_estimation.py`
4. Run scripts with `--data` and `--semantic` arguments pointing to your files

## Contact

For questions about data access or formatting, please contact Jia-Ling Shi at `sjl@bit.edu.cn`.
