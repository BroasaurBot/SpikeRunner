# Private recording data

Raw electrophysiology recordings are intentionally excluded from this repository. Human recordings should only be published when the participant has consented to that specific use.

To retrain the model, create `data/recordings/` and add two-column CSV files containing time and amplitude. Files may omit a header, matching the original recorder output. Use these filename prefixes:

| Prefix | Class | Controller command |
| --- | --- | --- |
| `noise_` | Neutral or unclassified signal | `N` |
| `L_single_` | Single left eye movement | `L` |
| `R_single_` | Single right eye movement | `R` |
| `blink_double_` | Double blink | `B` |

For example:

```text
data/recordings/
├── noise_01.csv
├── L_single_01.csv
├── R_single_01.csv
└── blink_double_01.csv
```

Recordings are split at the file level with stratification by class. A recording assigned to the test set is explicitly removed from the training set.

