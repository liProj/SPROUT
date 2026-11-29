# Dataset preparation

Eight image collections are evaluated as separate tasks. AI-MedLeafX is the name of a source dataset, while Neem, Camphor, Sojina and Haritaki identify its plant subsets. Neem-2 is a different Neem collection with different class definitions.

## Sources and counts used in the experiments

| Dataset key | Display name | Source | Classes | Images used |
|---|---|---|---:|---:|
| neem | Neem | AI-MedLeafX, version 1 | 4 | 3,563 |
| camphor | Camphor | AI-MedLeafX, version 1 | 3 | 2,396 |
| sojina | Sojina | AI-MedLeafX, version 1 | 3 | 2,478 |
| haritaki | Haritaki | AI-MedLeafX, version 1 | 3 | 2,421 |
| tulsi | Tulsi | Medicinal Plant Leaf Disease Dataset, version 1 | 4 | 823 |
| kalanchoe | Kalanchoe | Medicinal Plant Leaf Disease Dataset, version 1 | 4 | 839 |
| neem2 | Neem-2 | Medicinal Plant Leaf Disease Dataset, version 1 | 4 | 885 |
| jujube | Jujube | Jujube deposit, version 4 | 5 | 1,009 |

Download from the original sources:

- [AI-MedLeafX, v1](https://data.mendeley.com/datasets/zz7r5y4dc6/1), DOI: 10.17632/zz7r5y4dc6.1.
- [Medicinal Plant Leaf Disease Dataset, v1](https://data.mendeley.com/datasets/ncg7kk3gwx/1), DOI: 10.17632/ncg7kk3gwx.1.
- [Jujube Leaf Disease and Health Image Dataset, v4](https://data.mendeley.com/datasets/yxmf3cd865/4), DOI: 10.17632/yxmf3cd865.4.

The cited dataset pages specify CC BY 4.0. Retain their attribution and follow the source terms when using or redistributing images. The repository does not bundle the dataset archives. The framework thumbnails are illustrative Neem examples attributed to AI-MedLeafX; the figure is not an input benchmark.

The Jujube deposit description reports 1,260 images, whereas the experiment cohort contains 1,009 usable images: Anthracnose 246, Healthy 203, Insect Damage 185, Powdery Mildew 75, Yellow Leaf 300. Keep this discrepancy explicit when comparing results.

## Default extracted layout

The original scripts expect the following class-folder arrangement under the experiment root:

~~~text
data/raw/
  neem/x/Resized Image/
    Neem/<class>/*
    Camphor/<class>/*
    Sojina/<class>/*
    HariTaki/<class>/*
  tulsi/x/Medicinal_leaf_dataset/
    Tulsi_<class>/*
    Kalanchoe_<class>/*
    Neem_<class>/*
  jujube/x/Jujubi Dataset verification/Jujubi dataset/
    <class>/*
~~~

Folder names are case-sensitive on Linux. The three-plant deposit may be presented as flat files with class labels in filenames. In that case, arrange the files into the class folders used here, retaining their original labels and filenames. Use the unaugmented images corresponding to the reported counts.

For custom locations, pass the directory containing class folders:

~~~bash
python code/prepare_data.py neem --root "/path/to/Resized Image/Neem"
python code/prepare_data.py tulsi --root "/path/to/Medicinal_leaf_dataset" --prefix Tulsi_
~~~

For already separated folders with plain class names, pass --prefix "". prepare_data.py validates the class set and prints per-class counts. It writes data/manifest_<key>.csv with path, cls and y columns. Relative paths are resolved against the experiment root; class IDs follow alphabetically sorted class names. Keep the same filenames and order to reproduce support sampling.

## Class names expected by the fixed prompts

| Key | Class names after removing the folder prefix |
|---|---|
| neem | Healthy Leaf; Powdery Mildew; Shot Hole Leaf; Yellow Leaf |
| camphor | Bacterial Spot; Healthy Leaf; Shot Hole |
| sojina | Bacterial Spot; Healthy Leaf; Yellow Leaf |
| haritaki | Bacterial Spot; Healthy Leaf; Shot Hole |
| tulsi | Downy Mildew; Healthy; Web Blight; Yellow Spot |
| kalanchoe | Healthy; Web Blight; Yellow; Yellow Blight |
| neem2 | Healthy; Spot; Web Blight; Yellow |
| jujube | Anthracnose; Healthy; Insect Damage; Powdery Mildew; Yellow Leaf |

The script replaces underscores with spaces after a species prefix is removed. For unprefixed folders, use the exact names above. The dataset description's Leaf Spot corresponds to Spot in the archived Neem-2 experiment folders; PatharKuchi refers to Kalanchoe. Check these naming aliases explicitly when arranging a fresh download. These labels include visible symptoms and should not be interpreted as verified pathogen diagnoses.
