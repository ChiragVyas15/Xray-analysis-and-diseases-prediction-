# CheXpert 700-image subset

"
        "This folder contains 50 distinct frontal chest X-ray JPG images for each of the 14 requested CheXpert-style observations (700 images total). Images were retrieved from the public Hugging Face mirror of CheXpert and selected only when the corresponding report-derived label was `present` (encoded as 3 in the mirror).

"
        "## Important interpretation note

"
        "These are de-identified research images. The labels are automatically derived from radiology reports and are not guaranteed to be independent radiologist-confirmed diagnoses. `No Finding` is a report-derived category, not a disease. Do not use this collection for clinical diagnosis or patient care.

"
        "## Source and citation

"
        "Primary dataset: [CheXpert, Stanford ML Group](https://stanfordmlgroup.github.io/competitions/chexpert/). Official dataset page: [Stanford AIMI](https://aimi.stanford.edu/datasets/chexpert-chest-x-rays). Public mirror used for retrieval: [Hugging Face danjacobellis/chexpert](https://huggingface.co/datasets/danjacobellis/chexpert). Please review the source terms before redistributing or publishing the images. Cite Irvin et al., *CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison*, AAAI 2019, DOI [10.1609/aaai.v33i01.3301590](https://doi.org/10.1609/aaai.v33i01.3301590).

"
        "## Folder layout

"
        "Each label has its own folder. `metadata.csv` maps every local file to its original de-identified dataset path. `counts.csv` records the intended count per label.

"
        