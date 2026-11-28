# Dataset notes

## Data scope

The project analyses Google Play reviews of the Meesho shopping app. The original dataset is described in the project as a CSV named `Meesho.csv` containing approximately 36,000 reviews.

## Demo data

The repository includes `data/sample_reviews.csv`, which is used by the deployed demo. The live dashboard currently uses a sample of approximately 5,995 reviews, so its metrics describe that demo sample and may differ from analysis on the full dataset.

The full original `Meesho.csv` is not included in this repository.

## Source and licensing status

The original dataset's source repository URL and redistribution licence have not yet been verified. Do not assume the data is licensed for reuse, redistribution, or commercial use. Confirm the original source and its terms before sharing or republishing the full dataset.

## Data interpretation

- Reviews are user-generated app feedback.
- The project does not contain Meesho sales, orders, customer account records, or live company data.
- Review trends reflect the available dataset and its collection method; they should not automatically be treated as a measure of current customer experience.
- Sentiment labels are derived from star ratings, so evaluation measures agreement with those labels rather than independently verified human sentiment.
