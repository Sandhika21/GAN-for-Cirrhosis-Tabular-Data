## Summary
For my undergraduate final project, I undertook a study focused on evaluating the performance of tabular data generation between unconditional and conditional GAN models. Used dataset for this project is [Liver Cirrhosis](resources/liver_cirrhosis.csv) with total of 19 columns and over 9000 records. The unconditional GAN models analyzed in this study include MedGAN, MedWGAN, and MedBGAN. According to the reference papers, these models are primarily designed to generate electronic health records (EHRs) from datasets such as MIMIC-III or NHIRD, which predominantly consist of discrete and ordinal-like data representations. As a result, these models may not be fully compatible with general tabular datasets that contain both numerical and categorical features. On the other hand, CTGAN as conditional GAN use Mode Spesific Normalization and Conditional Vector that is spesicific for general tabular data because of it's capability to handle imbalance dataset.
 

## Content
- [Requirements](#requirements)
- [Methods](#methods)
- [Steps](#steps)
- [Result](#result)

## Requirements
- PyTorch
- Reusable Data Transformers
- Scipy
- Scikit-learn
- Pandas
- NumPy
- Matplotlib
- Seaborn

## Methods

### Data Preparation
- Verifying number of unique values to determine if it's numeric, binary, or categorycal
- Encoding Label for binary and categorical features
- ![](resources/hist.png)
EDA using correlation matrix and histogram plot for numeric features
- Checking outlier using box plot and removing it based on upper and lower bounds of the IQR
- ![](resources/class.png) <br> Splitting the data into 80% training and 20% testing 
### Further Preprocessing
- ![](resources/skew.png) <br>For preparing both GAN, it needs to handle the extreme skewness by using `PowerTransformer`
- Unconditional GAN 
    - Since based on EDA there are only a few features that is normally distributed, using `RobustScaler` to minimize influence of outliers because it's using median not mean. After that, applying `MinMaxScaler` since the the influence of outlier has been minimized.
- Conditional GAN 
    - As for CTGAN, using `ClusterBasedNormalizer` to handle multi-modal data by leveraging Gaussian Mixture Model (GMM) which will assign each data to specified number of cluster. 
    Not only that but also need to collect which cluster these data are corresponded to, this is represented in form of one hot encoding
    - All binary and categorical datas are encoded using `OneHotEncoder`
    - In order to ensure that generator not only learn major class of data distribution but also minor class, it need Conditional Vector that enforce generator to learn all of data distributions. So it needs to build an dict based on the log-scaled frequency of occurrence of each category. These frequencies are later used in oversampling randomly chosen features, so it basically increases the likelihood of minor features being selected

### Models

### Training and Evaluation