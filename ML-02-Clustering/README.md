# ML-02-Clustering

โปรเจกต์จัดกลุ่มข้อมูลสัญญาณคลื่นไฟฟ้าหัวใจ (Electrocardiogram: ECG) ด้วยอัลกอริทึม **K-Means Clustering** เพื่อศึกษาการจัดกลุ่มรูปแบบการเต้นของหัวใจจากข้อมูลอนุกรมเวลา 187 มิติ พร้อมการปรับแต่งค่าพารามิเตอร์และการประเมินประสิทธิภาพของแบบจำลอง

### Dataset and Experiment Setup

| Setting | Value |
| :--- | :--- |
| **Dataset** | ECG Heartbeat Categorization Dataset (MIT-BIH Arrhythmia — `mitbih_test.csv`) |
| **Samples / Features** | 21,892 samples / 187 features (125 Hz ECG waveform) |
| **Classes (Ground Truth)** | 5 classes (`0: N`, `1: S`, `2: V`, `3: F`, `4: Q`) |
| **Data Cleaning** | Remove rows containing `NaN` or `Infinity` (`clean_data`) |
| **Feature Scaling** | `StandardScaler` (Zero mean, Unit variance) |
| **Dimensionality Reduction** | PCA (2 Components สำหรับแสดงผลการกระจายตัว 2 มิติ) |
| **Clustering Model** | K-Means (`init="k-means++"`, `random_state=42`, default `k=5`) |

## Project Structure

```text
ML-02-Clustering/
├── .vscode/
│   └── settings.json          # ตั้งค่าสภาพแวดล้อมการทำงานใน VS Code
├── heartbeat-dataset/         # โฟลเดอร์สำหรับวางไฟล์ CSV จาก Kaggle
│   └── README.md              # คำแนะนำแหล่งดาวน์โหลดชุดข้อมูล
├── figures/                   # รูปกราฟผลลัพธ์ทั้งหมด (8 รูป)
├── results/                   # ผลลัพธ์ตัวเลขและตาราง (.json / .csv)
├── load_data.py               # โหลดข้อมูล MIT-BIH หรือ PTB
├── preprocess.py              # ทำความสะอาดข้อมูล, Scaling และ PCA
├── k_mean.py                  # อัลกอริทึม K-Means (NumPy จากศูนย์ + scikit-learn)
├── evaluation.py              # คำนวณตัวชี้วัดทั้งภายในและภายนอก
├── tune_kmean.py              # ทดลองปรับค่า K ตั้งแต่ 2 ถึง 10
├── plot_result.py             # สร้างกราฟผลลัพธ์ทั้ง 8 รูป
├── k_cluster_run.py           # ไฟล์หลักสำหรับรันการทดลองทั้งหมด
├── requirements.txt           # รายการไลบรารีที่ต้องติดตั้ง
└── README.md                  # เอกสารอธิบายโปรเจกต์และสรุปผลการทดลอง
```

### Clustering Performance

ผลการประเมินประสิทธิภาพของแบบจำลอง K-Means ที่ `K = 5` (เทียบกับจำนวนคลาสจริงของ MIT-BIH):

| Metric | Value |
| :--- | ---: |
| **Inertia (WCSS)** | 2,245,776.72 |
| **Silhouette Score** | 0.1681 |
| **Davies-Bouldin Index (DBI)** | 1.7563 |
| **Calinski-Harabasz Index** | 4,502.65 |
| **Adjusted Rand Index (ARI)** | 0.0959 |
| **Normalized Mutual Information (NMI)** | 0.0742 |
| **Purity** | **0.8276** |
| **Accuracy** | **0.8276** |
| **Precision (Weighted)** | 0.6849 |
| **Recall (Weighted)** | **0.8276** |
| **F1-score (Weighted)** | 0.7495 |

**Summary:** ที่ `K = 5` แบบจำลองได้ค่า Purity และ Accuracy อยู่ที่ 82.76% แต่ค่า ARI (0.0959) และ Silhouette Score (0.1681) ค่อนข้างต่ำ เนื่องจากข้อมูล MIT-BIH มีความไม่สมดุลของจำนวนตัวอย่างสูง (คลาสปกติ `N` มีสัดส่วน ~82.8%) และลักษณะคลื่นหัวใจ 187 มิติมีการซ้อนทับกันของรูปคลื่นผิดจังหวะบางกลุ่ม

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/2_clusters_pca_2d.png" alt="PCA 2D Clusters" style="max-width: 100%;"></td>
    <td align="center" width="50%"><img src="figures/3_cluster_centroids_ecg.png" alt="ECG Centroids" style="max-width: 100%;"></td>
  </tr>
  <tr>
    <td align="center"><b>PCA 2D Cluster Visualization</b><br>เปรียบเทียบกลุ่มที่ K-Means จัดกับคลาสจริงบนระนาบ 2 มิติ</td>
    <td align="center"><b>Mean ECG Waveform per Cluster</b><br>รูปคลื่นหัวใจเฉลี่ยของแต่ละกลุ่มที่ K-Means แยกได้</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="figures/4_cluster_class_heatmap.png" alt="Cluster vs Class Heatmap" style="max-width: 100%;"></td>
    <td align="center" width="50%"><img src="figures/5_cluster_sizes.png" alt="Cluster Sizes" style="max-width: 100%;"></td>
  </tr>
  <tr>
    <td align="center"><b>Cluster vs. True Class Heatmap</b><br>ตารางความสัมพันธ์ระหว่างกลุ่มที่ทำนายกับคลาสจริง</td>
    <td align="center"><b>Sample Distribution per Cluster</b><br>จำนวนตัวอย่างคลื่นหัวใจในแต่ละกลุ่ม</td>
  </tr>
  <tr>
    <td align="center" width="50%"><img src="figures/6_ecg_waveform_grid.png" alt="ECG Waveform Grid" style="max-width: 100%;"></td>
    <td align="center" width="50%"><img src="figures/8_silhouette_per_cluster.png" alt="Silhouette per Cluster" style="max-width: 100%;"></td>
  </tr>
  <tr>
    <td align="center"><b>ECG Waveform ± SD Grid</b><br>ค่าเฉลี่ยและส่วนเบี่ยงเบนมาตรฐานของคลื่นหัวใจแยกตามกลุ่ม</td>
    <td align="center"><b>Silhouette Distribution</b><br>การกระจายค่า Silhouette Coefficient ของแต่ละกลุ่ม</td>
  </tr>
</table>

<hr>

### Fine-Tuning K-Means Parameters

ผลการทดลองปรับค่า `K` ตั้งแต่ `2` ถึง `10` เพื่อหาจำนวนกลุ่มที่เหมาะสมที่สุด:

| K | Inertia (WCSS) | Silhouette Score | Davies-Bouldin Index |
| :---: | ---: | ---: | ---: |
| **2** | 3,126,443.48 | **0.3617** | 1.5876 |
| **3** | 2,640,749.19 | 0.2588 | **1.4925** |
| 4 | 2,389,519.98 | 0.1723 | 1.7198 |
| 5 | 2,245,776.72 | 0.1681 | 1.7563 |
| 6 | 2,098,237.45 | 0.1719 | 1.6656 |
| 7 | 1,984,301.96 | 0.1739 | 1.6017 |
| 8 | 1,911,275.97 | 0.1442 | 1.7062 |
| 9 | 1,835,842.24 | 0.1468 | 1.7987 |
| 10 | **1,775,739.13** | 0.1458 | 1.7836 |

**Conclusion:** ค่า Inertia ลดลงต่อเนื่องเมื่อ `K` เพิ่มขึ้นโดยเริ่มหักศอกช่วง `K = 3–5` ขณะที่ `K = 2` ให้ค่า Silhouette สูงสุด (0.3617) และ `K = 3` ให้ค่า Davies-Bouldin ต่ำที่สุด (1.4925) แสดงให้เห็นว่าในเชิงระยะทาง Euclidean คลื่นหัวใจสามารถแยกเป็นกลุ่มหลักๆ ได้ชัดกว่าการแบ่งละเอียด 5 กลุ่ม

<table>
  <tr>
    <td align="center" width="50%"><img src="figures/1_tuning_curves.png" alt="Elbow and Silhouette" style="max-width: 100%;"></td>
    <td align="center" width="50%"><img src="figures/7_dbi_calinski_curves.png" alt="DBI and Calinski Curves" style="max-width: 100%;"></td>
  </tr>
  <tr>
    <td align="center"><b>Elbow Method & Silhouette vs. K</b><br>แนวโน้มค่า Inertia และ Silhouette เมื่อเปลี่ยนค่า K = 2..10</td>
    <td align="center"><b>Davies-Bouldin & Calinski-Harabasz vs. K</b><br>เปรียบเทียบความคมชัดและความหนาแน่นของกลุ่มในแต่ละค่า K</td>
  </tr>
</table>

<hr>

## Tech Stack

<p>
  <img src="https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/NumPy-013243?style=for-the-badge&logo=numpy&logoColor=white" alt="NumPy">
  <img src="https://img.shields.io/badge/pandas-150458?style=for-the-badge&logo=pandas&logoColor=white" alt="pandas">
  <img src="https://img.shields.io/badge/scikit--learn-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=for-the-badge" alt="Matplotlib">
  <img src="https://img.shields.io/badge/Seaborn-4C72B0?style=for-the-badge" alt="Seaborn">
</p>

## Installation on Windows

### 1. Set Up

```powershell
git clone [https://github.com/Tachin2134/Machine-Learning-Course.git](https://github.com/Tachin2134/Machine-Learning-Course.git)
cd Machine-Learning-Course\ML-02-Clustering
```

### 2. Install

```powershell
python -m pip install -r requirements.txt
```

### 3. Dataset

ดาวน์โหลดชุดข้อมูลจาก [Kaggle: ECG Heartbeat Categorization Dataset](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) แล้วแตกไฟล์ `.csv` ไปวางไว้ในโฟลเดอร์:

```text
ML-02-Clustering\heartbeat-dataset\
```

### 4. Run

```powershell
# รันด้วยค่าเริ่มต้น (MIT-BIH test set, K=5, พร้อมจูน K=2..10 และสร้างกราฟ 8 รูป)
python k_cluster_run.py

# รันโดยใช้ K-Means ที่เขียนเองด้วย NumPy
python k_cluster_run.py --dataset mitbih --k 5 --use-scratch
```

## Summary

จากการทดลองจัดกลุ่มสัญญาณคลื่นไฟฟ้าหัวใจด้วย K-Means พบว่าสามารถจัดกลุ่มรูปแบบคลื่นหัวใจหลักได้สอดคล้องกับคลาสปกติในระดับสูง (Purity/Accuracy 82.76% ที่ `K = 5`) และสามารถใช้ค่า `K = 2–3` เพื่อแยกความแตกต่างของสัญญาณเบื้องต้นได้ชัดเจนที่สุดตามค่า Silhouette และ Davies-Bouldin Index ข้อจำกัดหลักของ K-Means คือต้องกำหนดค่า `K` ล่วงหน้า ไวต่อข้อมูลที่ไม่สมดุล และใช้ระยะทาง Euclidean ซึ่งสมมติให้กลุ่มมีรูปทรงกลม จึงเหมาะสำหรับใช้คัดกรองรูปแบบผิดปกติเบื้องต้นก่อนนำไปต่อยอดด้วยเทคนิคเฉพาะทางสำหรับอนุกรมเวลา เช่น Dynamic Time Warping (DTW) หรือโมเดล Deep Learning

## References

[1] Shayan Fazeli, *ECG Heartbeat Categorization Dataset*, Kaggle, https://www.kaggle.com/datasets/shayanfazeli/heartbeat

[2] M. Kachuee, S. Fazeli, and M. Sarrafzadeh, *ECG Heartbeat Classification: A Deep Transferable Representation*, IEEE International Conference on Healthcare Informatics (ICHI), 2018.

[3] Scikit-learn Developers, *Clustering — K-Means and Cluster Evaluation Metrics*, https://scikit-learn.org/stable/modules/clustering.html
