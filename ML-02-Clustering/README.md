# ML-02-Clustering: การจัดกลุ่มสัญญาณคลื่นไฟฟ้าหัวใจ (ECG Heartbeat) ด้วย K-Means Clustering

โปรเจกต์ศึกษาหลักการทำงานของอัลกอริทึม **K-Means Clustering** (Unsupervised Learning) สำหรับจัดกลุ่มสัญญาณไฟฟ้าหัวใจ (Electrocardiogram: ECG) เพื่อวิเคราะห์พฤติกรรมและความผิดปกติของจังหวะการเต้นหัวใจ โดยใช้ชุดข้อมูล **ECG Heartbeat Categorization Dataset** จาก Kaggle

---

## 1. ข้อมูลนำเข้า (Input Data)

ชุดข้อมูลที่ใช้คือ [Kaggle: ECG Heartbeat Categorization Dataset (`shayanfazeli/heartbeat`)](https://www.kaggle.com/datasets/shayanfazeli/heartbeat) ซึ่งผ่านการตัดแบ่งสัญญาณเป็นจังหวะการเต้นหัวใจทีละ 1 Beat ที่ความถี่สุ่ม **125 Hz**

- **ชุดข้อมูลที่ใช้ทดลอง:** MIT-BIH Arrhythmia (`mitbih_test.csv`) จำนวน **21,892 ตัวอย่าง**
- **คุณลักษณะ (Features):** **187 คอลัมน์** (คอลัมน์ที่ `0–186`) แทนค่าแอมพลิจูดของคลื่นไฟฟ้าหัวใจตลอด 1 รอบการเต้น
- **คลาสอ้างอิง (Ground-Truth Labels สำหรับประเมินผล):** คอลัมน์ที่ `187` แบ่งเป็น **5 คลาส** ได้แก่:
  - `0` — **N** (Normal beat: จังหวะปกติ)
  - `1` — **S** (Supraventricular premature beat)
  - `2` — **V** (Premature ventricular contraction)
  - `3` — **F** (Fusion of ventricular and normal beat)
  - `4` — **Q** (Unclassified beat)

> **หมายเหตุ:** เนื่องจากไฟล์ `.csv` มีขนาดใหญ่เกิน 100 MB จึงไม่ได้อัปโหลดไฟล์ข้อมูลดิบขึ้นบน Repository นี้ ผู้ใช้สามารถดาวน์โหลดจากลิงก์ Kaggle ด้านบนแล้วนำไปวางไว้ในโฟลเดอร์ `heartbeat-dataset/`

---

## 2. ผังงานการทำงาน (Workflow Flowchart)

```mermaid
flowchart TD
    A([เริ่มต้น]) --> B[โหลดข้อมูล ECG จาก heartbeat-dataset/mitbih_test.csv]
    B --> C[ทำความสะอาดข้อมูล: ตรวจสอบและลบค่า NaN / Inf]
    C --> D[ปรับมาตราส่วนข้อมูลด้วย StandardScaler]
    D --> E[ลดมิติด้วย PCA 2 มิติ สำหรับวาดกราฟแสดงผล]
    D --> F[จูนหาค่า K ที่เหมาะสม: K = 2 ถึง 10]
    F --> G[ฝึกแบบจำลอง K-Means ด้วย K = 5 และทำนายกลุ่ม]
    G --> H[ประเมินประสิทธิภาพ: Silhouette, DBI, CH, ARI, NMI, Purity, Accuracy, Precision, Recall, F1]
    H --> I[บันทึกตารางผลลัพธ์ลง results/ และกราฟ 8 รูปลง figures/]
    I --> J([สิ้นสุด])
```

---

## 3. ขั้นตอนการเตรียมข้อมูลและกระบวนการเรียนรู้

1. **การเตรียมข้อมูล (`load_data.py`, `preprocess.py`):**
   - อ่านไฟล์ CSV แบบไม่มี Header แยกคุณลักษณะ 187 มิติ (`X`) และฉลากอ้างอิง (`y`)
   - ตรวจสอบความสมบูรณ์ของข้อมูลด้วย `clean_data()` เพื่อตัดแถวที่มีค่า `NaN` หรือ `Infinity` ออก
   - ปรับมาตราส่วนข้อมูลด้วย `StandardScaler` เพื่อให้ทุกจุดเวลาของคลื่นหัวใจมีค่าเฉลี่ย 0 และส่วนเบี่ยงเบนมาตรฐาน 1 (ป้องกันปัญหาความแตกต่างของสเกลส่งผลต่อการคำนวณระยะทาง Euclidean)
   - สร้างข้อมูลลดมิติด้วย **PCA (2 Components)** สำหรับการแสดงผลแบบ 2 มิติ
2. **การเรียนรู้และปรับแต่งค่า K (`k_mean.py`, `tune_kmean.py`):**
   - รองรับทั้ง **K-Means ที่เขียนจากศูนย์ด้วย NumPy (`KMeansScratch`)** และ **`scikit-learn KMeans`** โดยใช้การสุ่มจุดศูนย์กลางเริ่มต้นแบบ `k-means++`
   - ทดลองปรับจำนวนกลุ่ม `K` ตั้งแต่ `2` ถึง `10` เพื่อดูแนวโน้มของค่า **Inertia (Elbow Method)**, **Silhouette Score** และ **Davies-Bouldin Index**
3. **การประเมินผล (`evaluation.py`):**
   - **ตัวชี้วัดแบบไม่มีเฉลย (Internal Metrics):** Inertia, Silhouette Score, Davies-Bouldin Index (DBI), Calinski-Harabasz Index (CH)
   - **ตัวชี้วัดเทียบกับคลาสจริง (External Metrics):** Adjusted Rand Index (ARI), Normalized Mutual Information (NMI), Purity รวมถึงจับคู่กลุ่มกับคลาสหลักเพื่อคำนวณ Accuracy, Precision, Recall และ F1-score

---

## 4. ผลการทดลองและผลลัพธ์ที่คาดว่าจะได้รับ

### 4.1 ผลการจูนค่า `K` ตั้งแต่ 2 ถึง 10 (`results/tuning_results.csv`)

| K | Inertia (WCSS) | Silhouette Score | Davies-Bouldin Index |
| :---: | :---: | :---: | :---: |
| 2 | 3,126,443.48 | **0.3617** | 1.5876 |
| 3 | 2,640,749.19 | 0.2588 | **1.4925** |
| 4 | 2,389,519.98 | 0.1723 | 1.7198 |
| **5** | **2,245,776.72** | **0.1681** | **1.7563** |
| 6 | 2,098,237.45 | 0.1719 | 1.6656 |
| 7 | 1,984,301.96 | 0.1739 | 1.6017 |
| 8 | 1,911,275.97 | 0.1442 | 1.7062 |
| 9 | 1,835,842.24 | 0.1468 | 1.7987 |
| 10 | 1,775,739.13 | 0.1458 | 1.7836 |

### 4.2 ผลการประเมินแบบจำลองที่ `K = 5` (`results/evaluation_metrics.json`)

| ตัวชี้วัด (Metric) | ค่าที่ได้ | ความหมาย |
| :--- | :---: | :--- |
| **Inertia (WCSS)** | `2,245,776.72` | ผลรวมกำลังสองระยะห่างภายในกลุ่ม |
| **Silhouette Score** | `0.1681` | ความแยกชัดของกลุ่ม (-1 ถึง 1; ยิ่งสูงยิ่งดี) |
| **Davies-Bouldin Index** | `1.7563` | อัตราส่วนระยะห่างภายในต่อระหว่างกลุ่ม (ยิ่งต่ำยิ่งดี) |
| **Calinski-Harabasz Index** | `4,502.65` | ความหนาแน่นและการแยกตัวของกลุ่ม (ยิ่งสูงยิ่งดี) |
| **Adjusted Rand Index (ARI)** | `0.0959` | ความสอดคล้องกับการแบ่งคลาสจริง |
| **Normalized Mutual Info (NMI)** | `0.0742` | ปริมาณข้อมูลร่วมระหว่างกลุ่มกับคลาสจริง |
| **Purity** | `0.8276` | ความบริสุทธิ์ของการจัดกลุ่ม (82.76%) |
| **Accuracy** | `0.8276` | ความถูกต้องหลังจับคู่กลุ่มกับคลาสหลัก (82.76%) |
| **Precision (Weighted)** | `0.6849` | ความแม่นยำถ่วงน้ำหนักตามขนาดคลาส |
| **Recall (Weighted)** | `0.8276` | ความครบถ้วนถ่วงน้ำหนักตามขนาดคลาส |
| **F1-score (Weighted)** | `0.7495` | ค่าเฉลี่ยฮาร์มอนิกของ Precision และ Recall |

### 4.3 แผนภาพผลการทดลอง (`figures/`)

| 1. Elbow & Silhouette Curve | 2. การกระจายกลุ่มบน PCA 2D |
| :---: | :---: |
| [figures/1_tuning_curves.png] | [figures/2_clusters_pca_2d.png] |

| 3. รูปคลื่นหัวใจเฉลี่ยแต่ละกลุ่ม | 4. Heatmap เทียบกลุ่มกับคลาสจริง |
| :---: | :---: |
| [figures/3_cluster_centroids_ecg.png] | [figures/4_cluster_class_heatmap.png] |

| 5. จำนวนตัวอย่างในแต่ละกลุ่ม | 6. รูปคลื่นเฉลี่ย ± SD แยกตามกลุ่ม |
| :---: | :---: |
| [figures/5_cluster_sizes.png] | [figures/6_ecg_waveform_grid.png] |

| 7. Davies-Bouldin & Calinski-Harabasz | 8. Silhouette รายกลุ่ม |
| :---: | :---: |
| [figures/7_dbi_calinski_curves.png] | [figures/8_silhouette_per_cluster.png] |

---

## 5. วิเคราะห์และอภิปรายผลการทดลอง

1. **ประสิทธิภาพของแบบจำลอง:**
   - จากการจูนค่า `K` พบว่าที่ `K = 2` ได้ค่า Silhouette สูงที่สุด (`0.3617`) และที่ `K = 3` ได้ค่า Davies-Bouldin ต่ำที่สุด (`1.4925`) แสดงให้เห็นว่าในเชิงระยะทางแบบ Euclidean คลื่นหัวใจถูกแยกออกเป็นกลุ่มหยาบๆ (เช่น ปกติ vs ผิดปกติ) ได้ชัดเจนกว่าการแบ่งละเอียด 5 กลุ่ม
   - ที่ `K = 5` ค่า **Purity และ Accuracy สูงถึง 82.76%** แต่ค่า **ARI (`0.0959`) และ NMI (`0.0742`) ค่อนข้างต่ำ** เนื่องจากชุดข้อมูล MIT-BIH มีความไม่สมดุลของคลาสสูง (Class Imbalance) โดยคลาส `N` (Normal) มีสัดส่วนประมาณ ~82.8% ของข้อมูลทั้งหมด ทำให้ K-Means จัดกลุ่มใหญ่ให้ตรงกับคลาสปกติได้ดี แต่ยังแยกคลาสส่วนน้อย (`S`, `V`, `F`, `Q`) ออกจากกันได้ไม่ชัดเจนนัก
2. **ข้อจำกัดของวิธี K-Means:**
   - ต้องกำหนดจำนวนกลุ่ม (`K`) ล่วงหน้า และจุดศูนย์กลางเริ่มต้นมีผลต่อผลลัพธ์
   - ใช้ระยะทางแบบ Euclidean ซึ่งสมมติให้กลุ่มข้อมูลมีลักษณะเป็นทรงกลม (Spherical) และมีขนาดใกล้เคียงกัน จึงไม่เหมาะนักกับข้อมูลอนุกรมเวลา 187 มิติที่มีการเหลื่อมเฟสของคลื่นหัวใจและความไม่สมดุลของจำนวนตัวอย่าง
   - ไวต่อค่าผิดปกติ (Outliers) และจำเป็นต้องทำ Feature Scaling ก่อนเสมอ
3. **แนวทางการประยุกต์ใช้งานและพัฒนาต่อ:**
   - **การใช้งานจริง:** ใช้จัดกลุ่มรูปแบบคลื่นหัวใจเบื้องต้นเพื่อช่วยแพทย์คัดกรองสัญญาณที่ผิดปกติออกจากสัญญาณปกติ (Anomaly / Pattern Discovery) ก่อนนำไปติดฉลากข้อมูล
   - **การพัฒนาต่อ:** สามารถลองลดมิติด้วย PCA/Autoencoder ก่อนจัดกลุ่ม, ใช้ระยะทางแบบ Dynamic Time Warping (DTW) สำหรับข้อมูลสัญญาณเวลา, หรือเปรียบเทียบกับอัลกอริทึมอื่น เช่น Gaussian Mixture Model (GMM) และ DBSCAN

---

## 6. โครงสร้างโปรเจกต์และวิธีใช้งาน

```text
ML-02-Clustering/
├── .vscode/settings.json
├── heartbeat-dataset/     # วางไฟล์ CSV จาก Kaggle ที่นี่
├── figures/               # กราฟผลลัพธ์ 8 รูป (.png)
├── results/               # ผลลัพธ์ตัวเลขและตาราง (.json / .csv)
├── load_data.py           # โหลดข้อมูล MIT-BIH หรือ PTB
├── preprocess.py          # ทำความสะอาดข้อมูล, Scaling และ PCA
├── k_mean.py              # K-Means (NumPy จากศูนย์ + scikit-learn)
├── evaluation.py          # คำนวณ Metrics ทั้งภายในและภายนอก
├── tune_kmean.py          # ทดลองจูนค่า K (2–10)
├── plot_result.py         # วาดกราฟทั้ง 8 รูป
├── k_cluster_run.py       # ไฟล์หลักสำหรับรันทั้งหมด
└── requirements.txt
```

### การติดตั้งและรันโปรแกรม
```bash
pip install -r requirements.txt

# รันด้วยค่าเริ่มต้น (MIT-BIH test set, K=5, พร้อมจูน K=2..10 และสร้างกราฟ 8 รูป)
python k_cluster_run.py

# รันโดยใช้ K-Means ที่เขียนเองด้วย NumPy
python k_cluster_run.py --dataset mitbih --k 5 --use-scratch
```
